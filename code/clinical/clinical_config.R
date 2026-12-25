

clinical_args <- commandArgs(trailingOnly = TRUE)
clinical_index <- match("--config", clinical_args)




if (!is.na(clinical_index) && (clinical_index == length(clinical_args) ||
    startsWith(clinical_args[clinical_index + 1L], "--"))) stop("--config requires a file")
clinical_root <- normalizePath(".", winslash = "/", mustWork = TRUE)
clinical_config_file <- if (is.na(clinical_index)) "configs/clinical_model_config.json" else clinical_args[clinical_index + 1L]
clinical_config <- jsonlite::read_json(clinical_config_file, simplifyVector = FALSE)
clinical_names <- unlist(clinical_config$predictors, use.names = FALSE)



clinical_vars <- clinical_config$variables[clinical_names]















if (clinical_config$horizon_months != 60 || clinical_config$year_num != 5) stop("The clinical horizon must be five years (60 months)")
clinical_encoded <- vapply(clinical_vars, `[[`, "", "nhanes_encoded")






clinical_path <- function(key, directory = TRUE) {
    value <- clinical_config$paths[[key]]
    if (is.null(value) || length(value) != 1L || !nzchar(trimws(value))) stop("Set a nonempty clinical path for ", key)
    absolute <- grepl("^(/|[A-Za-z]:[/\\\\]|\\\\\\\\)", value)
    path <- if (absolute) value else file.path(clinical_root, value)
    path <- normalizePath(path, winslash = "/", mustWork = FALSE)
    if (directory) paste0(sub("/$", "", path), "/") else path
}









clinical_output <- function(key, fresh = FALSE, create = TRUE) {
    path <- sub("/$", "", clinical_path(key))
    for (input in c("nhanes", "visual_dictionary", "nhanes_demographics", "nhanes_smoking", "ukb_processed", "ukb_raw", "ukb_subgroups")) {
        value <- clinical_config$paths[[input]]
        if (is.null(value) || !nzchar(value)) next
        source <- clinical_path(input, directory = FALSE)
        if (path == source || startsWith(path, paste0(source, "/")) || startsWith(source, paste0(path, "/")))
            stop("Keep clinical inputs and outputs in separate locations")
    }
    if (fresh && dir.exists(path) && length(list.files(path, all.files = TRUE, no.. = TRUE)))
        stop("Choose an unused output directory: ", path)
    if (create) dir.create(path, recursive = TRUE, showWarnings = FALSE)
    paste0(path, "/")
}
clinical_validate_frame <- function(data, columns) {
    if (anyDuplicated(names(data)) || !all(columns %in% names(data)))
        stop("Model inputs have missing or duplicate columns")
    result <- as.data.frame(data[, columns, drop = FALSE])
    if (!all(vapply(result, is.numeric, logical(1))) || any(!is.finite(as.matrix(result))))
        stop("Model inputs must be numeric and finite")
    result
}
clinical_validate_params <- function(params) {


    expected_cuts <- lapply(clinical_vars[sort(setdiff(clinical_names,
        clinical_names[vapply(clinical_vars, function(v) v$type == "binary", logical(1))]))],
        function(v) as.numeric(unlist(v$cuts)))
    binary_mappings <- lapply(clinical_vars[vapply(clinical_vars, function(v) v$type == "binary", logical(1))], `[[`, "nhanes_to_clinical")
    if (!identical(params$predictors, clinical_names) || !identical(params$encoded_columns, clinical_encoded) ||
        !identical(params$ukb_columns, vapply(clinical_vars, `[[`, "", "ukb_raw")) ||
        !identical(params$binary_mappings, binary_mappings) || !identical(params$cuts_list, expected_cuts))
        stop("Score parameters do not match the predictor order, encoding or cutpoints; fit the NHANES models first")
    invisible(params)
}
clinical_rsf_risk <- function(prediction, horizon = 60) {
    index <- which(prediction$time.interest == horizon)
    if (length(index) != 1L)
        stop("RSF prediction grid must contain exactly one 60-month time point")
    as.numeric(1 - prediction$survival[, index])
}
clinical_subgroup_reason <- function(data, predictor) {
    if (!predictor %in% names(data) || any(!is.finite(data[[predictor]])))
        stop("Subgroup scores are missing or non-finite")
    if (nrow(data) < 2L)
        return("Fewer than two observations")
    if (length(unique(data$death)) < 2L)
        return("Only one outcome class")
    if (length(unique(data[[predictor]])) < 2L)
        return("Constant subgroup score")
    ""
}
clinical_subgroup_analysis <- function(data, predictors, outcome = "death", time = "time") {
    columns <- c("CPE", "CPE_SE", "CPE_Lower", "CPE_Upper", "Brier", "B_SE", "B_Lower", "B_Upper", "AUC", "A_SE",
        "A_Lower", "A_Upper", "UnoC", "UnoC_SE", "UnoC_Lower", "UnoC_Upper")
    rows <- lapply(names(predictors), function(name) {
        reason <- clinical_subgroup_reason(data, predictors[[name]])
        if (nzchar(reason))
            result <- cbind(data.frame(Model = name), as.data.frame(as.list(setNames(rep(NA_real_, length(columns)),
                columns))))
        else result <- analyze_models(data, predictors[name], outcome, time)
        if (nzchar(reason)) {
            uno <- compute_uno_c(data[[predictors[[name]]]], data[[outcome]], data[[time]])
            result$UnoC <- uno$UnoC
            result$UnoC_SE <- uno$SE
            result$UnoC_Lower <- uno$Lower
            result$UnoC_Upper <- uno$Upper
            result$UnoC_status <- uno$status
            result$UnoC_reason <- uno$reason
        }
        else {
            result$UnoC_status <- if (is.finite(result$UnoC))
                "ok"
            else "not_estimable"
            result$UnoC_reason <- if (is.finite(result$UnoC))
                ""
            else "no_comparable_pairs"
        }
        result$status <- if (nzchar(reason) && is.finite(result$UnoC))
            "partially_estimable"
        else if (nzchar(reason))
            "non_estimable"
        else "ok"
        result$reason <- reason
        result
    })
    do.call(rbind, rows)
}

if ("--check-only" %in% clinical_args) {
    required <- switch(clinical_step,
        fit_nhanes = c("nhanes"),
        validate_ukb = c("nhanes", "nhanes_output", "ukb_processed", "ukb_raw"),
        frozen_calibration = c("nhanes", "nhanes_output", "ukb_output"),
        nhanes_subgroups = c("nhanes", "nhanes_output", "nhanes_demographics", "nhanes_smoking"),
        ukb_subgroups = c("ukb_output", "ukb_subgroups"),
        summarize_subgroups = c("nhanes_output", "ukb_output"))
    for (key in required) {
        path <- clinical_path(key, directory = FALSE)
        if (!file.exists(path)) stop("Missing clinical input for ", key, ": ", path)
    }
    outputs <- switch(clinical_step, fit_nhanes = "nhanes_output", validate_ukb = "ukb_output",
        frozen_calibration = "ukb_output", nhanes_subgroups = "nhanes_output",
        ukb_subgroups = "ukb_output", summarize_subgroups = "subgroup_output")
    invisible(lapply(outputs, clinical_output, create = FALSE))
    cat("Clinical configuration and required paths checked:", clinical_step, "\n")
    quit(save = "no", status = 0)
}
