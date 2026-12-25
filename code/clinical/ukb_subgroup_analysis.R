

if ("--help" %in% commandArgs(trailingOnly = TRUE)) {
    cat("Usage: Rscript code/clinical/ukb_subgroup_analysis.R [--config FILE] [--check-only]\n")
    quit(save = "no", status = 0)
}
clinical_step <- "ukb_subgroups"
source("code/clinical/clinical_config.R")
source("code/clinical/survival_utils.R")



data <- read.csv(file.path(clinical_path("ukb_output"), "risk_scores.csv"), check.names = FALSE)
covariates <- read.csv(clinical_path("ukb_subgroups", directory = FALSE), check.names = FALSE)
if (nrow(covariates) != nrow(data) || !identical(covariates$row_index, seq_len(nrow(data)))) stop("UKB subgroup rows do not align with the saved score rows")
for (key in c("Age", "Gender", "time", "death")) if (!isTRUE(all.equal(covariates[[key]], data[[key]], tolerance = 1e-12))) stop("UKB subgroup anchor changed: ",
    key)
data$age_group <- as.integer(data$Age < 60)
data$p21000_i0 <- dplyr::case_when(is.na(covariates$p21000_i0) | as.numeric(covariates$p21000_i0) < 0 ~ NA_real_,
    grepl("^1", covariates$p21000_i0) ~ 1, TRUE ~ 0)
data$p20116_i0 <- dplyr::recode(covariates$p20116_i0, `1` = 1, `2` = 1, `0` = 0, `-3` = NA_real_)
models <- list(`CMNU-Con` = "risk_score_con", `CMNU-Bin` = "risk_score_bin", RSF = "risk_score_rf", `XGBoost-SA` = "risk_score_xgb",
    BODE = "bode_rs", `Updated BODE` = "update_bode_rs", ADO = "ado_rs")

folder <- clinical_output("ukb_output")
dir.create(folder, recursive = TRUE, showWarnings = FALSE)
for (variable in c("age_group", "Gender", "p21000_i0", "p20116_i0")) for (level in 0:1) {
    subset <- data[!is.na(data[[variable]]) & data[[variable]] == level, , drop = FALSE]
    result <- clinical_subgroup_analysis(subset, models)

    output_file <- file.path(folder, paste0("UKB_analysis_results_subgroup_", variable, "_", level, ".csv"))
    if (file.exists(output_file)) stop("Subgroup output already exists: ", output_file)
    write.csv(result, output_file,
        row.names = FALSE)
}
