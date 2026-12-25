

column_mapping <- setNames(clinical_names, clinical_encoded)
ukb_column_mapping <- setNames(clinical_names, vapply(clinical_vars, `[[`, "", "ukb_raw"))
ukb_column_mapping <- c(ukb_column_mapping, p21001_i0 = "BMI", mmrc = "MMRC", fev1_pct = "Fev1", wmd = "MWD")
cat_vars <- sort(clinical_names[vapply(clinical_vars, function(x) x$type == "binary", logical(1))])
num_vars <- sort(setdiff(clinical_names, cat_vars))
num_vars <- setNames(num_vars, num_vars)
outcome_var <- c("time", "death")
CMNU_var <- clinical_names
ukbmyvar <- union(names(ukb_column_mapping), outcome_var)
custom_cuts <- lapply(clinical_vars[unname(num_vars)], function(x) as.numeric(unlist(x$cuts)))
if (any(vapply(custom_cuts, function(x) length(x) < 3 || anyNA(x) || any(diff(x) <= 0) || x[1] != -Inf || tail(x,
    1) != Inf, logical(1)))) stop("Invalid bin cutpoints")
load_all_data <- function(year_num, folder) {







    read_part <- function(name) readr::read_csv(file.path(folder, paste0(name, year_num, ".csv")), show_col_types = FALSE)
    data <- list(X_train = read_part("X_train_processed"), X_test = read_part("X_val_processed"),
        X_train_raw = read_part("X_train_raw"), X_test_raw = read_part("X_val_raw"),
        y_train = read_part("y_train"), y_test = read_part("y_test"),
        time_train = read_part("time_train"), time_test = read_part("time_test"))
    train_ids <- read_part("SEQN_train")[[1]]
    test_ids <- read_part("SEQN_test")[[1]]


    for (split in c("train", "test")) {
        sizes <- vapply(data[grepl(paste0("_", split, "(_raw)?$"), names(data))], nrow, integer(1))
        ids <- if (split == "train") train_ids else test_ids
        if (any(sizes != length(ids))) stop("Input rows do not align with participant IDs: ", split)
    }























    data
}
mypreprocess <- function(X_train, time_train, y_train) {
    data <- clinical_validate_frame(X_train, names(column_mapping))
    names(data) <- unname(column_mapping)
    for (var in cat_vars) {
        x <- data[[var]]
        if (any(!x %in% c(0, 1)))
            stop(paste("Invalid categorical coding: ", var))
        map <- unlist(clinical_vars[[var]]$nhanes_to_clinical)
        data[[var]] <- as.integer(map[as.character(x)])
    }
    if (nrow(data) != nrow(time_train) || nrow(data) != nrow(y_train))

        stop("Feature and outcome rows do not align")
    data$time <- time_train$PERMTH_INT
    data$death <- y_train$y5


    data
}
bin_process <- function(data, custom_cuts, time_var, num_vars, coefs) {
    bin_name <- paste0(names(num_vars), "_bin")
    ref_values <- setNames(vector("list", length(num_vars)), names(num_vars))
    cuts_list <- setNames(vector("list", length(num_vars)), names(num_vars))
    for (i in seq_along(num_vars)) {
        var <- num_vars[[i]]
        var_name <- names(num_vars)[i]
        data[[bin_name[i]]] <- cut(data[[var]], custom_cuts[[var_name]], include.lowest = FALSE)
        cuts_list[[var_name]] <- custom_cuts[[var_name]]
        bin_means <- tapply(data[[var]], data[[bin_name[i]]], function(x) mean(x, na.rm = TRUE))
        if (exists("coefs") && !is.null(coefs[var_name]) && !is.na(coefs[var_name])) {
            if (coefs[var_name] > 0) {
                ref_level <- names(bin_means)[which.min(bin_means)]
            }
            else {
                ref_level <- names(bin_means)[which.max(bin_means)]
            }
        }
        else {
            time_by_bin <- tapply(data[[time_var]], data[[bin_name[i]]], function(x) median(x, na.rm = TRUE))
            ref_level <- names(time_by_bin)[which.max(time_by_bin)]
        }
        ref_values[[var_name]] <- mean(data[[var]][data[[bin_name[i]]] == ref_level], na.rm = TRUE)
    }
    list(data = data, ref_values = ref_values, cuts = cuts_list)
}
min_max_normalize <- function(x) {
    return((x - min(x))/(max(x) - min(x)))
}
calc_score <- function(var_name, data_binned, ref_values, coefs, scale_factor, round_factor) {
    midpoints <- tapply(data_binned[[var_name]], data_binned[[paste0(var_name, "_bin")]], function(x) mean(x, na.rm = TRUE))

    round((midpoints - ref_values[[var_name]]) * coefs[var_name] * scale_factor, round_factor)
}
calc_sim_score <- function(data, score_params, num_vars, cat_vars) {
    score <- numeric(nrow(data))
    required <- c(names(num_vars), unname(cat_vars))
    if (!all(required %in% names(score_params)))
        stop("Score parameters are missing required predictors")
    for (var in names(num_vars)) {
        bins <- data[[paste0(var, "_bin")]]
        score <- score + score_params[[var]][as.integer(bins)]
    }
    for (var in cat_vars) {
        if (!var %in% names(data))
            stop(paste("Missing score input column: ", var))
        if (!is.null(score_params[[var]])) {
            score <- score + data[[var]] * score_params[[var]]
        }
    }
    if (any(!is.finite(score)))
        stop("Scores are non-finite; check empty bins or missing parameters")
    score
}
