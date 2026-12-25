

if ("--help" %in% commandArgs(trailingOnly = TRUE)) {
    cat("Usage: Rscript code/clinical/nhanes_subgroup_analysis.R [--config FILE] [--check-only]\n")
    quit(save = "no", status = 0)
}
clinical_step <- "nhanes_subgroups"
source("code/clinical/clinical_config.R")
source("code/clinical/survival_utils.R")

folder <- clinical_output("nhanes_output")
input_folder <- clinical_path("nhanes")
scores <- read.csv(file.path(folder, "risk_scores_valid.csv"))



ids <- read.csv(file.path(input_folder, "SEQN_test5.csv"))$SEQN_new
y <- read.csv(file.path(input_folder, "y_test5.csv"))[[1]]
time <- read.csv(file.path(input_folder, "time_test5.csv"))[[1]]
if (anyNA(ids) || anyDuplicated(ids) || nrow(scores) != length(ids) || length(y) != length(ids) || length(time) !=
    length(ids)) stop("NHANES test scores, outcomes and participant IDs do not align")

raw <- readr::read_csv(clinical_path("nhanes_demographics", directory = FALSE), col_select = c(SEQN_new,
    SDDSRVYR, RIDAGEYR, RIAGENDR, RIDRETH1), show_col_types = FALSE)

smoking <- read.csv(clinical_path("nhanes_smoking", directory = FALSE))
if (anyNA(raw$SEQN_new) || anyDuplicated(raw$SEQN_new) || anyNA(smoking$SEQN_new) || anyDuplicated(smoking$SEQN_new)) stop("Subgroup source IDs are missing or duplicated")
idx <- match(ids, raw$SEQN_new)
smoking_idx <- match(ids, smoking$SEQN_new)
if (anyNA(idx) || anyNA(smoking_idx) || any(smoking$SDDSRVYR[smoking_idx] != raw$SDDSRVYR[idx])) stop("Subgroup source coverage or survey-cycle alignment failed")
raw <- raw[idx, , drop = FALSE]
smq <- smoking$SMQ020[smoking_idx]
if (!all(is.na(smq) | smq %in% c(1, 2, 7, 9))) stop("Unexpected NHANES smoking codes")
data <- cbind(data.frame(time = time, death = y), scores)
data$age_group <- ifelse(is.finite(raw$RIDAGEYR) & raw$RIDAGEYR >= 0, as.integer(raw$RIDAGEYR < 60), NA_integer_)
data$Gender <- dplyr::case_when(raw$RIAGENDR == 1 ~ 1L, raw$RIAGENDR == 2 ~ 0L, TRUE ~ NA_integer_)
data$ethnicity <- dplyr::case_when(raw$RIDRETH1 == 3 ~ 1L, raw$RIDRETH1 %in% c(1, 2, 4, 5) ~ 0L, TRUE ~ NA_integer_)
data$smoking_ever <- dplyr::case_when(smq == 1 ~ 1L, smq == 2 ~ 0L, TRUE ~ NA_integer_)
models <- list(`CMNU-Con` = "risk_score_con", `CMNU-Bin` = "risk_score_bin", RSF = "risk_score_rf", `XGBoost-SA` = "risk_score_xgb")
for (variable in c("age_group", "Gender", "ethnicity", "smoking_ever")) for (level in 0:1) {
    subset <- data[!is.na(data[[variable]]) & data[[variable]] == level, , drop = FALSE]
    result <- clinical_subgroup_analysis(subset, models)

    output_file <- file.path(folder, paste0("NHANES_analysis_results_subgroup_", variable, "_", level, ".csv"))
    if (file.exists(output_file)) stop("Subgroup output already exists: ", output_file)
    write.csv(result, output_file,
        row.names = FALSE)
}
