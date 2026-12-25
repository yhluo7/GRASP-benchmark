

if ("--help" %in% commandArgs(trailingOnly = TRUE)) {
    cat("Usage: Rscript code/clinical/validate_ukb_frozen_calibration.R [--config FILE] [--check-only]\n")
    quit(save = "no", status = 0)
}
clinical_step <- "frozen_calibration"
source("code/clinical/clinical_config.R")
source("code/clinical/survival_utils.R")




nhanes_folder <- clinical_path("nhanes_output")
data_folder <- clinical_path("ukb_output")
folder <- clinical_output("ukb_output")
model_config <- list(risk_score_con = list(display_name = "CMNU-Con", color = "#C39398"), risk_score_bin = list(display_name = "CMNU-Bin",
    color = "#FCDABA"), risk_score_rf = list(display_name = "RSF", color = "#ABC6E4"), risk_score_xgb = list(display_name = "XGBoost-SA",
    color = "#A7D2BA"))


frozen_calibration <- run_ukb_frozen_calibration(nhanes_folder = nhanes_folder, nhanes_input = clinical_path("nhanes"), ukb_score_file = file.path(data_folder, "risk_scores.csv"), output_folder = folder, model_config = model_config)
