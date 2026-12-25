

if ("--help" %in% commandArgs(trailingOnly = TRUE)) {
    cat("Usage: Rscript code/clinical/validate_ukb.R [--config FILE] [--check-only]\n")
    quit(save = "no", status = 0)
}
clinical_step <- "validate_ukb"
source("code/clinical/clinical_config.R")
source("code/clinical/survival_utils.R")
source("code/clinical/utils.R")
models <- list(`CMNU-Con` = "risk_score_con", `CMNU-Bin` = "risk_score_bin", RSF = "risk_score_rf", `XGBoost-SA` = "risk_score_xgb",
    BODE = "bode_rs", `Updated BODE` = "update_bode_rs", ADO = "ado_rs")
model_config <- list(risk_score_con = list(display_name = "CMNU-Con", color = "#C39398"), risk_score_bin = list(display_name = "CMNU-Bin",
    color = "#FCDABA"), risk_score_rf = list(display_name = "RSF", color = "#ABC6E4"), risk_score_xgb = list(display_name = "XGBoost-SA",
    color = "#A7D2BA"), bode_rs = list(display_name = "BODE", color = "#2B5D8A"), update_bode_rs = list(display_name = "Updated BODE",
    color = "#6A4C93"), ado_rs = list(display_name = "ADO", color = "#E7E6D4"))
model_order <- c("CMNU-Con", "CMNU-Bin", "RSF", "XGBoost-SA", "BODE", "Updated BODE", "ADO")
model_colors <- c("#C39398", "#FCDABA", "#ABC6E4", "#A7D2BA", "#2B5D8A", "#6A4C93", "#E7E6D4")
duibimodel_colors <- c(`CMNU-Bin` = "#FCDABA", RSF = "#ABC6E4", `XGBoost-SA` = "#A7D2BA", BODE = "#2B5D8A", `Updated BODE` = "#6A4C93",
    ADO = "#E7E6D4")
allmodel_colors <- c(`CMNU-Con` = "#C39398", `CMNU-Bin` = "#FCDABA", RSF = "#ABC6E4", `XGBoost-SA` = "#A7D2BA",
    BODE = "#2B5D8A", `Updated BODE` = "#6A4C93", ADO = "#E7E6D4")
model_names = model_order





folder <- clinical_output("ukb_output", fresh = TRUE)
data_folder <- folder
figure_folder = paste0(folder, "figure/")
if (!dir.exists(figure_folder)) {
    dir.create(figure_folder, recursive = TRUE)
}

nhanes_folder <- clinical_path("nhanes_output")
output_ukb_forest_result_csv <- paste0(folder, "UKB_forest_result.csv")
output_ukb_analysis_results_csv <- paste0(folder, "UKB_analysis_results.csv")
output_ukb_nri_idi_results_csv <- paste0(folder, "UKB_nri_idi_results_impute.csv")
output_ukb_calibration_data_csv <- paste0(folder, "UKB_cailbration_results.csv")
ukb_model_params_rds <- paste0(nhanes_folder, "models/model_params.rds")
ukb_cox_coefficients_scale_csv <- paste0(nhanes_folder, "models/cox_coefficients_scale.csv")
ukb_xgb_model_rds <- paste0(nhanes_folder, "models/xgb_model.rds")
ukb_rf_model_rds <- paste0(nhanes_folder, "models/rf_model.rds")
output_ukb_correlation_png <- paste0(figure_folder, "UKB_Correlation_impute.png")
output_ukb_correlation_pdf <- paste0(figure_folder, "UKB_Correlation_impute.pdf")
output_ukb_auc_plot_png <- paste0(figure_folder, "UKB_auc_plot_impute.png")
output_ukb_auc_plot_pdf <- paste0(figure_folder, "UKB_auc_plot_impute.pdf")
output_ukb_harrecindex_plot_png = paste0(figure_folder, "UKB_harrecindex_plot_impute.png")
output_ukb_harrecindex_plot_pdf = paste0(figure_folder, "UKB_harrecindex_plot_impute.pdf")
output_ukb_cindex_plot_png <- paste0(figure_folder, "UKB_cindex_plot_impute.png")
output_ukb_cindex_plot_pdf <- paste0(figure_folder, "UKB_cindex_plot_impute.pdf")
output_ukb_brier_plot_png <- paste0(figure_folder, "UKB_brier_plot_impute.png")
output_ukb_brier_plot_pdf <- paste0(figure_folder, "UKB_brier_plot_impute.pdf")
output_ukb_roc_png <- paste0(figure_folder, "UKB_ROC_impute.png")
output_ukb_roc_pdf <- paste0(figure_folder, "UKB_ROC_impute.pdf")
output_ukb_calibcurve_png <- paste0(figure_folder, "UKB_calibcurve_impute.png")
output_ukb_calibcurve_pdf <- paste0(figure_folder, "UKB_calibcurve_impute.pdf")
output_ukb_nri_pdf <- paste0(figure_folder, "UKB_NRI_impute.pdf")
output_ukb_nri_png <- paste0(figure_folder, "UKB_NRI_impute.png")
output_ukb_idi_pdf <- paste0(figure_folder, "UKB_IDI_impute.pdf")
output_ukb_idi_png <- paste0(figure_folder, "UKB_IDI_impute.png")
output_ukb_km_con_basename <- paste0(figure_folder, "UKB_KM_con_curve_impute")
output_ukb_km_rf_basename <- paste0(figure_folder, "UKB_KM_rf_curve_impute")
output_ukb_km_xgb_basename <- paste0(figure_folder, "UKB_KM_xgb_curve_impute")
output_ukb_km_bin_basename <- paste0(figure_folder, "UKB_KM_bin_curve_impute")
output_ukb_km_bode_basename <- paste0(figure_folder, "UKB_KM_bode_curve_impute")
output_ukb_km_update_bode_basename <- paste0(figure_folder, "UKB_KM_update_bode_curve_impute")
output_ukb_km_ado_basename <- paste0(figure_folder, "UKB_KM_ado_curve_impute")
output_ukb_dca_pdf <- paste0(figure_folder, "UKB_DCA.pdf")
output_ukb_dca_png <- paste0(figure_folder, "UKB_DCA.png")
output_reclass_overall_bin_csv <- paste0(folder, "/reclass_overall_bin.csv")
output_reclass_overall_rf_csv <- paste0(folder, "/reclass_overall_rf.csv")
output_reclass_overall_xgb_csv <- paste0(folder, "/reclass_overall_xgb.csv")
output_reclass_overall_bode_csv <- paste0(folder, "/reclass_overall_bode.csv")
output_reclass_overall_update_bode_csv <- paste0(folder, "/reclass_overall_update_bode.csv")
output_reclass_overall_ado_csv <- paste0(folder, "/reclass_overall_ado.csv")


datanew_noscale = read_csv(clinical_path("ukb_raw", directory = FALSE), show_col_types = FALSE)
datanew = read_csv(clinical_path("ukb_processed", directory = FALSE), show_col_types = FALSE)



for (id in intersect(c("row_index", "eid"), intersect(names(datanew), names(datanew_noscale))))
    if (!identical(datanew[[id]], datanew_noscale[[id]])) stop("UKB participant order differs: ", id)
invisible(clinical_validate_frame(datanew_noscale, c(CMNU_var, "BMI", "MMRC", "Fev1", "MWD", "time", "death")))
datanew = new_index_cal(datanew_noscale, datanew)
params <- readRDS(ukb_model_params_rds)
clinical_validate_params(params)
cuts_list <- params$cuts_list
score_params <- params$score_params
num_vars <- params$num_vars
cat_vars <- params$cat_vars
data_binned <- apply_binning(datanew_noscale, cuts_list, num_vars)
datanew$risk_score_bin <- calc_sim_score(data_binned, score_params, num_vars, cat_vars)
coefficients <- read.csv(ukb_cox_coefficients_scale_csv, row.names = 1)
coefficients <- setNames(coefficients[, 1], rownames(coefficients))
datanew$risk_score_con <- as.matrix(datanew[, names(coefficients)]) %*% coefficients
loaded_model <- readRDS(ukb_xgb_model_rds)
loaded_model <- xgboost::xgb.Booster.complete(loaded_model)
X_train <- as.matrix(clinical_validate_frame(datanew, CMNU_var))
risk_score_xgb <- predict(loaded_model, X_train)
datanew$risk_score_xgb = risk_score_xgb
loaded_model <- readRDS(ukb_rf_model_rds)
rf_prediction <- predict(loaded_model, newdata = datanew[, CMNU_var])



risk_score_rf <- clinical_rsf_risk(rf_prediction)
datanew$risk_score_rf = risk_score_rf
score = datanew[, c("risk_score_con", "risk_score_bin", "risk_score_xgb", "risk_score_rf", "bode_rs", "update_bode_rs",
    "ado_rs")]
score_new = cbind(datanew_noscale, score)

write.csv(score_new, file.path(data_folder, "risk_scores.csv"), row.names = FALSE)
fit <- coxph(Surv(time, death) ~ ., data = datanew[, c(CMNU_var, "time", "death")])


x <- summary(fit)

multi1 <- as.data.frame(round(x$conf.int[, c(1, 3, 4)], 2))

multi2 <- ShowRegTable(fit, exp = TRUE, digits = 2, pDigits = 3, printToggle = TRUE, quote = FALSE, ciFun = confint)
result <- cbind(multi1, multi2)
write.csv(result, output_ukb_forest_result_csv)
data_subset <- datanew[, CMNU_var]
cor_matrix <- cor(data_subset, use = "complete.obs")
p2 = plot_publication_heatmap(cor_matrix, title = "", fontsize = 22)
p2
size = 10
ggsave(filename = output_ukb_correlation_png, plot = p2, width = size, height = size, dpi = 600, units = "in",
    device = "png")
ggsave(filename = output_ukb_correlation_pdf, plot = p2, width = size, height = size, units = "in", device = cairo_pdf)
frozen_model_config <- model_config[c("risk_score_con", "risk_score_bin", "risk_score_rf", "risk_score_xgb")]


frozen_calibration <- run_ukb_frozen_calibration(nhanes_folder = nhanes_folder, nhanes_input = clinical_path("nhanes"), ukb_score_file = file.path(data_folder, "risk_scores.csv"), output_folder = folder, model_config = frozen_model_config)
analysis_results <- analyze_models(data = datanew, predictors = models, outcome = "death", time = "time", include_uno_c = FALSE)
analysis_results <- clinical_frozen_brier_summary(analysis_results, datanew, frozen_calibration$probabilities)
write.csv(analysis_results, output_ukb_analysis_results_csv, row.names = FALSE)

clinical_pairs <- clinical_paired_comparisons(datanew, models, "UKB", metrics = c("AUC", "CPE", "Brier", "UnoC"),


    probabilities = frozen_calibration$probabilities, probability_source = "UKB_frozen_predictions.rds")
write.csv(clinical_pairs, file.path(folder, "UKB_clinical_paired_comparisons.csv"), row.names = FALSE)

updated_brier <- clinical_updated_brier(datanew, models, analysis_results, folder, file.path(data_folder, "risk_scores.csv"))
brier_pairs <- updated_brier$pairs
auc_pairs <- clinical_pairs[clinical_pairs$metric == "AUC", ]
cpe_pairs <- clinical_pairs[clinical_pairs$metric == "CPE", ]
unoc_pairs <- clinical_pairs[clinical_pairs$metric == "UnoC", ]
width = 6
height = 15
units = "in"
dpi = 600
p_auc <- plot_metrics(analysis_results, "AUC", "Area Under the Receiver \n Operating Characteristic Curve", comparisons_data = auc_pairs,
    model_order = model_order, colors = model_colors)
p_auc
ggsave(output_ukb_auc_plot_png, p_auc, width = width, height = height, units = units, dpi = dpi)
ggsave(output_ukb_auc_plot_pdf, p_auc, width = width, height = height, units = units, device = cairo_pdf)
p_harrecindex <- plot_metrics(analysis_results, "CPE", "Harrell's C-index", y_max_limit = 1, breaks = c(0, 0.5,
    1), comparisons_data = cpe_pairs, model_order = model_order, colors = model_colors)
p_harrecindex
ggsave(output_ukb_harrecindex_plot_png, p_harrecindex, width = width, height = height, units = units, dpi = dpi)
ggsave(output_ukb_harrecindex_plot_pdf, p_harrecindex, width = width, height = height, units = units, device = cairo_pdf)
p_brier <- plot_metrics(updated_brier$metrics, "Brier", "Brier Score", comparisons_data = brier_pairs, model_order = model_order,
    colors = model_colors, y_max_limit = 0.1, breaks = c(0, 0.05), decend_order = FALSE)
p_brier
ggsave(output_ukb_brier_plot_png, p_brier, width = width, height = height, units = units, dpi = dpi)
ggsave(output_ukb_brier_plot_pdf, p_brier, width = width, height = height, units = units, device = cairo_pdf)
set.seed(123)
roc_data_con <- calculate_roc_ci(datanew, "risk_score_con") %>% mutate(Model = "CMNU-Con")
roc_data_bin <- calculate_roc_ci(datanew, "risk_score_bin") %>% mutate(Model = "CMNU-Bin")
roc_data_xgb <- calculate_roc_ci(datanew, "risk_score_xgb") %>% mutate(Model = "XGBoost-SA")
roc_data_bode <- calculate_roc_ci(datanew, "bode_rs") %>% mutate(Model = "BODE")
roc_data_update_bode <- calculate_roc_ci(datanew, "update_bode_rs") %>% mutate(Model = "Updated BODE")
roc_data_ado <- calculate_roc_ci(datanew, "ado_rs") %>% mutate(Model = "ADO")
roc_data_rf <- calculate_roc_ci(datanew, "risk_score_rf") %>% mutate(Model = "RSF")
roc_data <- rbind(roc_data_con, roc_data_bin, roc_data_rf, roc_data_xgb, roc_data_bode, roc_data_update_bode, roc_data_ado)
p <- ggplot(roc_data, aes(x = 1 - Specificity, y = Sensitivity, color = Model, fill = Model)) + geom_line(linewidth = 1) +
    geom_ribbon(aes(ymin = CI_Lower, ymax = CI_Upper), alpha = 0.2, color = NA) + geom_abline(intercept = 0, slope = 1,
    linetype = "dashed", color = "grey50") + theme_lancet(fontsize = 18) + scale_color_manual(values = model_colors,
    breaks = model_names) + scale_fill_manual(values = model_colors, breaks = model_names) + labs(title = "", x = "1 - Specificity",
    y = "Sensitivity") + theme(legend.position = c(0.85, 0.2)) + coord_equal() + xlim(0, 1) + ylim(0, 1) + scale_x_continuous(breaks = c(0,
    1), labels = c("0", "1"), expand = c(0, 0)) + scale_y_continuous(breaks = c(0, 1), labels = c("0", "1"), expand = c(0,
    0))
p
size = 6
ggsave(filename = output_ukb_roc_png, plot = p, width = size, height = size, dpi = 600, units = "in", device = "png")
ggsave(filename = output_ukb_roc_pdf, plot = p, width = size, height = size, units = "in", device = cairo_pdf)
models_to_run <- names(model_config)
calib_data <- generate_calibration_data(datanew, models_to_run)
write.csv(calib_data, output_ukb_calibration_data_csv)
p <- plot_calibration_curve(calib_data, xlim = c(0, 0.2), ylim = c(0, 0.3), legendposition = c(0.3, 0.85))
p
size = 8
ggsave(filename = output_ukb_calibcurve_png, plot = p, width = size, height = size, dpi = 600, units = "in", device = "png")
ggsave(filename = output_ukb_calibcurve_pdf, plot = p, width = size, height = size, units = "in", device = cairo_pdf)
indat <- data.frame(time = as.numeric(datanew$time), death = as.integer(datanew$death))
nri_npert <- 1000L
nrimodels <- list(risk_score_bin = as.numeric(as.character(datanew$risk_score_bin)), risk_score_xgb = clinical_cox_working_score(datanew$risk_score_xgb,
    "risk_score_xgb"), risk_score_rf = as.numeric(as.character(datanew$risk_score_rf)), bode_rs = as.numeric(as.character(datanew$bode_rs)),
    update_bode_rs = as.numeric(as.character(datanew$update_bode_rs)), ado_rs = as.numeric(as.character(datanew$ado_rs)))
x_old <- as.numeric(as.character(datanew$risk_score_con))
results <- data.frame(Model = character(), Continuous_NRI = numeric(), NRI_CI_lower = numeric(), NRI_CI_upper = numeric(),
    NRI_p_value = numeric(), IDI = numeric(), IDI_CI_lower = numeric(), IDI_CI_upper = numeric(), IDI_p_value = numeric(),
    stringsAsFactors = FALSE)
library(parallel)
run_nri_parallel <- function() {
    nrimodel_names <- names(nrimodels)
    if (.Platform$OS.type == "windows") {
        cl <- makeCluster(min(2L, length(nrimodel_names)))
        on.exit(stopCluster(cl), add = TRUE)
        clusterEvalQ(cl, {
            library(survIDINRI)
        })
        clusterExport(cl, c("indat", "x_old", "nrimodels", "nri_npert", "calculate_nri_idi"), envir = .GlobalEnv)
        res_list <- parLapply(cl, nrimodel_names, function(model_name) {
            x_new <- nrimodels[[model_name]]
            result <- calculate_nri_idi(indat, x_old, x_new, npert = nri_npert)
            summary_row <- data.frame(Model = model_name, Continuous_NRI = result$nri[1], NRI_CI_lower = result$nri[2],
                NRI_CI_upper = result$nri[3], NRI_p_value = result$nri[4], IDI = result$idi[1], IDI_CI_lower = result$idi[2],
                IDI_CI_upper = result$idi[3], IDI_p_value = result$idi[4], stringsAsFactors = FALSE)
            list(summary = summary_row, archive = result[c("perturbations", "metadata")])
        })
    }
    else {
        res_list <- mclapply(nrimodel_names, function(model_name) {
            x_new <- nrimodels[[model_name]]
            result <- calculate_nri_idi(indat, x_old, x_new, npert = nri_npert)
            summary_row <- data.frame(Model = model_name, Continuous_NRI = result$nri[1], NRI_CI_lower = result$nri[2],
                NRI_CI_upper = result$nri[3], NRI_p_value = result$nri[4], IDI = result$idi[1], IDI_CI_lower = result$idi[2],
                IDI_CI_upper = result$idi[3], IDI_p_value = result$idi[4], stringsAsFactors = FALSE)
            list(summary = summary_row, archive = result[c("perturbations", "metadata")])
        }, mc.cores = min(2L, length(nrimodel_names)))
    }
    names(res_list) <- nrimodel_names
    list(summary = do.call(rbind, lapply(res_list, `[[`, "summary")), archive = lapply(res_list, `[[`, "archive"))
}
nri_run <- run_nri_parallel()
results <- nri_run$summary
nri_perturbations <- nri_run$archive




saveRDS(nri_perturbations, file.path(dirname(output_ukb_nri_idi_results_csv), "UKB_nri_idi_perturbations.rds"))
results$NRI_p_adj <- p.adjust(ifelse(results$NRI_p_value == 0, 2/nri_npert, results$NRI_p_value), method = "BH")
results$IDI_p_adj <- p.adjust(ifelse(results$IDI_p_value == 0, 2/nri_npert, results$IDI_p_value), method = "BH")
write.csv(results, output_ukb_nri_idi_results_csv, row.names = FALSE)
results <- read.csv(output_ukb_nri_idi_results_csv)
nrimodel_names <- c(risk_score_bin = "CMNU-Bin", risk_score_rf = "RSF", risk_score_xgb = "XGBoost-SA", bode_rs = "BODE",
    update_bode_rs = "Updated BODE", ado_rs = "ADO")
plot_data <- results %>% mutate(Model = nrimodel_names[Model]) %>% pivot_longer(cols = c(Continuous_NRI, IDI),
    names_to = "Metric", values_to = "Estimate") %>% mutate(Lower = ifelse(Metric == "Continuous_NRI", NRI_CI_lower,
    IDI_CI_lower), Upper = ifelse(Metric == "Continuous_NRI", NRI_CI_upper, IDI_CI_upper), p_value = ifelse(Metric ==
    "Continuous_NRI", NRI_p_value, IDI_p_value), p_adj = ifelse(Metric == "Continuous_NRI", NRI_p_adj, IDI_p_adj)) %>%
    select(Model, Metric, Estimate, Lower, Upper, p_value, p_adj) %>% mutate(Metric = factor(Metric, levels = c("Continuous_NRI",
    "IDI"), labels = c("NRI", "IDI")), Model = factor(Model, levels = model_order), p_label = case_when(p_adj <
    0.001 ~ "***", p_adj < 0.01 ~ "**", p_adj < 0.05 ~ "*", TRUE ~ ""))
fontsize = 24
nri_label_offset <- 0.05 * max(diff(range(c(0, plot_data$Lower, plot_data$Upper))), 1e-06)
p_nri <- ggplot(plot_data %>% filter(Metric == "NRI"), aes(x = Model, y = Estimate, fill = Model)) + geom_bar(stat = "identity",
    position = position_dodge(width = 0.9), width = 0.7, color = "black") + geom_errorbar(aes(ymin = Lower, ymax = Upper),
    position = position_dodge(width = 0.9), width = 0.2, size = 0.8, color = "black") + geom_text(aes(y = ifelse(Estimate >
    0, Upper + nri_label_offset, Lower - nri_label_offset), label = p_label), position = position_dodge(width = 0.9),
    size = 6, color = "black", vjust = ifelse(plot_data %>% filter(Metric == "NRI") %>% pull(Estimate) > 0, -0.5,
        1.5)) + geom_hline(yintercept = 0, linetype = "solid", color = "#C39398", size = 1) + scale_y_continuous(breaks = scales::breaks_pretty(n = 5),
    expand = expansion(mult = c(0.18, 0.18))) + expand_limits(y = 0) + scale_fill_manual(values = duibimodel_colors) +
    labs(y = "NRI", x = "", title = "") + theme(text = element_text(family = "Times New Roman", size = fontsize),
    panel.background = element_blank(), panel.grid.major = element_blank(), panel.grid.minor = element_blank(),
    panel.border = element_blank(), axis.line = element_line(color = "black"), axis.line.x = element_line(color = "black"),
    axis.line.y = element_line(color = "black"), axis.ticks = element_line(color = "black"), legend.position = "right",
    legend.title = element_blank(), legend.text = element_text(size = fontsize), plot.title = element_text(hjust = 0.5,
        size = fontsize, face = "bold"), axis.text.y = element_text(hjust = 0.5, size = fontsize), axis.title.x = element_text(size = fontsize),
    axis.text.x = element_text(size = fontsize)) + theme(legend.position = "none", axis.text.x = element_text(angle = 45,
    hjust = 1))
p_idi <- ggplot(plot_data %>% filter(Metric == "IDI"), aes(x = Model, y = Estimate, fill = Model)) + geom_bar(stat = "identity",
    position = position_dodge(width = 0.9), width = 0.7, color = "black") + geom_errorbar(aes(ymin = Lower, ymax = Upper),
    position = position_dodge(width = 0.9), width = 0.2, size = 0.8, color = "black") + geom_text(aes(y = ifelse(Estimate >
    0, Upper + nri_label_offset, Lower - nri_label_offset), label = p_label), position = position_dodge(width = 0.9),
    size = 6, color = "black", vjust = ifelse(plot_data %>% filter(Metric == "IDI") %>% pull(Estimate) > 0, -0.5,
        1.5)) + geom_hline(yintercept = 0, linetype = "solid", color = "#C39398", size = 1) + scale_y_continuous(breaks = scales::breaks_pretty(n = 5),
    expand = expansion(mult = c(0.18, 0.18))) + expand_limits(y = 0) + scale_fill_manual(values = duibimodel_colors) +
    labs(y = "IDI", x = "", title = "") + theme(text = element_text(family = "Times New Roman", size = fontsize),
    panel.background = element_blank(), panel.grid.major = element_blank(), panel.grid.minor = element_blank(),
    panel.border = element_blank(), axis.line = element_line(color = "black"), axis.line.x = element_line(color = "black"),
    axis.line.y = element_line(color = "black"), axis.ticks = element_line(color = "black"), legend.position = "right",
    legend.title = element_blank(), legend.text = element_text(size = fontsize), plot.title = element_text(hjust = 0.5,
        size = fontsize, face = "bold"), axis.text.y = element_text(hjust = 0.5, size = fontsize), axis.title.x = element_text(size = fontsize),
    axis.text.x = element_text(size = fontsize)) + theme(legend.position = "none", axis.text.x = element_text(angle = 45,
    hjust = 1))
p_nri
p_idi
size = 6
ggsave(output_ukb_nri_pdf, p_nri, unit = "in", width = size * 2, height = size, device = cairo_pdf)
ggsave(output_ukb_nri_png, p_nri, unit = "in", width = size * 2, height = size, dpi = 600)
ggsave(output_ukb_idi_pdf, p_idi, unit = "in", width = size * 2, height = size, device = cairo_pdf)
ggsave(output_ukb_idi_png, p_idi, unit = "in", width = size * 2, height = size, dpi = 600)
generate_dca_plot(outcome = datanew$death, time = datanew$time, model_scores = list(CMNUCon = datanew$risk_score_con,
    CMNUBin = datanew$risk_score_bin, RSF = datanew$risk_score_rf, XGBoostSA = clinical_cox_working_score(datanew$risk_score_xgb,
        "risk_score_xgb"), BODE = datanew$bode_rs, UpdatedBODE = datanew$update_bode_rs, ADO = datanew$ado_rs),
    model_colors = c(`CMNU-Con` = unname(allmodel_colors["CMNU-Con"]), `CMNU-Bin` = unname(allmodel_colors["CMNU-Bin"]),
        RSF = unname(allmodel_colors["RSF"]), `XGBoost-SA` = unname(allmodel_colors["XGBoost-SA"]), BODE = unname(allmodel_colors["BODE"]),
        `Updated BODE` = unname(allmodel_colors["Updated BODE"]), ADO = unname(allmodel_colors["ADO"])), label = list(CMNUCon = "CMNU-Con",
        CMNUBin = "CMNU-Bin", RSF = "RSF", XGBoostSA = "XGBoost-SA", BODE = "BODE", UpdatedBODE = "Updated BODE",
        ADO = "ADO"), y_limits = c(-0.02, 0.06), thresholds = seq(0, 0.3, by = 0.01), output_png = output_ukb_dca_png,
    output_pdf = output_ukb_dca_pdf)
res_reclass <- risk_classification(data = datanew, model_scores = list(con = datanew$risk_score_con, bin = datanew$risk_score_bin,
    rf = datanew$risk_score_rf, xgb = clinical_cox_working_score(datanew$risk_score_xgb, "risk_score_xgb"), bode = datanew$bode_rs,
    ubode = datanew$update_bode_rs, ado = datanew$ado_rs), base_model = "con", output_paths = list(bin = output_reclass_overall_bin_csv,
    rf = output_reclass_overall_rf_csv, xgb = output_reclass_overall_xgb_csv, bode = output_reclass_overall_bode_csv,
    ubode = output_reclass_overall_update_bode_csv, ado = output_reclass_overall_ado_csv), cutoff_probs = c(0.25,
    0.5, 0.75), calibrate = TRUE)
file_key_to_var <- c(con = "risk_score_con", bin = "risk_score_bin", rf = "risk_score_rf", xgb = "risk_score_xgb",
    bode = "bode_rs", update_bode = "update_bode_rs", ubode = "update_bode_rs", ado = "ado_rs")
var_to_label <- setNames(names(models), unlist(models))
reclass_files <- c(output_reclass_overall_bin_csv, output_reclass_overall_rf_csv, output_reclass_overall_xgb_csv,
    output_reclass_overall_bode_csv, output_reclass_overall_update_bode_csv, output_reclass_overall_ado_csv)
reclass_list <- lapply(reclass_files, function(f) {
    key <- sub("\\.csv$", "", sub("^reclass_overall_", "", basename(f)))
    varname <- file_key_to_var[[key]]
    label <- var_to_label[[varname]]
    df <- read.csv(f, check.names = FALSE)
    cbind(Model = label, df)
})
reclass_overall_all <- do.call(rbind, reclass_list)
write.csv(reclass_overall_all, paste0(folder, "reclass_overrall.csv"))
quantile_result = read_csv(paste0(nhanes_folder, "process_params/risk_score_quantiles_and_minmax.csv"))
perc_col <- names(quantile_result)[1]
con_q <- quantile_result %>% filter(.data[[perc_col]] %in% c("25%", "50%", "75%")) %>% pull(CON_original)
bin_q <- quantile_result %>% filter(.data[[perc_col]] %in% c("25%", "50%", "75%")) %>% pull(BIN_original)
rf_q <- quantile_result %>% filter(.data[[perc_col]] %in% c("25%", "50%", "75%")) %>% pull(RF_original)
xgb_q <- quantile_result %>% filter(.data[[perc_col]] %in% c("25%", "50%", "75%")) %>% pull(XGB_original)
(quantiles_risk_score_con <- c(min(datanew$risk_score_con), con_q, max(datanew$risk_score_con)))
(quantiles_risk_score_bin <- c(min(datanew$risk_score_bin), bin_q, max(datanew$risk_score_bin)))
(quantiles_risk_score_rf <- c(min(datanew$risk_score_rf), rf_q, max(datanew$risk_score_rf)))
(quantiles_risk_score_xgb <- c(min(datanew$risk_score_xgb), xgb_q, max(datanew$risk_score_xgb)))
quantiles_risk_score_bode = c(min(datanew$bode_rs), 2, 4, 6, max(datanew$bode_rs))
quantiles_risk_score_update_bode = quantile(datanew$update_bode_rs, probs = c(0, 0.25, 0.5, 0.75, 1))
quantiles_risk_score_ado = quantile(datanew$ado_rs, probs = c(0, 0.25, 0.5, 0.75, 1))
surv_plot_con <- generate_survival_plot(risk_score = datanew$risk_score_con, quantiles_risk_score = quantiles_risk_score_con,
    data = datanew, ylim = c(0.75, 1), main_title = "CMNU-Con", annotation_pos = c(x = 10, y = 0.85), folder = folder)
surv_plot_con
save_survival_plot(surv_plot_con, output_ukb_km_con_basename)
surv_plot_rsf <- generate_survival_plot(risk_score = datanew$risk_score_rf, quantiles_risk_score = quantiles_risk_score_rf,
    data = datanew, ylim = c(0.75, 1), annotation_pos = c(x = 10, y = 0.85), main_title = "RSF", folder = folder)
surv_plot_rsf
save_survival_plot(surv_plot_rsf, output_ukb_km_rf_basename)
surv_plot_xgb <- generate_survival_plot(risk_score = datanew$risk_score_xgb, quantiles_risk_score = quantiles_risk_score_xgb,
    data = datanew, ylim = c(0.75, 1), annotation_pos = c(x = 10, y = 0.85), main_title = "XGBoost-SA", folder = folder)
surv_plot_xgb
save_survival_plot(surv_plot_xgb, output_ukb_km_xgb_basename)
surv_plot_bin <- generate_survival_plot(risk_score = datanew$risk_score_bin, quantiles_risk_score = quantiles_risk_score_bin,
    data = datanew, ylim = c(0.75, 1), annotation_pos = c(x = 10, y = 0.85), main_title = "CMNU-Bin", folder = folder)
surv_plot_bin
save_survival_plot(surv_plot_bin, output_ukb_km_bin_basename)
surv_plot_bode <- generate_survival_plot(risk_score = datanew$bode_rs, quantiles_risk_score = quantiles_risk_score_bode,
    data = datanew, ylim = c(0, 1), annotation_pos = c(x = 10, y = 0.85), main_title = "BODE", folder = folder)
surv_plot_bode
save_survival_plot(surv_plot_bode, output_ukb_km_bode_basename)
quantiles_risk_score_update_bode <- unique(quantiles_risk_score_update_bode)
if (length(quantiles_risk_score_update_bode) == 4) {
    legend_labs = c("R1", "R2", "R3")
    color_palette = c("#A6D1E6", "#6CB4EE", "#0047AB")
} else if (length(quantiles_risk_score_update_bode) == 3) {
    legend_labs = c("R1", "R2")
    color_palette = c("#A6D1E6", "#6CB4EE")
}
surv_plot_update_bode <- generate_survival_plot(risk_score = datanew$update_bode_rs, quantiles_risk_score = quantiles_risk_score_update_bode,
    data = datanew, ylim = c(0.75, 1), annotation_pos = c(x = 10, y = 0.85), legend_labs = legend_labs, color_palette = color_palette,
    main_title = "Updated BODE", folder = folder)
surv_plot_update_bode
save_survival_plot(surv_plot_update_bode, output_ukb_km_update_bode_basename)
quantiles_risk_score_ado <- unique(quantiles_risk_score_ado)
if (length(quantiles_risk_score_ado) == 4) {
    legend_labs = c("R1", "R2", "R3")
    color_palette = c("#A6D1E6", "#6CB4EE", "#0047AB")
} else if (length(quantiles_risk_score_ado) == 5) {
    legend_labs = c("R1", "R2", "R3", "R4")
    color_palette = c("#A6D1E6", "#6CB4EE", "#0047AB", "#191970")
}
surv_plot_ado <- generate_survival_plot(risk_score = datanew$ado_rs, quantiles_risk_score = quantiles_risk_score_ado,
    data = datanew, ylim = c(0.75, 1), annotation_pos = c(x = 10, y = 0.85), legend_labs = legend_labs, color_palette = color_palette,
    main_title = "ADO", folder = folder)
surv_plot_ado
save_survival_plot(surv_plot_ado, output_ukb_km_ado_basename)
pairwise_titles <- c("CMNU-Con", "RSF", "XGBoost-SA", "CMNU-Bin", "BODE", "Updated BODE", "ADO")
pairwise_files <- file.path(folder, paste0("ukb_", pairwise_titles, "_pairwise_p_km.csv"))
existing_files <- pairwise_files[file.exists(pairwise_files)]
if (length(existing_files) > 0) {
    pairwise_list <- lapply(existing_files, function(f) read.csv(f, check.names = FALSE))
    pairwise_all <- do.call(rbind, pairwise_list)
    write.csv(pairwise_all, file = file.path(folder, "ukb_pairwise_p_km.csv"), row.names = FALSE)
}
