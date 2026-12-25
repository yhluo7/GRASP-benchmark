

if ("--help" %in% commandArgs(trailingOnly = TRUE)) {
    cat("Usage: Rscript code/clinical/fit_nhanes_models.R [--config FILE] [--check-only]\n")
    quit(save = "no", status = 0)
}
clinical_step <- "fit_nhanes"
source("code/clinical/clinical_config.R")
source("code/clinical/survival_utils.R")
source("code/clinical/utils.R")
fontsize = 24
loadfonts(device = "win")
models <- list(`CMNU-Con` = "risk_score_con", `CMNU-Bin` = "risk_score_bin", `XGBoost-SA` = "risk_score_xgb", RSF = "risk_score_rf")
model_config <- list(risk_score_con = list(display_name = "CMNU-Con", color = "#C39398"), risk_score_bin = list(display_name = "CMNU-Bin",
    color = "#FCDABA"), risk_score_rf = list(display_name = "RSF", color = "#ABC6E4"), risk_score_xgb = list(display_name = "XGBoost-SA",
    color = "#A7D2BA"))
model_order = c("CMNU-Con", "CMNU-Bin", "RSF", "XGBoost-SA")
model_colors <- c(`CMNU-Con` = "#C39398", `CMNU-Bin` = "#FCDABA", RSF = "#ABC6E4", `XGBoost-SA` = "#A7D2BA")
model_names = model_order
year_num <- clinical_config$year_num


input_folder <- clinical_path("nhanes")
folder <- sub("/$", "", clinical_output("nhanes_output", fresh = TRUE))
figure_folder = paste0(folder, "/figure")
for (part in c("models", "process_params", "figure")) dir.create(file.path(folder, part), recursive = TRUE, showWarnings = FALSE)
output_cox_prop_assum_test_csv <- paste0(folder, "/cox_prop_assum_test.csv")
output_nhanes_forest_result_csv <- paste0(folder, "/NHANES_forest_result.csv")
output_cox_coefficients_scale_csv <- paste0(folder, "/models/cox_coefficients_scale.csv")
output_score_params_csv <- paste0(folder, "/score_params.csv")
output_nhanes_analysis_results_csv <- paste0(folder, "/NHANES_analysis_results.csv")
output_nhanes_calibration_data_csv <- paste0(folder, "/NHANES_cailbration_results.csv")
output_nhanes_nri_idi_results_csv <- paste0(folder, "/NHANES_nri_idi_results.csv")
output_rf_model_rds <- paste0(folder, "/models/rf_model.rds")
output_xgb_model_rds <- paste0(folder, "/models/xgb_model.rds")
output_model_params_rds <- paste0(folder, "/models/model_params.rds")
output_quantile_result <- paste0(folder, "/process_params/risk_score_quantiles_and_minmax.csv")
output_risk_scores_csv <- paste0(folder, "/risk_scores_valid.csv")
output_risk_scores_csv_train <- paste0(folder, "/risk_scores_train.csv")
output_reclass_overall_bin_csv <- paste0(folder, "/reclass_overall_bin.csv")
output_reclass_overall_rf_csv <- paste0(folder, "/reclass_overall_rf.csv")
output_reclass_overall_xgb_csv <- paste0(folder, "/reclass_overall_xgb.csv")
output_nhanes_km_con_curve_basename <- paste0(figure_folder, "/NHANES_KM_con_curve")
output_nhanes_km_rf_curve_basename <- paste0(figure_folder, "/NHANES_KM_rf_curve")
output_nhanes_km_xgb_curve_basename <- paste0(figure_folder, "/NHANES_KM_xgb_curve")
output_nhanes_km_bin_curve_basename <- paste0(figure_folder, "/NHANES_KM_bin_curve")
output_nhanes_auc_plot_png <- paste0(figure_folder, "/NHANES_auc_plot.png")
output_nhanes_auc_plot_pdf <- paste0(figure_folder, "/NHANES_auc_plot.pdf")
output_nhanes_harrecindex_plot_png <- paste0(figure_folder, "/NHANES_harrecindex_plot.png")
output_nhanes_harrecindex_plot_pdf <- paste0(figure_folder, "/NHANES_harrecindex_plot.pdf")
output_nhanes_unocindex_plot_png <- paste0(figure_folder, "/NHANES_unocindex_plot.png")
output_nhanes_unocindex_plot_pdf <- paste0(figure_folder, "/NHANES_unocindex_plot.pdf")
output_nhanes_brier_plot_png <- paste0(figure_folder, "/NHANES_brier_plot.png")
output_nhanes_brier_plot_pdf <- paste0(figure_folder, "/NHANES_brier_plot.pdf")
output_nhanes_roc_png <- paste0(figure_folder, "/NHANES_ROC.png")
output_nhanes_roc_pdf <- paste0(figure_folder, "/NHANES_ROC.pdf")
output_nhanes_calibcurve_pdf <- paste0(figure_folder, "/NHANES_calibcurve.pdf")
output_nhanes_calibcurve_png <- paste0(figure_folder, "/NHANES_calibcurve.png")
output_nhanes_nri_pdf <- paste0(figure_folder, "/NHANES_NRI.pdf")
output_nhanes_nri_png <- paste0(figure_folder, "/NHANES_NRI.png")
output_nhanes_idi_pdf <- paste0(figure_folder, "/NHANES_IDI.pdf")
output_nhanes_idi_png <- paste0(figure_folder, "/NHANES_IDI.png")
output_nhanes_dca_pdf <- paste0(figure_folder, "/NHANES_DCA.pdf")
output_nhanes_dca_png <- paste0(figure_folder, "/NHANES_DCA.png")

data <- load_all_data(year_num, input_folder)
X_train <- data$X_train
X_test <- data$X_test
X_train_raw <- data$X_train_raw
X_test_raw <- data$X_test_raw
y_train <- data$y_train
y_test <- data$y_test


time_train <- data$time_train
time_test <- data$time_test

train_data <- mypreprocess(X_train, time_train, y_train)
train_data_noscale <- mypreprocess(X_train_raw, time_train, y_train)
valid_data <- mypreprocess(X_test, time_test, y_test)
valid_data_noscale <- mypreprocess(X_test_raw, time_test, y_test)
fit <- coxph(Surv(time, death) ~ ., data = train_data)
ph_test <- cox.zph(fit, transform = "rank")
tab <- ph_test$table
ph_df <- data.frame(term = rownames(tab), tab, row.names = NULL)
write.csv(ph_df, output_cox_prop_assum_test_csv, row.names = FALSE)


x <- summary(fit)

multi1 <- as.data.frame(round(x$conf.int[, c(1, 3, 4)], 2))
multi2 <- ShowRegTable(fit, exp = TRUE, digits = 2, pDigits = 3, printToggle = TRUE, quote = FALSE, ciFun = confint)
result <- cbind(multi1, multi2)
write.csv(result, output_nhanes_forest_result_csv)
coefficients <- coef(fit)
if (any(!is.finite(coefficients))) stop("Cox coefficients are not estimable")
write.csv(coefficients, file = output_cox_coefficients_scale_csv, row.names = TRUE)


risk_score_con <- as.matrix(valid_data[, names(coefficients)]) %*% coefficients

risk_score_con_train <- as.numeric(as.matrix(train_data[, names(coefficients)]) %*% coefficients)
set.seed(123)
RSF <- rfsrc(Surv(time, death) ~ ., data = train_data, ntree = 300, mtry = min(5L, length(CMNU_var)), nthread = 1)
saveRDS(RSF, file = output_rf_model_rds)
risk_score_rf_train <- clinical_rsf_risk(RSF)


loaded_RSF <- RSF
risk_score_rf <- clinical_rsf_risk(predict(loaded_RSF, newdata = valid_data))

set.seed(123)
X_train <- as.matrix(train_data[, !(names(train_data) %in% c("time", "death"))])
y_train <- ifelse(train_data$death == 1, train_data$time, -train_data$time)
dtrain <- xgb.DMatrix(data = X_train, label = y_train)
final_model <- xgb.train(data = dtrain, nrounds = 500, max_depth = 10, eta = 0.01, subsample = 0.6, colsample_bytree = 0.8,
    gamma = 5, min_child_weight = 13, objective = "survival:cox")
saveRDS(final_model, output_xgb_model_rds)

loaded_model <- final_model
X_test = as.matrix(valid_data[, !(names(valid_data) %in% c("time", "death"))])
risk_score_xgb <- predict(loaded_model, X_test)
risk_score_xgb_train <- as.numeric(predict(loaded_model, as.matrix(train_data[, !(names(train_data) %in% c("time",
    "death"))])))



set.seed(123)
scale_factor = 10
round_factor = 0
cox_orig <- coxph(Surv(time, death) ~ ., train_data_noscale)


coefs <- coef(cox_orig)
if (any(!is.finite(coefs))) stop("Cox coefficients on the original scale are not estimable")
exclude_vars <- c(names(num_vars), "time", "death")
remaining_vars <- setdiff(names(train_data_noscale), exclude_vars)
processed <- bin_process(train_data_noscale, custom_cuts, "time", num_vars, coefs)
data_binned <- processed$data
ref_values <- processed$ref_values
cuts_list <- processed$cuts
score_params <- lapply(names(num_vars), calc_score, data_binned = data_binned, ref_values = ref_values, coefs = coefs,
    scale_factor = scale_factor, round_factor = round_factor) %>% setNames(names(num_vars)) %>% c(setNames(lapply(remaining_vars,
    function(v) {
        round(coefs[v] * scale_factor, round_factor)
    }), remaining_vars))
data_binned$risk_score_bin <- round(calc_sim_score(data_binned, score_params, num_vars, cat_vars))



total_df <- data.frame()
for (var in names(num_vars)) {
    cuts <- cuts_list[[var]]
    intervals <- sapply(1:(length(cuts) - 1), function(i) {
        if (i == 1)
            sprintf("(-Inf, %.2f]", cuts[i + 1])
        else if (i == length(cuts) - 1)
            sprintf("(%.2f, Inf]", cuts[i])
        else sprintf("(%.2f, %.2f]", cuts[i], cuts[i + 1])
    })
    df_var <- data.frame(Variable = var, Interval = intervals, Score = score_params[[var]])
    total_df <- rbind(total_df, df_var)
}
for (var in cat_vars) {
    df_var <- data.frame(Variable = var, Interval = c("0", "1"), Score = c(0, score_params[[var]]))
    total_df <- rbind(total_df, df_var)
}
write.csv(total_df, output_score_params_csv, row.names = FALSE)

saveRDS(list(predictors = clinical_names, encoded_columns = clinical_encoded,
    ukb_columns = vapply(clinical_vars, `[[`, "", "ukb_raw"),
    binary_mappings = lapply(clinical_vars[vapply(clinical_vars, function(v) v$type == "binary", logical(1))], `[[`, "nhanes_to_clinical"),
    cat_vars = cat_vars, cuts_list = cuts_list,
    num_vars = num_vars, score_params = score_params), file = output_model_params_rds)


data_binned <- apply_binning(valid_data_noscale, cuts_list, num_vars)
risk_score_bin <- calc_sim_score(data_binned, score_params, num_vars, cat_vars)
data_binned_train <- apply_binning(train_data_noscale, cuts_list, num_vars)
risk_score_bin_train <- calc_sim_score(data_binned_train, score_params, num_vars, cat_vars)


risk_scores_df <- data.frame(risk_score_con = as.numeric(risk_score_con), risk_score_rf = as.numeric(risk_score_rf),
    risk_score_xgb = as.numeric(risk_score_xgb), risk_score_bin = as.numeric(risk_score_bin))
write.csv(risk_scores_df, output_risk_scores_csv, row.names = FALSE)
risk_scores_df_train <- data.frame(risk_score_con_train = as.numeric(risk_score_con_train), risk_score_rf_train = as.numeric(risk_score_rf_train),
    risk_score_xgb_train = as.numeric(risk_score_xgb_train), risk_score_bin_train = as.numeric(risk_score_bin_train))
write.csv(risk_scores_df_train, output_risk_scores_csv_train, row.names = FALSE)


risk_score_con = risk_scores_df$risk_score_con
risk_score_xgb = risk_scores_df$risk_score_xgb
risk_score_rf = risk_scores_df$risk_score_rf
risk_score_bin = risk_scores_df$risk_score_bin
valid_data$risk_score_con = risk_score_con
valid_data$risk_score_xgb = risk_score_xgb
valid_data$risk_score_rf = risk_score_rf
valid_data$risk_score_bin = risk_score_bin
quantiles_risk_score_con <- quantile(risk_scores_df_train$risk_score_con_train, probs = c(0, 0.25, 0.5, 0.75, 1))
quantiles_risk_score_rf <- quantile(risk_scores_df_train$risk_score_rf_train, probs = c(0, 0.25, 0.5, 0.75, 1))
quantiles_risk_score_xgb = quantile(risk_scores_df_train$risk_score_xgb_train, probs = c(0, 0.25, 0.5, 0.75, 1))
quantiles_risk_score_bin = quantile(risk_scores_df_train$risk_score_bin_train, probs = c(0, 0.25, 0.5, 0.75, 1))
risk_score_con_norm <- min_max_normalize(risk_scores_df_train$risk_score_con_train)
quantiles_risk_score_con_norm <- quantile(risk_score_con_norm, probs = c(0, 0.25, 0.5, 0.75, 1), names = TRUE)
risk_score_rf_norm <- min_max_normalize(risk_scores_df_train$risk_score_rf_train)
quantiles_risk_score_rf_norm <- quantile(risk_score_rf_norm, probs = c(0, 0.25, 0.5, 0.75, 1), names = TRUE)
risk_score_xgb_norm <- min_max_normalize(risk_scores_df_train$risk_score_xgb_train)
quantiles_risk_score_xgb_norm <- quantile(risk_score_xgb_norm, probs = c(0, 0.25, 0.5, 0.75, 1), names = TRUE)
risk_score_bin_norm <- min_max_normalize(risk_scores_df_train$risk_score_bin_train)
quantiles_risk_score_bin_norm <- quantile(risk_score_bin_norm, probs = c(0, 0.25, 0.5, 0.75, 1), names = TRUE)
quantile_index <- c("0%", "25%", "50%", "75%", "100%")
result_df <- data.frame(CON_original = as.numeric(quantiles_risk_score_con), CON_minmax = as.numeric(quantiles_risk_score_con_norm),
    RF_original = as.numeric(quantiles_risk_score_rf), RF_minmax = as.numeric(quantiles_risk_score_rf_norm), XGB_original = as.numeric(quantiles_risk_score_xgb),
    XGB_minmax = as.numeric(quantiles_risk_score_xgb_norm), BIN_original = as.numeric(quantiles_risk_score_bin),
    BIN_minmax = as.numeric(quantiles_risk_score_bin_norm), row.names = quantile_index, check.names = FALSE)
write.csv(result_df, output_quantile_result)
surv_plot_con <- generate_survival_plot(risk_score = risk_score_con, quantiles_risk_score = quantiles_risk_score_con,
    data = valid_data, main_title = "CMNU-Con", dataname = "nhanes", folder = folder)
surv_plot_con
save_survival_plot(surv_plot_con, output_nhanes_km_con_curve_basename)
surv_plot_rsf <- generate_survival_plot(risk_score = risk_score_rf, quantiles_risk_score = quantiles_risk_score_rf,
    data = valid_data, main_title = "RSF", dataname = "nhanes", folder = folder)
surv_plot_rsf
save_survival_plot(surv_plot_rsf, output_nhanes_km_rf_curve_basename)
surv_plot_xgb <- generate_survival_plot(risk_score = risk_score_xgb, quantiles_risk_score = quantiles_risk_score_xgb,
    data = valid_data, main_title = "XGBoost-SA", dataname = "nhanes", folder = folder)
surv_plot_xgb
save_survival_plot(surv_plot_xgb, output_nhanes_km_xgb_curve_basename)
surv_plot_bin <- generate_survival_plot(risk_score = risk_score_bin, quantiles_risk_score = quantiles_risk_score_bin,
    data = valid_data, main_title = "CMNU-Bin", dataname = "nhanes", folder = folder)
surv_plot_bin
save_survival_plot(surv_plot_bin, output_nhanes_km_bin_curve_basename)
pairwise_titles <- c("CMNU-Con", "RSF", "XGBoost-SA", "CMNU-Bin")
pairwise_files <- file.path(folder, paste0("nhanes_", pairwise_titles, "_pairwise_p_km.csv"))
existing_files <- pairwise_files[file.exists(pairwise_files)]
if (length(existing_files) > 0) {
    pairwise_list <- lapply(existing_files, function(f) read.csv(f, check.names = FALSE))
    pairwise_all <- do.call(rbind, pairwise_list)
    write.csv(pairwise_all, file = file.path(folder, "nhanes_pairwise_p_km.csv"), row.names = FALSE)
}
analysis_results <- analyze_models(data = valid_data, predictors = models, outcome = "death", time = "time", include_uno_c = FALSE)
source_scores <- risk_scores_df_train
names(source_scores) <- sub("_train$", "", names(source_scores))
source_models <- fit_source_probability_models(source_scores, train_data[c("time", "death")])
validate_frozen_data(risk_scores_df, valid_data[c("time", "death")])
valid_probabilities <- predict_frozen_probabilities(risk_scores_df, source_models)
probability_path <- file.path(folder, "NHANES_frozen_predictions.rds")
saveRDS(data.frame(row_index = seq_len(nrow(valid_probabilities)), valid_probabilities, check.names = FALSE), probability_path)
analysis_results <- clinical_frozen_brier_summary(analysis_results, valid_data, valid_probabilities)
write.csv(analysis_results, output_nhanes_analysis_results_csv, row.names = FALSE)
analysis_results = read.csv(output_nhanes_analysis_results_csv)
clinical_pairs <- clinical_paired_comparisons(valid_data, models, "NHANES", metrics = c("AUC", "CPE", "Brier"),

    probabilities = valid_probabilities, probability_source = basename(probability_path))
write.csv(clinical_pairs, file.path(folder, "NHANES_clinical_paired_comparisons.csv"), row.names = FALSE)
brier_pairs <- clinical_pairs[clinical_pairs$metric == "Brier", ]
auc_pairs <- clinical_pairs[clinical_pairs$metric == "AUC", ]
cpe_pairs <- clinical_pairs[clinical_pairs$metric == "CPE", ]
width = 6
height = 15
units = "in"
dpi = 600
p_auc <- plot_metrics(analysis_results, "AUC", "Area Under the Receiver \n Operating Characteristic Curve", comparisons_data = auc_pairs,
    colors = model_colors)
p_auc
ggsave(output_nhanes_auc_plot_png, p_auc, width = width, height = height, units = units, dpi = dpi)
ggsave(output_nhanes_auc_plot_pdf, p_auc, width = width, height = height, units = units, device = cairo_pdf)
p_harrecindex <- plot_metrics(analysis_results, "CPE", "Harrell's C-index", y_max_limit = 1, breaks = c(0, 0.5,
    1), comparisons_data = cpe_pairs, colors = model_colors)
p_harrecindex
ggsave(output_nhanes_harrecindex_plot_png, p_harrecindex, width = width, height = height, units = units, dpi = dpi)
ggsave(output_nhanes_harrecindex_plot_pdf, p_harrecindex, width = width, height = height, units = units, device = cairo_pdf)
p_brier <- plot_metrics(analysis_results, "Brier", "Brier Score", y_max_limit = 0.15, comparisons_data = brier_pairs,
    colors = model_colors, breaks = c(0, 0.05, 0.1, 0.15), decend_order = FALSE)
p_brier
ggsave(output_nhanes_brier_plot_png, p_brier, width = width, height = height, units = units, dpi = dpi)
ggsave(output_nhanes_brier_plot_pdf, p_brier, width = width, height = height, units = units, device = cairo_pdf)
set.seed(123)
roc_data_con <- calculate_roc_ci(valid_data, "risk_score_con") %>% mutate(Model = "CMNU-Con")
roc_data_cat <- calculate_roc_ci(valid_data, "risk_score_bin") %>% mutate(Model = "CMNU-Bin")
roc_data_xgb <- calculate_roc_ci(valid_data, "risk_score_xgb") %>% mutate(Model = "XGBoost-SA")
roc_data_rf <- calculate_roc_ci(valid_data, "risk_score_rf") %>% mutate(Model = "RSF")
roc_data <- rbind(roc_data_con, roc_data_cat, roc_data_xgb, roc_data_rf)
p <- ggplot(roc_data, aes(x = 1 - Specificity, y = Sensitivity, color = Model, fill = Model)) + geom_line(linewidth = 1) +
    geom_ribbon(aes(ymin = CI_Lower, ymax = CI_Upper), alpha = 0.2, color = NA) + geom_abline(intercept = 0, slope = 1,
    linetype = "dashed", color = "grey50") + theme_lancet(fontsize = 18) + scale_color_manual(values = model_colors,
    breaks = model_names) + scale_fill_manual(values = model_colors, breaks = model_names) + labs(title = "", x = "1 - Specificity",
    y = "Sensitivity") + theme(legend.position = c(0.85, 0.2)) + coord_equal() + xlim(0, 1) + ylim(0, 1) + scale_x_continuous(breaks = c(0,
    1), labels = c("0", "1"), expand = c(0, 0)) + scale_y_continuous(breaks = c(0, 1), labels = c("0", "1"), expand = c(0,
    0))
p
size = 6
png_filename <- output_nhanes_roc_png
ggsave(filename = png_filename, plot = p, width = size, height = size, dpi = 600, units = "in", device = "png")
pdf_filename <- output_nhanes_roc_pdf
ggsave(filename = pdf_filename, plot = p, width = size, height = size, units = "in", device = cairo_pdf)
models_to_run <- names(model_config)
calib_data <- generate_calibration_data(valid_data, models_to_run)
write.csv(calib_data, output_nhanes_calibration_data_csv)
p <- plot_calibration_curve(calib_data, xlim = c(0, 0.75), ylim = c(0, 0.75), legendposition = c(0.75, 0.2))
p
size = 6
ggsave(output_nhanes_calibcurve_pdf, p, unit = "in", width = size, height = size, device = cairo_pdf)
ggsave(output_nhanes_calibcurve_png, p, unit = "in", width = size, height = size, dpi = 600)
indat <- data.frame(time = as.numeric(valid_data$time), death = as.integer(valid_data$death))
nri_npert <- 1000L
nrimodels <- list(risk_score_bin = as.numeric(as.character(valid_data$risk_score_bin)), risk_score_xgb = clinical_cox_working_score(valid_data$risk_score_xgb,
    "risk_score_xgb"), risk_score_rf = as.numeric(as.character(valid_data$risk_score_rf)))
x_old <- as.numeric(as.character(valid_data$risk_score_con))
results <- data.frame(Model = character(), Continuous_NRI = numeric(), NRI_CI_lower = numeric(), NRI_CI_upper = numeric(),
    NRI_p_value = numeric(), IDI = numeric(), IDI_CI_lower = numeric(), IDI_CI_upper = numeric(), IDI_p_value = numeric(),
    stringsAsFactors = FALSE)
nri_perturbations <- list()
for (model_name in names(nrimodels)) {
    x_new <- nrimodels[[model_name]]
    result <- calculate_nri_idi(indat, x_old, x_new, npert = nri_npert)
    nri_perturbations[[model_name]] <- result[c("perturbations", "metadata")]
    results <- rbind(results, data.frame(Model = model_name, Continuous_NRI = result$nri[1], NRI_CI_lower = result$nri[2],
        NRI_CI_upper = result$nri[3], NRI_p_value = result$nri[4], IDI = result$idi[1], IDI_CI_lower = result$idi[2],
        IDI_CI_upper = result$idi[3], IDI_p_value = result$idi[4], stringsAsFactors = FALSE))
}
results$NRI_p_adj <- p.adjust(ifelse(results$NRI_p_value == 0, 2/nri_npert, results$NRI_p_value), method = "BH")
results$IDI_p_adj <- p.adjust(ifelse(results$IDI_p_value == 0, 2/nri_npert, results$IDI_p_value), method = "BH")




saveRDS(nri_perturbations, file.path(dirname(output_nhanes_nri_idi_results_csv), "NHANES_nri_idi_perturbations.rds"))
write.csv(results, output_nhanes_nri_idi_results_csv, row.names = FALSE)
results = read.csv(output_nhanes_nri_idi_results_csv)
nrimodel_names <- c(risk_score_bin = "CMNU-Bin", risk_score_rf = "RSF", risk_score_xgb = "XGBoost-SA")
plot_data <- results %>% mutate(Model = nrimodel_names[Model]) %>% pivot_longer(cols = c(Continuous_NRI, IDI),
    names_to = "Metric", values_to = "Estimate") %>% mutate(Lower = ifelse(Metric == "Continuous_NRI", NRI_CI_lower,
    IDI_CI_lower), Upper = ifelse(Metric == "Continuous_NRI", NRI_CI_upper, IDI_CI_upper), p_value = ifelse(Metric ==
    "Continuous_NRI", NRI_p_value, IDI_p_value), p_adj = ifelse(Metric == "Continuous_NRI", NRI_p_adj, IDI_p_adj)) %>%
    select(Model, Metric, Estimate, Lower, Upper, p_value, p_adj) %>% mutate(Metric = factor(Metric, levels = c("Continuous_NRI",
    "IDI"), labels = c("NRI", "IDI")), Model = factor(Model, levels = c("CMNU-Bin", "RSF", "XGBoost-SA")), p_label = case_when(p_adj <
    0.001 ~ "***", p_adj < 0.01 ~ "**", p_adj < 0.05 ~ "*", TRUE ~ ""))
nri_label_offset <- 0.05 * max(diff(range(c(0, plot_data$Lower, plot_data$Upper))), 1e-06)
p_nri <- ggplot(plot_data %>% filter(Metric == "NRI"), aes(x = Model, y = Estimate, fill = Model)) + geom_bar(stat = "identity",
    position = position_dodge(width = 0.9), width = 0.7, color = "black") + geom_errorbar(aes(ymin = Lower, ymax = Upper),
    position = position_dodge(width = 0.9), width = 0.2, size = 0.8, color = "black") + geom_text(aes(y = ifelse(Estimate >
    0, Upper + nri_label_offset, Lower - nri_label_offset), label = p_label), position = position_dodge(width = 0.9),
    size = 6, color = "black", vjust = ifelse(plot_data %>% filter(Metric == "NRI") %>% pull(Estimate) > 0, -0.5,
        1.5)) + geom_hline(yintercept = 0, linetype = "solid", color = "#C39398", size = 1) + scale_y_continuous(breaks = scales::breaks_pretty(n = 5),
    expand = expansion(mult = c(0.18, 0.18))) + expand_limits(y = 0) + scale_fill_manual(values = model_colors) +
    labs(y = "NRI", x = "", title = "", caption = "Reference: CMNU-Con; 95% CI; BH within cohort/metric.\nZero P estimates use 2/1000 for BH adjustment; full continuous NRI.") +
    theme(text = element_text(family = "Times New Roman", size = fontsize), panel.background = element_blank(),
        panel.grid.major = element_blank(), panel.grid.minor = element_blank(), panel.border = element_blank(),
        axis.line = element_line(color = "black"), axis.line.x = element_line(color = "black"), axis.line.y = element_line(color = "black"),
        axis.ticks = element_line(color = "black"), legend.position = "right", legend.title = element_blank(),
        legend.text = element_text(size = fontsize), plot.title = element_text(hjust = 0.5, size = fontsize, face = "bold"),
        axis.text.y = element_text(hjust = 0.5, size = fontsize), axis.title.x = element_text(size = fontsize),
        axis.text.x = element_text(size = fontsize)) + theme(legend.position = "none")
p_idi <- ggplot(plot_data %>% filter(Metric == "IDI"), aes(x = Model, y = Estimate, fill = Model)) + geom_bar(stat = "identity",
    position = position_dodge(width = 0.9), width = 0.7, color = "black") + geom_errorbar(aes(ymin = Lower, ymax = Upper),
    position = position_dodge(width = 0.9), width = 0.2, size = 0.8, color = "black") + geom_text(aes(y = ifelse(Estimate >
    0, Upper + nri_label_offset, Lower - nri_label_offset), label = p_label), position = position_dodge(width = 0.9),
    size = 6, color = "black", vjust = ifelse(plot_data %>% filter(Metric == "IDI") %>% pull(Estimate) > 0, -0.5,
        1.5)) + geom_hline(yintercept = 0, linetype = "solid", color = "#C39398", size = 1) + scale_y_continuous(breaks = scales::breaks_pretty(n = 5),
    expand = expansion(mult = c(0.18, 0.18))) + expand_limits(y = 0) + scale_fill_manual(values = model_colors) +
    labs(y = "IDI", x = "", title = "", caption = "Reference: CMNU-Con; 95% CI; BH within cohort/metric.\nZero P estimates use 2/1000 for BH adjustment; full continuous NRI.") +
    theme(text = element_text(family = "Times New Roman", size = fontsize), panel.background = element_blank(),
        panel.grid.major = element_blank(), panel.grid.minor = element_blank(), panel.border = element_blank(),
        axis.line = element_line(color = "black"), axis.line.x = element_line(color = "black"), axis.line.y = element_line(color = "black"),
        axis.ticks = element_line(color = "black"), legend.position = "right", legend.title = element_blank(),
        legend.text = element_text(size = fontsize), plot.title = element_text(hjust = 0.5, size = fontsize, face = "bold"),
        axis.text.y = element_text(hjust = 0.5, size = fontsize), axis.title.x = element_text(size = fontsize),
        axis.text.x = element_text(size = fontsize)) + theme(legend.position = "none")
p_nri
p_idi
size = 6
ggsave(output_nhanes_nri_pdf, p_nri, unit = "in", width = size * 2, height = size, device = cairo_pdf)
ggsave(output_nhanes_nri_png, p_nri, unit = "in", width = size * 2, height = size, dpi = 600)
ggsave(output_nhanes_idi_pdf, p_idi, unit = "in", width = size * 2, height = size, device = cairo_pdf)
ggsave(output_nhanes_idi_png, p_idi, unit = "in", width = size * 2, height = size, dpi = 600)
generate_dca_plot(outcome = valid_data$death, time = valid_data$time, model_scores = list(CMNUCon = risk_score_con,
    CMNUBin = risk_score_bin, RSF = risk_score_rf, XGBoostSA = clinical_cox_working_score(risk_score_xgb, "risk_score_xgb")),
    model_colors = c(`CMNU-Con` = unname(model_colors["CMNU-Con"]), `CMNU-Bin` = unname(model_colors["CMNU-Bin"]),
        RSF = unname(model_colors["RSF"]), `XGBoost-SA` = unname(model_colors["XGBoost-SA"])), label = list(CMNUCon = "CMNU-Con",
        CMNUBin = "CMNU-Bin", RSF = "RSF", XGBoostSA = "XGBoost-SA"), y_limits = c(-0.02, 0.16), thresholds = seq(0,
        1, by = 0.01), output_png = output_nhanes_dca_png, output_pdf = output_nhanes_dca_pdf)
res_reclass <- risk_classification(data = valid_data, model_scores = list(con = risk_score_con, bin = risk_score_bin,
    rf = risk_score_rf, xgb = clinical_cox_working_score(risk_score_xgb, "risk_score_xgb")), base_model = "con",
    output_paths = list(bin = output_reclass_overall_bin_csv, rf = output_reclass_overall_rf_csv, xgb = output_reclass_overall_xgb_csv),
    cutoff_probs = c(0.25, 0.5, 0.75), calibrate = TRUE)
file_key_to_var <- c(con = "risk_score_con", bin = "risk_score_bin", rf = "risk_score_rf", xgb = "risk_score_xgb")
var_to_label <- setNames(names(models), unlist(models))
reclass_files <- c(output_reclass_overall_bin_csv, output_reclass_overall_rf_csv, output_reclass_overall_xgb_csv)
reclass_list <- lapply(reclass_files, function(f) {
    key <- sub("\\.csv$", "", sub("^reclass_overall_", "", basename(f)))
    varname <- file_key_to_var[[key]]
    label <- var_to_label[[varname]]
    df <- read.csv(f, check.names = FALSE)
    cbind(Model = label, df)
})
reclass_overall_all <- do.call(rbind, reclass_list)
write.csv(reclass_overall_all, paste0(folder, "/reclass_overrall.csv"))
