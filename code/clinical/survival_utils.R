
library(tidyverse)
library(plyr)
library(dplyr)
library(tidyr)
library(ggplot2)
library(survival)
library(RColorBrewer)
library(survminer)
library(caret)
library(pheatmap)
library(survIDINRI)
library(tableone)
library(randomForestSRC)
library(xgboost)
library(psych)
library(parallel)
library(grid)
library(riskRegression)
library(timeROC)
library(pROC)
library(extrafont)
library(stringr)
library(binom)
library(survAUC)
library(readr)
library(patchwork)
library(SurvMetrics)
theme_lancet <- function(fontsize = 24) {
    theme_minimal() + theme(text = element_text(family = "Times New Roman", size = fontsize, color = "black"),
        plot.title = element_text(size = fontsize, face = "bold", hjust = 0.5), axis.title = element_text(size = fontsize -
            2), axis.text = element_text(size = fontsize - 2, color = "black"), axis.line = element_line(color = "black",
            linewidth = 0.25), axis.ticks = element_line(color = "black", linewidth = 0.25), panel.grid = element_blank(),
        strip.background = element_rect(fill = "grey90", color = NA), strip.text = element_text(size = fontsize,
            face = "bold", color = "black"), legend.position = "right", legend.title = element_blank(), panel.border = element_blank())
}
plot_publication_heatmap <- function(cor_matrix, title = "", fontsize = 20) {
    color_palette <- colorRampPalette(brewer.pal(11, "RdBu"))(256)
    fontsize_row <- fontsize
    fontsize_col <- fontsize
    border_color <- "grey90"
    display_numbers <- matrix(sprintf("%.2f", cor_matrix), nrow = nrow(cor_matrix), ncol = ncol(cor_matrix))
    pheatmap(cor_matrix, color = color_palette, border_color = border_color, show_rownames = TRUE, show_colnames = TRUE,
        display_numbers = display_numbers, number_color = "white", fontsize = fontsize, fontsize_row = fontsize_row,
        fontsize_col = fontsize_col, cluster_rows = FALSE, cluster_cols = FALSE, main = title, treeheight_row = 20,
        treeheight_col = 20, cellwidth = 50, cellheight = 50, legend = TRUE, angle_col = "45", number_format = "%.2f",
        gaps_col = NULL, gaps_row = NULL, row_order = sort(rownames(cor_matrix)), col_order = sort(colnames(cor_matrix)),
        fontfamily = "Times New Roman", fontfamily_row = "Times New Roman", fontfamily_col = "Times New Roman",
        legend_breaks = c(0, 1))
}
clinical_logrank_pvalue <- function(object) {
    expected <- object$exp
    if (is.matrix(expected))
        expected <- rowSums(expected)
    df <- sum(is.finite(expected) & expected > 0) - 1L
    if (df < 1L)
        return(NA_real_)
    if (length(object$pvalue) == 1L && is.finite(object$pvalue))
        return(as.numeric(object$pvalue))
    stats::pchisq(object$chisq, df = df, lower.tail = FALSE)
}
generate_survival_plot <- function(risk_score, quantiles_risk_score, data, main_title = "", fontsize = 22, legend_labs = c("R1",
    "R2", "R3", "R4"), color_palette = c("#A6D1E6", "#6CB4EE", "#0047AB", "#191970"), ylim = c(0.5, 1), annotation_pos = c(x = 10,
    y = 0.8), dataname = "ukb", folder, return_components = FALSE) {
    groups <- cut(risk_score, breaks = quantiles_risk_score, include.lowest = TRUE, labels = legend_labs)

    fit <- survfit(Surv(time, death) ~ groups, data = data)
    survdiff_res <- survdiff(Surv(time, death) ~ groups, data = data)
    data$groups = groups
    pairwise_p <- pairwise_survdiff(Surv(time, death) ~ groups, data = data, p.adjust.method = "fdr")
    pvals <- pairwise_p[["p.value"]]
    get_p <- function(mat, a, b) {
        val <- tryCatch(mat[a, b], error = function(e) NA)
        if (is.na(val)) {
            val <- tryCatch(mat[b, a], error = function(e) NA)
        }
        return(val)
    }
    fmt_p <- function(x) ifelse(is.na(x), NA, ifelse(x < 0.001, "<0.001", sprintf("%.3f", x)))
    pairwise_p_df <- data.frame(dataname = dataname, main_title = main_title, R1vsR2 = fmt_p(get_p(pvals, "R1",
        "R2")), R2vsR3 = fmt_p(get_p(pvals, "R2", "R3")), R3vsR4 = fmt_p(get_p(pvals, "R3", "R4")))
    write.csv(pairwise_p_df, file = paste0(folder, "/", dataname, "_", main_title, "_pairwise_p_km.csv"), row.names = FALSE)
    statistic <- round(survdiff_res$chisq, 2)
    p_value <- clinical_logrank_pvalue(survdiff_res)
    annotation_text <- if (!is.finite(p_value)) {
        sprintf("atop(scriptstyle(p == NA), scriptstyle(chi^2 == %.2f))", statistic)
    }
    else if (p_value < 0.001) {
        sprintf("atop(scriptstyle(p < 0.001), scriptstyle(chi^2 == %.2f))", statistic)
    }
    else {
        sprintf("atop(scriptstyle(p == %.3f), scriptstyle(chi^2 == %.2f))", p_value, statistic)
    }
    p3 <- ggsurvplot(fit, data = data, conf.int = TRUE, risk.table = TRUE, xlab = "Time (months)", ylab = "Survival Probability",
        ggtheme = theme_classic2(base_size = fontsize, base_family = "Times New Roman"), legend.title.size = fontsize,
        legend.text.size = fontsize, fontsize = fontsize, font.main = fontsize, font.x = fontsize, font.y = fontsize,
        font.tickslab = fontsize, palette = color_palette, legend.labs = legend_labs, ylim = ylim, legend.title = "",
        tables.height = 0.2, break.x.by = 20, xlim = c(0, 60), pval = FALSE, risk.table.y.text = TRUE, risk.table.fontsize = fontsize/ggplot2::.pt,
        font.family = "Times New Roman", tables.theme = theme_classic2(base_size = fontsize, base_family = "Times New Roman") +
            theme(axis.text.x = element_text(size = fontsize, family = "Times New Roman"), axis.text.y = element_text(size = fontsize,
                family = "Times New Roman"), axis.title = element_text(size = fontsize, family = "Times New Roman")),
        legend = "top")
    if (return_components) {
        p3$fit <- fit
        p3$statistic <- statistic
        p3$p_value <- p_value
        return(p3)
    }
    p3$plot <- p3$plot + annotate("text", x = annotation_pos["x"], y = annotation_pos["y"], label = annotation_text,
        size = 10, color = "black", family = "Times New Roman", parse = TRUE, vjust = 1.2) + theme(plot.caption = element_blank())
    if (dataname == "ukb" && main_title %in% c("BODE", "Updated BODE", "ADO")) {
        p3$table <- p3$table + aes(hjust = ifelse(time == 0, 0.5 - 1.25/nchar(llabels), 0.5))
    }
    p3$table <- p3$table + ylab("Strata") + xlab("Time (months)") + theme(axis.title.x = element_text(size = fontsize,
        family = "Times New Roman"), axis.title.y = element_text(size = fontsize, family = "Times New Roman"))
    (p3$plot + theme(legend.position = "top"))/p3$table + plot_layout(heights = c(3, 1)) + plot_annotation(title = main_title,
        theme = theme(plot.title = element_text(size = fontsize, hjust = 0.5, family = "Times New Roman")))
}
save_survival_plot <- function(plot, filename_prefix, size = 8) {
    png_filename <- paste0(filename_prefix, ".png")
    ggsave(filename = png_filename, plot = plot, width = size, height = size + 1, dpi = 600, units = "in", device = "png")
    pdf_filename <- paste0(filename_prefix, ".pdf")
    ggsave(filename = pdf_filename, plot = plot, width = size, height = size + 1, units = "in", device = cairo_pdf)
}
library(Hmisc)
compute_cpe <- function(predictor, outcome, time) {
    cpe_result <- rcorr.cens(-predictor, Surv(time, outcome))
    c_index <- unname(cpe_result["C Index"])
    se <- unname(cpe_result["S.D."])/2
    data.frame(CPE = c_index, SE = se, Lower = c_index - 1.96 * se, Upper = c_index + 1.96 * se)
}
clinical_cox_working_score <- function(values, predictor_name = NULL) {
    if (!is.null(predictor_name) && length(predictor_name) == 1L && as.character(predictor_name) == "risk_score_xgb") {
        if (!is.numeric(values) || !length(values) || any(!is.finite(values)) || any(values <= 0)) {
            stop("XGBoost-SA HR must be a nonempty, finite, strictly positive numeric vector for log(HR) conversion")
        }
        return(log(as.double(values)))
    }
    values
}
compute_brier <- function(risk_scores, outcomes, time, data) {
    fit <- coxph(Surv(time, death) ~ risk_scores, data = data, x = TRUE)
    sf <- survfit(fit, newdata = data)
    S <- summary(sf, times = 60)$surv
    calibrated <- 1 - as.numeric(S)
    errors <- (outcomes - calibrated)^2
    result <- data.frame(Brier = mean(errors), SE = sd(errors)/sqrt(length(errors)), Lower = mean(errors) - 1.96 *
        sd(errors)/sqrt(length(errors)), Upper = mean(errors) + 1.96 * sd(errors)/sqrt(length(errors)))
    attr(result, "probabilities") <- calibrated
    result
}
compute_auc <- function(predictor, response) {
    roc_obj <- roc(response, predictor)
    ci <- ci.auc(roc_obj)
    data.frame(AUC = auc(roc_obj), SE = sqrt(var(roc_obj)), Lower = ci[1], Upper = ci[3])
}
uno_pair_contributions <- function(predictor, outcome, time, train_outcome = outcome, train_time = time, upper_time = max(time)) {
    n <- length(time)
    if (length(predictor) != n || length(outcome) != n || !n || any(!is.finite(c(predictor, outcome, time, train_outcome,
        train_time))) || any(time < 0) || any(train_time < 0) || any(!outcome %in% 0:1) || length(train_time) !=
        length(train_outcome) || !length(train_time) || any(!train_outcome %in% 0:1) || length(upper_time) != 1L ||
        !is.finite(upper_time))
        stop("Invalid Uno C input lengths, outcomes, times or scores")
    event <- outcome == 1 & time < upper_time & time < max(time)
    weights <- numeric(n)
    if (any(event)) {
        if (!any(train_outcome == 0 & train_time <= max(time[event]))) {
            g <- rep(1, sum(event))
        }
        else {
            censor <- .C(get("C_km_Daim", asNamespace("survAUC")), surv = double(length(train_time)), time = as.double(train_time),
                status = as.double(1 - train_outcome), n = as.integer(length(train_time)))
            index <- findInterval(time[event], censor$time)
            g <- c(1, censor$surv)[index + 1L]
        }
        positions <- which(event)
        supported <- g > 0
        weights[positions[supported]] <- 1/g[supported]^2
        event[positions[!supported]] <- FALSE
    }
    ranks <- match(predictor, sort(unique(predictor)))
    nr <- max(ranks)
    groups <- split(seq_len(n), factor(time, levels = sort(unique(time))))
    forward_num <- forward_den <- backward_num <- backward_den <- numeric(n)
    tree <- numeric(nr)
    update <- function(k, value) {
        while (k <= nr) {
            tree[k] <<- tree[k] + value
            k <- k + bitwAnd(k, -k)
        }
    }
    prefix <- function(k) {
        value <- 0
        while (k > 0L) {
            value <- value + tree[k]
            k <- k - bitwAnd(k, -k)
        }
        value
    }
    total <- 0
    pairs <- 0
    for (group in rev(groups)) {
        for (i in group[event[group]]) {
            lo <- prefix(ranks[i] - 1L)
            eq <- prefix(ranks[i]) - lo
            forward_num[i] <- weights[i] * (lo + 0.5 * eq)
            forward_den[i] <- weights[i] * total
            pairs <- pairs + total
        }
        for (i in group) update(ranks[i], 1)
        total <- total + length(group)
    }
    tree[] <- 0
    total <- 0
    for (group in groups) {
        for (i in group) {
            le <- prefix(ranks[i])
            lo <- prefix(ranks[i] - 1L)
            backward_num[i] <- total - le + 0.5 * (le - lo)
            backward_den[i] <- total
        }
        for (i in group[event[group]]) update(ranks[i], weights[i])
        total <- total + sum(weights[group])
    }
    numerator <- sum(forward_num)
    denominator <- sum(forward_den)
    remaining <- denominator - forward_den - backward_den
    deleted <- ifelse(remaining > 0, (numerator - forward_num - backward_num)/remaining, NA_real_)
    list(estimate = if (denominator > 0) numerator/denominator else NA_real_, deleted = deleted, pairs = pairs,
        reason = if (denominator > 0) "" else "no_comparable_pairs")
}
compute_uno_c <- function(predictor, outcome, time, train_outcome = NULL, train_time = NULL, upper_time = NULL,
    bootstrap = TRUE, n_boot = 200, seed = 123, ci_method = c("normal", "percentile")) {
    ci_method <- match.arg(ci_method)
    if (xor(is.null(train_time), is.null(train_outcome)))
        stop("Training times and outcomes must be supplied together")
    external <- !is.null(train_time)
    if (!external) {
        train_time <- time
        train_outcome <- outcome
    }
    if (is.null(upper_time))
        upper_time <- max(time)
    point <- uno_pair_contributions(predictor, outcome, time, train_outcome, train_time, upper_time)
    n <- length(time)
    se <- lower <- upper <- NA_real_
    replicates <- numeric()
    no_early_censor <- !any(outcome == 0 & time < upper_time) && !any(train_outcome == 0 & train_time < upper_time)
    method <- "point_only"
    if (bootstrap && is.finite(point$estimate)) {
        if (no_early_censor) {
            method <- "patient_delete_one"
            if (all(is.finite(point$deleted)))
                se <- sqrt((n - 1)/n * sum((point$deleted - mean(point$deleted))^2))
        }
        else {
            method <- "synchronized_ipcw_bootstrap"
            if (n_boot < 2L)
                stop("IPCW requires at least two resamples")
            set.seed(seed)
            replicates <- vapply(seq_len(n_boot), function(b) {
                idx <- sample.int(n, n, replace = TRUE)
                train_idx <- if (external)
                  sample.int(length(train_time), length(train_time), replace = TRUE)
                else idx
                uno_pair_contributions(predictor[idx], outcome[idx], time[idx], train_outcome[train_idx], train_time[train_idx],
                  upper_time)$estimate
            }, numeric(1))
            if (all(is.finite(replicates)))
                se <- stats::sd(replicates)
        }
        if (ci_method == "percentile" && length(replicates) && all(is.finite(replicates))) {
            ci <- stats::quantile(replicates, c(0.025, 0.975), names = FALSE)
            lower <- ci[1]
            upper <- ci[2]
        }
        else {
            lower <- point$estimate - 1.96 * se
            upper <- point$estimate + 1.96 * se
        }
    }
    result <- data.frame(UnoC = point$estimate, SE = se, Lower = lower, Upper = upper, comparable_pairs = point$pairs,
        status = if (!is.finite(point$estimate))
            "not_estimable"
        else if (length(unique(predictor)) == 1L)
            "constant_score"
        else "ok", reason = if (length(unique(predictor)) == 1L && is.finite(point$estimate))
            "Constant score"
        else point$reason, inference = method)
    attr(result, "deleted") <- point$deleted
    attr(result, "replicates") <- replicates
    result
}
analyze_models <- function(data, predictors, outcome, time, include_uno_c = TRUE) {
    metrics <- list()
    updated_probabilities <- list()
    for (model_name in names(predictors)) {

        predictor <- data[[predictors[[model_name]]]]
        cpe <- compute_cpe(predictor, data[[outcome]], data[[time]])

        brier_predictor <- clinical_cox_working_score(predictor, predictors[[model_name]])
        brier <- compute_brier(brier_predictor, data[[outcome]], data[[time]], data)

        updated_probabilities[[model_name]] <- attr(brier, "probabilities")
        auc <- compute_auc(predictor, data[[outcome]])

        if (isTRUE(include_uno_c)) {
            uno_c <- compute_uno_c(predictor, data[[outcome]], data[[time]], bootstrap = TRUE, n_boot = 200, seed = 123,
                ci_method = "normal")

            UnoC <- uno_c$UnoC
            UnoC_SE <- uno_c$SE
            UnoC_Lower <- uno_c$Lower
            UnoC_Upper <- uno_c$Upper
        }
        else {
            UnoC <- NA_real_
            UnoC_SE <- NA_real_
            UnoC_Lower <- NA_real_
            UnoC_Upper <- NA_real_
        }
        metrics[[model_name]] <- data.frame(Model = model_name, CPE = cpe$CPE, CPE_SE = cpe$SE, CPE_Lower = cpe$Lower,
            CPE_Upper = cpe$Upper, Brier = brier$Brier, B_SE = brier$SE, B_Lower = brier$Lower, B_Upper = brier$Upper,
            AUC = auc$AUC, A_SE = auc$SE, A_Lower = auc$Lower, A_Upper = auc$Upper, UnoC = UnoC, UnoC_SE = UnoC_SE,
            UnoC_Lower = UnoC_Lower, UnoC_Upper = UnoC_Upper)
    }

    result <- do.call(rbind, metrics)
    attr(result, "updated_probabilities") <- updated_probabilities
    result
}
clinical_paired_comparisons <- function(data, models, cohort, reference_model = "CMNU-Con", metrics = c("AUC",
    "CPE", "Brier", "UnoC"), probabilities = NULL, probability_source = "", brier_models = head(names(models),
    4L), horizon = 60, n_boot = 200, seed = 123, brier_probability_scope = c("frozen_5yr_probability", "ukb_updated_5yr_probability")) {
    brier_probability_scope <- match.arg(brier_probability_scope)
    if (is.null(names(models)) || anyDuplicated(names(models)) || !reference_model %in% names(models) || !all(unname(unlist(models)) %in%
        names(data)) || !all(c("time", "death") %in% names(data)) || any(!is.finite(c(data$time, data$death))) ||
        any(!data$death %in% 0:1) || any(data$time < 0) || any(!metrics %in% c("AUC", "CPE", "Brier", "UnoC")))
        stop("Invalid models, outcomes or metrics for paired comparison")
    rows <- list()
    for (metric in metrics) {
        family <- if (metric == "Brier")
            intersect(names(models), brier_models)
        else names(models)
        others <- setdiff(family, reference_model)
        if (!length(others))
            next
        for (model in others) {
            a <- as.numeric(data[[models[[reference_model]]]])
            b <- as.numeric(data[[models[[model]]]])
            keep <- is.finite(a) & is.finite(b)
            reason <- ""
            delta <- se <- p <- NA_real_
            n <- sum(keep)
            events <- sum(data$death[keep])
            method <- switch(metric, AUC = "paired_DeLong", CPE = "joint_concordance_IJ", Brier = "paired_frozen_loss",
                UnoC = "paired_patient_delete_one")
            scope <- if (metric == "Brier")
                brier_probability_scope
            else "saved_risk_score"
            if (metric == "Brier" && scope == "ukb_updated_5yr_probability")
                method <- "paired_updated_loss"
            source <- if (metric == "Brier")
                probability_source
            else "patient_scores"
            tryCatch({
                if (metric == "Brier") {
                  if (is.null(probabilities[[reference_model]]) || is.null(probabilities[[model]]) || !nzchar(probability_source))
                    stop(if (brier_probability_scope == "frozen_5yr_probability")
                      "missing_traceable_frozen_probability"
                    else "missing_traceable_updated_probability")
                  a <- probabilities[[reference_model]]
                  b <- probabilities[[model]]
                  if (length(a) != nrow(data) || length(b) != nrow(data))
                    stop("probability_patient_length_mismatch")
                  if (any(is.finite(c(a, b)) & (c(a, b) < 0 | c(a, b) > 1)))
                    stop("probability_outside_0_1")
                  keep <- is.finite(a) & is.finite(b) & (data$time >= horizon | data$death == 1)
                  n <- sum(keep)
                  events <- sum(data$death[keep] == 1 & data$time[keep] <= horizon)
                }
                if (n < 2L)
                  stop("insufficient_complete_patients")
                a <- a[keep]
                b <- b[keep]
                time <- data$time[keep]
                y <- data$death[keep]
                if (metric == "AUC") {
                  if (any(table(factor(y, levels = 0:1)) < 2L))
                    stop("insufficient_cases_or_controls")
                  ra <- pROC::roc(y, a, levels = c(0, 1), direction = "<", quiet = TRUE)
                  rb <- pROC::roc(y, b, levels = c(0, 1), direction = "<", quiet = TRUE)
                  delta <- as.numeric(pROC::auc(ra) - pROC::auc(rb))
                  se <- sqrt(max(0, as.numeric(pROC::var(ra, method = "delong") + pROC::var(rb, method = "delong") -
                    2 * pROC::cov(ra, rb, method = "delong"))))
                }
                else if (metric == "CPE") {
                  joint <- survival::concordance(survival::Surv(time, y) ~ a + b, reverse = TRUE, timefix = FALSE)
                  delta <- unname(joint$concordance[1] - joint$concordance[2])
                  se <- sqrt(max(0, as.numeric(c(1, -1) %*% joint$var %*% c(1, -1))))
                }
                else if (metric == "Brier") {
                  target <- as.integer(y == 1 & time <= horizon)
                  loss <- (target - a)^2 - (target - b)^2
                  delta <- mean(loss)
                  se <- stats::sd(loss)/sqrt(n)
                }
                else {
                  ua <- compute_uno_c(a, y, time, upper_time = horizon, n_boot = n_boot, seed = seed)
                  ub <- compute_uno_c(b, y, time, upper_time = horizon, n_boot = n_boot, seed = seed)
                  delta <- ua$UnoC - ub$UnoC
                  method <- paste0("paired_", ua$inference)
                  values <- if (ua$inference == "patient_delete_one")
                    attr(ua, "deleted") - attr(ub, "deleted")
                  else attr(ua, "replicates") - attr(ub, "replicates")
                  if (length(values) < 2L || any(!is.finite(values)))
                    stop(if (nzchar(ua$reason))
                      ua$reason
                    else "incomplete_paired_replicates")
                  se <- if (ua$inference == "patient_delete_one")
                    sqrt((n - 1)/n * sum((values - mean(values))^2))
                  else stats::sd(values)
                }
                if (!all(is.finite(c(delta, se))))
                  stop("nonfinite_paired_statistics")
                p <- if (se == 0)
                  if (abs(delta) < 1e-14)
                    1
                  else 0
                else 2 * stats::pnorm(-abs(delta/se))
            }, error = function(e) {
                reason <<- conditionMessage(e)
                p <<- NA_real_
            })
            rows[[length(rows) + 1L]] <- data.frame(cohort = cohort, metric = metric, Model1 = reference_model,
                Model2 = model, Diff = delta, SE = se, Lower = delta - 1.96 * se, Upper = delta + 1.96 * se, p_raw = p,
                p_value = p, p_adj = NA_real_, n = n, events = events, probability_scope = scope, source = source,
                method = method, planned_comparisons = length(others), estimable_comparisons = NA_integer_, status = if (is.finite(p))
                  "ok"
                else "not_estimable", reason = reason)
        }
    }
    result <- do.call(rbind, rows)
    for (metric in unique(result$metric)) {
        i <- which(result$metric == metric)
        result$p_adj[i] <- stats::p.adjust(result$p_raw[i], method = "BH", n = length(i))
        result$estimable_comparisons[i] <- sum(is.finite(result$p_raw[i]))
    }
    result
}
clinical_updated_brier <- function(data, models, metrics, output_folder, score_file) {
    columns <- c("Brier", "B_SE", "B_Lower", "B_Upper")
    updated <- paste0(columns, "_updated")
    if (!all(updated %in% names(metrics)) || anyDuplicated(metrics$Model) || !setequal(names(models), metrics$Model) ||
        any(!is.finite(as.matrix(data[, unlist(models), drop = FALSE]))) || any(!data$death %in% 0:1) || any(!is.finite(data$time)) ||
        any(data$time < 0) || any(data$time < 60 & data$death == 0) || any(data$time > 60 & data$death == 1))
        stop("Updated Brier requires complete five-year outcomes and scores for all seven models")










    probabilities <- attr(metrics, "updated_probabilities")
    if (!all(names(models) %in% names(probabilities))) stop("Missing probabilities from the cohort-updated model evaluation")
    path <- file.path(output_folder, "UKB_updated_brier_predictions.rds")


    saveRDS(list(row_index = seq_len(nrow(data)), probabilities = probabilities, source_score = basename(score_file),
        probability_scope = "ukb_updated_5yr_probability"), path)
    pairs <- clinical_paired_comparisons(data, models, "UKB", metrics = "Brier", probabilities = probabilities,





        brier_models = names(models), probability_source = basename(path), brier_probability_scope = "ukb_updated_5yr_probability")
    write.csv(pairs, file.path(output_folder, "UKB_clinical_paired_comparisons_updated_brier.csv"), row.names = FALSE)
    result <- metrics
    result[columns] <- metrics[updated]
    list(metrics = result, pairs = pairs)
}
clinical_frozen_brier_summary <- function(metrics, data, probabilities = NULL, horizon = 60) {
    for (column in c("Brier", "B_SE", "B_Lower", "B_Upper")) {
        metrics[[paste0(column, "_updated")]] <- metrics[[column]]
        metrics[[column]] <- NA_real_
    }
    metrics$Brier_probability_scope <- "frozen_5yr_probability"
    for (i in seq_len(nrow(metrics))) {
        probability <- probabilities[[as.character(metrics$Model[i])]]
        if (is.null(probability))
            next
        if (length(probability) != nrow(data) || any(!is.finite(probability)) || any(probability < 0 | probability >
            1))
            stop("Invalid frozen probabilities")
        keep <- data$time >= horizon | data$death == 1
        loss <- (as.integer(data$death[keep] == 1 & data$time[keep] <= horizon) - probability[keep])^2
        if (length(loss) < 2L)
            next
        value <- mean(loss)
        se <- stats::sd(loss)/sqrt(length(loss))
        metrics[i, c("Brier", "B_SE", "B_Lower", "B_Upper")] <- c(value, se, value - 1.96 * se, value + 1.96 *
            se)
    }
    metrics
}
plot_metrics <- function(metrics, metric, ylab, comparisons_data = NULL, colors = NULL, y_expand = 0, signif_levels = c(0.05,
    0.01, 0.001), fontsize = 23, breaks = c(0, 0.5, 1), y_max_limit = NULL, y_start = 0, base_height_add = 0.02,
    base_y_add = 0.01, model_order = c("CMNU-Con", "CMNU-Bin", "RSF", "XGBoost-SA"), signif_labels = c("*", "**",
        "***"), decend_order = TRUE) {
    prefix <- switch(metric, UnoC = "UnoC", Brier = "B", AUC = "A", CPE = "CPE", stop(paste("Unknown metric:",
        metric)))
    df <- metrics[, c("Model", metric, paste0(prefix, "_Lower"), paste0(prefix, "_Upper"))]
    colnames(df) <- c("Model", "Estimate", "Lower", "Upper")
    model_order <- model_order
    df$Model <- factor(df$Model, levels = model_order)
    df <- df %>% arrange(factor(Model, levels = model_order))
    comparisons <- list()
    annotation_df <- data.frame()
    if (!is.null(comparisons_data)) {
        sig_pairs <- comparisons_data %>% filter(p_adj < max(signif_levels)) %>% mutate(Model1 = factor(Model1,
            levels = levels(df$Model)), Model2 = factor(Model2, levels = levels(df$Model)))

        comparisons <- lapply(1:nrow(sig_pairs), function(i) {
            c(as.character(sig_pairs$Model1[i]), as.character(sig_pairs$Model2[i]))
        })
        annotation_df <- sig_pairs %>% mutate(x = as.numeric(Model2), y = df$Upper[as.numeric(Model2)] + 1e-06,
            label = case_when(p_adj < 0.001 ~ "***", p_adj < 0.01 ~ "**", p_adj < 0.05 ~ "*", TRUE ~ ""))
    }
    p <- ggplot(df, aes(x = Model, y = Estimate, fill = Model)) + geom_col(width = 0.7, color = "black", size = 0.3) +
        geom_errorbar(aes(ymin = Lower, ymax = Upper), width = 0.2, size = 0.5) + labs(x = "", y = "", title = ylab) +
        theme_minimal() + theme(text = element_text(family = "Times New Roman", size = fontsize), axis.text.x = element_text(angle = 45,
        hjust = 1, size = fontsize), axis.text.y = element_text(size = fontsize), axis.ticks = element_line(color = "black",
        linewidth = 0.5), axis.line.y = element_line(color = "black", linewidth = 0.5), axis.line.x = element_line(color = "black",
        linewidth = 0.5), plot.title = element_text(hjust = 0.5), axis.text = element_text(family = "Times New Roman",
        size = fontsize), axis.title = element_text(family = "Times New Roman", size = fontsize), plot.caption = element_text(family = "Times New Roman",
        size = fontsize), legend.position = "none", panel.grid.major = element_blank(), panel.grid.minor = element_blank(),
        plot.margin = unit(c(1, 1, 1, 1), "cm")) + scale_y_continuous(expand = expansion(mult = c(0, y_expand)),
        breaks = breaks)
    if (!is.null(colors)) {
        if (length(colors) == nlevels(df$Model)) {
            p <- p + scale_fill_manual(values = colors)
        }
        else {
            warning("Color and model counts differ; using default colors")
        }
    }
    if (nrow(annotation_df) > 0) {
        p <- p + geom_text(data = annotation_df, aes(x = x, y = y, label = label), inherit.aes = FALSE, vjust = 0,
            hjust = 0.5, size = fontsize/ggplot2::.pt, fontface = "bold", family = "Times New Roman")
        if (is.null(y_max_limit)) {
            y_max_limit <- max(c(df$Upper, annotation_df$y), na.rm = TRUE) * 1.15

        }
        else {
            y_max_limit = y_max_limit
        }
        p <- p + coord_cartesian(ylim = c(y_start, y_max_limit))
    }
    missing <- df[!is.finite(df$Estimate), , drop = FALSE]
    if (nrow(missing)) {
        p <- p + ggplot2::geom_text(data = missing, ggplot2::aes(x = Model, y = 0, label = "NA"), inherit.aes = FALSE,
            vjust = -0.4, size = fontsize/ggplot2::.pt, family = "Times New Roman")
        if (!is.null(y_max_limit))
            p <- p + ggplot2::coord_cartesian(ylim = c(y_start, y_max_limit))
    }
    return(p)
}
calculate_roc_ci <- function(data, predictor_var) {
    roc_obj <- pROC::roc(response = data$death, predictor = data[[predictor_var]])
    sensitivities <- roc_obj$sensitivities
    specificities <- roc_obj$specificities
    cases_total <- sum(data$death == 1)
    controls_total <- sum(data$death == 0)
    se_sensitivity <- sqrt(sensitivities * (1 - sensitivities)/cases_total)
    ci_lower <- sensitivities - 1.96 * se_sensitivity
    ci_upper <- sensitivities + 1.96 * se_sensitivity
    ci_lower <- pmax(ci_lower, 0)
    ci_upper <- pmin(ci_upper, 1)
    data.frame(Specificity = specificities, Sensitivity = sensitivities, CI_Lower = ci_lower, CI_Upper = ci_upper) %>%
        dplyr::arrange(Specificity)
}
validate_frozen_data <- function(scores, outcomes = NULL, horizon_months = 60) {
    required <- c("risk_score_con", "risk_score_bin", "risk_score_rf", "risk_score_xgb")
    if (!is.data.frame(scores) || !setequal(names(scores), required) || anyDuplicated(names(scores)) || nrow(scores) <
        2L || !all(vapply(scores, is.numeric, logical(1))) || any(!is.finite(as.matrix(scores))))
        stop("Scores for all four models must be complete, finite and numeric")
    if (any(scores$risk_score_xgb <= 0) || any(scores$risk_score_rf < 0 | scores$risk_score_rf > 1)) {
        stop("XGBoost HR must be positive and RSF probabilities must be in [0, 1]")
    }
    if (!is.null(outcomes)) {
        if (!is.data.frame(outcomes) || !all(c("time", "death") %in% names(outcomes)) || nrow(outcomes) != nrow(scores) ||
            !is.numeric(outcomes$time) || !is.numeric(outcomes$death) || any(!is.finite(as.matrix(outcomes[c("time",
            "death")]))))
            stop("Outcomes must be finite numeric values aligned with score rows")
        if (any(!outcomes$death %in% c(0, 1)) || length(unique(outcomes$death)) != 2L || any(outcomes$time < 0 |
            outcomes$time > horizon_months))
            stop("Invalid five-year outcome coding or follow-up times")
        if (any(outcomes$time < horizon_months & outcomes$death == 0))
            stop("Censoring before five years prevents binary calibration evaluation")
    }
    invisible(TRUE)
}
fit_source_probability_models <- function(source_scores, source_outcomes, horizon_months = 60) {
    validate_frozen_data(source_scores, source_outcomes, horizon_months)
    if (any(source_outcomes$time <= 0))
        stop("NHANES development follow-up times must be positive")
    d <- data.frame(time = source_outcomes$time, death = source_outcomes$death, lp = source_scores$risk_score_con,
        score = source_scores$risk_score_bin, log_hr = log(source_scores$risk_score_xgb))
    withCallingHandlers({
        con <- survival::coxph(survival::Surv(time, death) ~ offset(lp), data = d, ties = "efron", model = TRUE,
            x = TRUE, y = TRUE)
        bin <- survival::coxph(survival::Surv(time, death) ~ score, data = d, ties = "efron", model = TRUE, x = TRUE,
            y = TRUE)
        xgb <- survival::coxph(survival::Surv(time, death) ~ offset(log_hr), data = d, ties = "breslow", model = TRUE,
            x = TRUE, y = TRUE)
    }, warning = function(w) stop(paste("Source Cox fit warning: ", conditionMessage(w)), call. = FALSE))
    baseline <- function(fit, reference) {
        s <- summary(survival::survfit(fit, newdata = reference), times = horizon_months)$surv
        if (length(s) != 1L || !is.finite(s) || s <= 0 || s >= 1)
            stop("Source baseline survival is not estimable")
        -log(as.numeric(s))
    }
    if (length(coef(con)) != 0L || length(coef(xgb)) != 0L || length(coef(bin)) != 1L || !is.finite(coef(bin)[1]))
        stop("Invalid source probability model coefficients")
    h_xgb <- baseline(xgb, data.frame(log_hr = 0))






    list(con = con, bin = bin, xgb = xgb, h_con = baseline(con, data.frame(lp = 0)), h_bin = baseline(bin, data.frame(score = 0)),
        h_xgb = h_xgb, gamma_bin = unname(coef(bin)[1]), horizon_months = horizon_months, n = nrow(d), events = sum(d$death))
}
predict_frozen_probabilities <- function(target_scores, source_models) {
    validate_frozen_data(target_scores)
    p <- data.frame(-expm1(-source_models$h_con * exp(target_scores$risk_score_con)), -expm1(-source_models$h_bin *
        exp(source_models$gamma_bin * target_scores$risk_score_bin)), target_scores$risk_score_rf, -expm1(-source_models$h_xgb *
        target_scores$risk_score_xgb), check.names = FALSE)
    names(p) <- c("CMNU-Con", "CMNU-Bin", "RSF", "XGBoost-SA")
    if (any(!is.finite(as.matrix(p))) || any(as.matrix(p) < 0 | as.matrix(p) > 1))
        stop("Invalid fixed predicted probabilities")
    p
}
evaluate_frozen_calibration <- function(probabilities, target_outcomes, epsilon = 1e-06) {
    if (!is.data.frame(probabilities) || nrow(probabilities) < 2L || anyDuplicated(names(probabilities)) || !all(vapply(probabilities,
        is.numeric, logical(1))) || any(!is.finite(as.matrix(probabilities))) || any(as.matrix(probabilities) <
        0 | as.matrix(probabilities) > 1))
        stop("Evaluation probabilities must be finite and in [0, 1]")
    if (!is.data.frame(target_outcomes) || !all(c("time", "death") %in% names(target_outcomes)) || nrow(probabilities) !=
        nrow(target_outcomes) || !is.numeric(target_outcomes$death) || !is.numeric(target_outcomes$time) || any(!is.finite(as.matrix(target_outcomes[c("time",
        "death")])))) {
        stop("Evaluation outcomes are incomplete or rows do not align")
    }
    y <- target_outcomes$death
    if (any(!y %in% c(0, 1)) || length(unique(y)) != 2L || any(target_outcomes$time < 0 | target_outcomes$time >
        60) || any(target_outcomes$time < 60 & y == 0))
        stop("Five-year outcomes have a missing class, invalid coding or early censoring")
    if (length(epsilon) != 1L || !is.finite(epsilon) || epsilon <= 0 || epsilon >= 0.5)
        stop("Invalid epsilon")
    rows <- lapply(names(probabilities), function(name) {
        p <- probabilities[[name]]
        clipped <- pmin(pmax(p, epsilon), 1 - epsilon)
        z <- qlogis(clipped)
        if (length(unique(z)) < 2L)
            stop(paste(name, "has constant probabilities; calibration slope is not estimable"))
        warnings <- character()
        fit <- withCallingHandlers(list(citl = stats::glm(y ~ offset(z), family = stats::binomial()), slope = stats::glm(y ~
            z, family = stats::binomial())), warning = function(w) {
            warnings <<- c(warnings, conditionMessage(w))
            invokeRestart("muffleWarning")
        })
        if (length(warnings) || !all(vapply(fit, function(f) isTRUE(f$converged) && !isTRUE(f$boundary), logical(1)))) {
            stop(paste(name, "calibration GLM did not converge: ", paste(warnings, collapse = "; ")))
        }
        a <- unname(summary(fit$citl)$coefficients[1, 1:2])
        b <- unname(summary(fit$slope)$coefficients[2, 1:2])
        if (any(!is.finite(c(a, b))) || any(c(a[2], b[2]) <= 0))
            stop(paste(name, "has invalid calibration estimates or standard errors"))
        data.frame(model = name, n = length(y), events = sum(y), observed_risk = mean(y), mean_predicted_risk = mean(p),
            epsilon = epsilon, n_clipped = sum(p != clipped), n_zero = sum(p == 0), n_one = sum(p == 1), citl = a[1],
            citl_se = a[2], citl_lower = a[1] - 1.96 * a[2], citl_upper = a[1] + 1.96 * a[2], slope = b[1], slope_se = b[2],
            slope_lower = b[1] - 1.96 * b[2], slope_upper = b[1] + 1.96 * b[2], status = "ok")
    })
    do.call(rbind, rows)
}
generate_frozen_calibration_data <- function(probabilities, target_outcomes, metrics = NULL, n_groups = 10) {
    if (!is.data.frame(probabilities) || !all(vapply(probabilities, is.numeric, logical(1))) || any(!is.finite(as.matrix(probabilities))) ||
        any(as.matrix(probabilities) < 0 | as.matrix(probabilities) > 1) || nrow(probabilities) != nrow(target_outcomes))
        stop("Invalid curve probabilities or outcome row alignment")
    if (!all(c("time", "death") %in% names(target_outcomes)) || any(!is.finite(as.matrix(target_outcomes[c("time",
        "death")]))) || any(!target_outcomes$death %in% c(0, 1)) || any(target_outcomes$time < 0 | target_outcomes$time >
        60) || any(target_outcomes$time < 60 & target_outcomes$death == 0))
        stop("Curve outcomes have invalid coding or early censoring")
    if (is.null(metrics))
        metrics <- evaluate_frozen_calibration(probabilities, target_outcomes)
    if (length(n_groups) != 1L || !is.finite(n_groups) || n_groups < 2 || n_groups != as.integer(n_groups)) {
        stop("The number of groups must be an integer of at least two")
    }
    rows <- lapply(names(probabilities), function(name) {
        p <- probabilities[[name]]
        breaks <- unique(stats::quantile(p, seq(0, 1, length.out = n_groups + 1L)))
        if (length(breaks) < 2L)
            stop(paste(name, "cannot form nonempty risk groups"))
        groups <- cut(p, breaks, include.lowest = TRUE, labels = FALSE)
        m <- metrics[metrics$model == name, ]
        if (nrow(m) != 1L || anyNA(groups))
            stop("Curve groups or overall metrics do not match")
        do.call(rbind, lapply(sort(unique(groups)), function(g) {
            idx <- groups == g
            n <- sum(idx)
            k <- sum(target_outcomes$death[idx])
            observed <- k/n
            z <- stats::qnorm(0.975)
            center <- (observed + z^2/(2 * n))/(1 + z^2/n)
            half <- z * sqrt(observed * (1 - observed)/n + z^2/(4 * n^2))/(1 + z^2/n)
            data.frame(model = name, group = g, n = n, k = k, mean_predicted = mean(p[idx]), obs_rate = observed,
                lower = max(0, center - half), upper = min(1, center + half), calibration_in_the_large = m$citl,
                calibration_slope = m$slope)
        }))
    })
    do.call(rbind, rows)
}

run_ukb_frozen_calibration <- function(nhanes_folder, ukb_score_file, output_folder, model_config, nhanes_input) {
    horizon <- 60
    epsilon <- 1e-06
    n_groups <- 10L
    score_names <- c("risk_score_con", "risk_score_bin", "risk_score_rf", "risk_score_xgb")
    model_names <- c("CMNU-Con", "CMNU-Bin", "RSF", "XGBoost-SA")
    if (!identical(names(model_config), score_names) || !identical(unname(vapply(model_config, `[[`, character(1),
        "display_name")), model_names)) {
        stop("Overall calibration requires CMNU-Con, CMNU-Bin, RSF and XGBoost-SA in that order")
    }












    existing <- file.path(output_folder, c("UKB_frozen_probability_models.rds", "UKB_frozen_predictions.rds", "UKB_calibration_metrics_frozen.csv"))
    if (any(file.exists(existing))) stop("Frozen calibration outputs already exist; choose an unused output location")
    dir.create(output_folder, recursive = TRUE, showWarnings = FALSE)
    write_table <- function(x, name) write.csv(x, file.path(output_folder, name), row.names = FALSE, fileEncoding = "UTF-8")


    source_files <- c(file.path(nhanes_folder, "risk_scores_train.csv"), file.path(nhanes_input, c("time_train5.csv", "y_train5.csv")))
    source_scores <- read.csv(source_files[1], check.names = FALSE)[paste0(score_names, "_train")]
    names(source_scores) <- score_names
    source_outcomes <- data.frame(time = read.csv(source_files[2])$PERMTH_INT, death = read.csv(source_files[3])$y5)


    source_models <- fit_source_probability_models(source_scores, source_outcomes, horizon)
    saveRDS(source_models, file.path(output_folder, "UKB_frozen_probability_models.rds"))
    write_table(data.frame(model = model_names, method = c("source_fixed_lp", "source_score_cox", "native_survival_probability",
        "source_fixed_hr_breslow"), source_n = source_models$n, source_events = source_models$events, horizon_months = horizon,
        ties = c("efron", "efron", "not_applicable", "breslow"), reference_score = c(0, 0, NA, 0), baseline_cumulative_hazard = c(source_models$h_con,
            source_models$h_bin, NA, source_models$h_xgb), score_coefficient = c(1, source_models$gamma_bin, NA,
            1)), "UKB_frozen_probability_parameters.csv")
    target <- read.csv(ukb_score_file, check.names = FALSE)
    target_scores <- target[score_names]
    probabilities <- predict_frozen_probabilities(target_scores, source_models)
    prediction_file <- file.path(output_folder, "UKB_frozen_predictions.rds")
    saveRDS(cbind(row_index = seq_len(nrow(probabilities)), probabilities), prediction_file)
    outcomes <- target[c("time", "death")]
    validate_frozen_data(target_scores, outcomes, horizon)
    metrics <- evaluate_frozen_calibration(probabilities, outcomes, epsilon)
    sensitivity <- metrics[FALSE, ]
    for (name in metrics$model[metrics$n_clipped > 0]) for (eps in c(1e-08, 1e-04)) {
        sensitivity <- rbind(sensitivity, evaluate_frozen_calibration(probabilities[name], outcomes, eps))
    }
    curve <- generate_frozen_calibration_data(probabilities, outcomes, metrics, n_groups)
    if (any(tapply(curve$n, curve$model, sum) != nrow(probabilities)))
        stop("Risk-group counts do not cover all observations")
    write_table(metrics, "UKB_calibration_metrics_frozen.csv")
    write_table(curve, "UKB_calibration_curve_data_frozen.csv")
    write_table(sensitivity, "UKB_calibration_boundary_sensitivity_frozen.csv")
    axis_max <- min(1, ceiling(max(curve$mean_predicted, curve$upper) * 10)/10)
    p <- plot_calibration_curve(curve, fontsize = 12, xlim = c(0, axis_max), ylim = c(0, axis_max), legendposition = "bottom",
        display_config = model_config, predicted_column = "mean_predicted", font_family = "Times New Roman")
    p <- suppressMessages(p + ggplot2::coord_fixed(ratio = 1, xlim = c(0, axis_max), ylim = c(0, axis_max)))
    p <- p + ggplot2::guides(color = ggplot2::guide_legend(ncol = 2), fill = ggplot2::guide_legend(ncol = 2)) +
        ggplot2::labs(caption = NULL) + ggplot2::theme(axis.text = ggplot2::element_text(size = 12), legend.text = ggplot2::element_text(size = 12),
        plot.caption = ggplot2::element_blank())
    figures <- file.path(output_folder, "figure")
    if (!dir.exists(figures))
        dir.create(figures, recursive = TRUE)
    ggplot2::ggsave(file.path(figures, "UKB_calibcurve_frozen.pdf"), p, width = 8, height = 8, units = "in", device = grDevices::cairo_pdf,
        family = "Times New Roman")
    ggplot2::ggsave(file.path(figures, "UKB_calibcurve_frozen.png"), p, width = 8, height = 8, units = "in", dpi = 600,
        device = "png", bg = "white")



    invisible(list(probabilities = probabilities, metrics = metrics, curve_data = curve, plot = p))
}
calibration_logit_metrics <- function(probability, outcome, epsilon = 1e-06) {
    if (!is.numeric(probability) || length(probability) != length(outcome) || any(!is.finite(probability)) || any(probability <
        0 | probability > 1) || anyNA(outcome) || any(!outcome %in% c(0, 1)) || length(epsilon) != 1L || !is.finite(epsilon) ||
        epsilon <= 0 || epsilon >= 0.5)
        stop("Invalid calibration probabilities, outcomes or epsilon")
    bounded <- pmin(pmax(probability, epsilon), 1 - epsilon)
    frame <- data.frame(response = outcome, logit_pred = qlogis(bounded))
    fit_one <- function(formula, coefficient) {
        if (length(unique(outcome)) < 2L)
            return(list(value = NA_real_, reason = "Only one outcome class"))
        if (coefficient == "logit_pred") {
            z <- frame$logit_pred
            if (length(unique(z)) < 2L)
                return(list(value = NA_real_, reason = "Constant logit probabilities"))
            if (max(z[outcome == 0]) <= min(z[outcome == 1]) || max(z[outcome == 1]) <= min(z[outcome == 0]))
                return(list(value = NA_real_, reason = "Complete or quasi-complete separation"))
        }
        fit <- stats::glm(formula, data = frame, family = stats::binomial())
        table <- coef(summary(fit))
        reason <- if (!isTRUE(fit$converged))
            "GLM did not converge"
        else if (!coefficient %in% rownames(table) || any(!is.finite(table[coefficient, 1:2])) || table[coefficient,
            2] <= 0)
            "Coefficients or standard errors are not estimable"
        else ""
        list(value = if (nzchar(reason)) NA_real_ else unname(coef(fit)[coefficient]), reason = reason)
    }
    citl <- fit_one(response ~ offset(logit_pred), "(Intercept)")
    slope <- fit_one(response ~ logit_pred, "logit_pred")
    reasons <- c(if (nzchar(citl$reason)) paste0("CITL: ", citl$reason), if (nzchar(slope$reason)) paste0("slope: ",
        slope$reason))
    list(citl = citl$value, slope = slope$value, n_clipped = sum(bounded != probability), epsilon = epsilon, status = if (length(reasons)) "non_estimable" else "ok",
        reason = paste(reasons, collapse = "; "))
}
generate_calibration_data <- function(data, predictors, outcome = "death", n_groups = 10) {
    color_mapping <- sapply(model_config, `[[`, "color")
    name_mapping <- sapply(model_config, `[[`, "display_name")
    results <- lapply(predictors, function(predictor) {
        cal_df <- data.frame(time = data$time, death = data$death, predictor_score = clinical_cox_working_score(data[[predictor]],
            predictor))
        fit <- coxph(Surv(time, death) ~ predictor_score, data = cal_df, x = TRUE)
        sf <- survfit(fit, newdata = cal_df)
        S <- summary(sf, times = 60)$surv
        data$calibrated <- 1 - as.numeric(S)
        logit_metrics <- calibration_logit_metrics(data$calibrated, data[[outcome]])
        calibration_in_the_large <- logit_metrics$citl
        calibration_slope <- logit_metrics$slope
        breaks <- unique(quantile(data$calibrated, probs = seq(0, 1, length.out = n_groups + 1)))
        if (length(breaks) < 2) {
            data$group <- rep(1L, nrow(data))
        }
        else {
            data$group <- cut(data$calibrated, breaks = breaks, include.lowest = TRUE, labels = FALSE)
        }
        group_stats <- lapply(1:n_groups, function(g) {
            group_data <- data[data$group == g, ]
            if (nrow(group_data) == 0)
                return(NULL)
            km <- survfit(Surv(time, death) ~ 1, data = group_data)
            km_sum <- summary(km, times = 60)
            surv60 <- if (length(km_sum$surv))
                km_sum$surv[1]
            else NA_real_
            lower60 <- if (length(km_sum$lower))
                km_sum$lower[1]
            else NA_real_
            upper60 <- if (length(km_sum$upper))
                km_sum$upper[1]
            else NA_real_
            data.frame(model = name_mapping[predictor], mean_calibrated = mean(group_data$calibrated), obs_rate = 1 -
                surv60, n = nrow(group_data), k = sum(group_data[[outcome]]))
        }) %>% bind_rows()
        if (nrow(group_stats) > 0) {
            ci <- binom.confint(group_stats$k, group_stats$n, methods = "wilson")
            group_stats <- cbind(group_stats, ci[, c("lower", "upper")])
            group_stats$calibration_in_the_large <- calibration_in_the_large
            group_stats$calibration_slope <- calibration_slope
            group_stats$logit_n_clipped <- logit_metrics$n_clipped
            group_stats$logit_epsilon <- logit_metrics$epsilon
            group_stats$status <- logit_metrics$status
            group_stats$reason <- logit_metrics$reason
        }
        group_stats
    }) %>% bind_rows()
    return(results)
}
plot_calibration_curve <- function(calib_data, fontsize = 18, xlim = c(0, 0.2), ylim = c(0, 0.2), legendposition = c(0.85,
    0.2), use_flexible = FALSE, flex_span = 0.75, show_points = TRUE, display_config = NULL, predicted_column = "mean_calibrated",
    font_family = "Times New Roman") {
    if (is.null(display_config))
        display_config <- get("model_config", envir = parent.frame())
    display_order <- sapply(display_config, `[[`, "display_name")
    color_values <- sapply(display_config, `[[`, "color")
    names(color_values) <- display_order
    if (!("calibration_in_the_large" %in% names(calib_data)) || !("calibration_slope" %in% names(calib_data))) {
        stop("calib_data requires calibration_in_the_large and calibration_slope columns from generate_calibration_data")
    }
    suppressWarnings({
        calib_summary <- calib_data %>% dplyr::group_by(model) %>% dplyr::summarise(calibration_in_the_large = unique(calibration_in_the_large)[1],
            calibration_slope = unique(calibration_slope)[1], .groups = "drop")
    })
    format_num <- function(x) formatC(x, digits = 3, format = "f")
    label_map <- setNames(paste0(calib_summary$model, " (", format_num(calib_summary$calibration_in_the_large),
        ";", format_num(calib_summary$calibration_slope), ")"), calib_summary$model)
    legend_labels <- label_map[display_order]
    {
        p <- ggplot(calib_data, aes(x = .data[[predicted_column]], y = obs_rate, color = model)) + geom_abline(intercept = 0,
            slope = 1, linetype = "dashed", color = "grey50", linewidth = 0.8)
        if (use_flexible) {
            p <- p + geom_smooth(method = "loess", se = FALSE, formula = y ~ x, span = flex_span, linewidth = 1.2)
            if (isTRUE(show_points)) {
                p <- p + geom_point(size = 2)
            }
        }
        else {
            p <- p + geom_ribbon(aes(ymin = lower, ymax = upper, fill = model), alpha = 0.2, colour = NA) + geom_line(linewidth = 1.2) +
                geom_point(size = 2.5)
        }
        p + scale_color_manual(values = color_values, breaks = display_order, labels = legend_labels) + scale_fill_manual(values = color_values,
            breaks = display_order, labels = legend_labels) + coord_cartesian(xlim = xlim, ylim = ylim) + labs(x = "Predicted Probability",
            y = "Observed Risk", color = "", fill = "") + theme_minimal(base_size = fontsize, base_family = font_family) +
            theme(text = element_text(family = font_family), axis.title = element_text(size = fontsize, face = "plain"),
                axis.text = element_text(size = fontsize), legend.text = element_text(size = fontsize), legend.title = element_text(face = "bold"),
                panel.grid.major = element_blank(), panel.grid.minor = element_blank(), legend.position = legendposition,
                axis.ticks = element_line(color = "black"), axis.ticks.length = unit(0.2, "cm"), axis.line = element_line(color = "black",
                  linewidth = 0.5))
    }
}
calculate_nri_idi <- function(indat, x_old, x_new, t0 = 60, npert = 1000, seed1 = 42L) {
    indat <- as.matrix(indat)
    x_old <- as.matrix(x_old)
    x_new <- as.matrix(x_new)
    if (!is.numeric(indat) || ncol(indat) != 2L || nrow(indat) < 2L || !is.numeric(x_old) || !is.numeric(x_new) ||
        nrow(x_old) != nrow(indat) || nrow(x_new) != nrow(indat) || ncol(x_old) < 1L || ncol(x_new) < 1L || any(!is.finite(c(indat,
        x_old, x_new))) || any(indat[, 1] < 0) || !all(indat[, 2] %in% c(0, 1)) || length(unique(indat[, 2])) !=
        2L || length(t0) != 1L || !is.finite(t0) || t0 <= 1e-06 || length(npert) != 1L || !is.finite(npert) ||
        npert < 2 || npert != as.integer(npert)) {
        stop("Invalid NRI/IDI inputs, outcomes, times or perturbation count")
    }
    at_horizon <- indat[, 2] == 1 & indat[, 1] == t0
    indat[at_horizon, 1] <- t0 - 1e-06
    if (!any(indat[, 2] == 1 & indat[, 1] < t0) || !any(indat[, 1] >= t0)) {
        stop("NRI/IDI requires cases and controls at the target time")
    }
    if (identical(unname(x_old), unname(x_new))) {
        zero <- c(estimate = 0, lower = 0, upper = 0, p_value = 1)
        return(list(nri = zero, idi = zero, perturbations = list(raw = NULL, clean = NULL), metadata = list(perturbations_executed = FALSE,
            npert_requested = npert, npert_actual = 0L, seed = seed1, t0 = t0)))
    }
    if (any(apply(x_old, 2, function(x) length(unique(x)) < 2L)) || any(apply(x_new, 2, function(x) length(unique(x)) <
        2L))) {
        stop("NRI/IDI scores are constant; the working model cannot be fitted")
    }
    local_env <- new.env(parent = asNamespace("survIDINRI"))
    captured <- new.env(parent = emptyenv())
    original_ptb <- get("PTB.IDI.FUN", asNamespace("survIDINRI"))
    local_env$PTB.IDI.FUN <- function(...) {
        ptb <- original_ptb(...)
        captured$raw <- ptb[c("PTB.IDI", "PTB.TXI")]
        captured$stripped <- logical(2L)
        for (i in seq_along(captured$raw)) {
            key <- names(captured$raw)[i]
            vec <- captured$raw[[key]]
            stripped <- length(vec) == npert + 1L && isTRUE(vec[1L] == 0)
            if (stripped)
                vec <- vec[-1L]
            if (length(vec) != npert || any(!is.finite(vec)))
                stop("NRI/IDI perturbations have invalid lengths or non-finite values")
            ptb[[key]] <- vec
            captured$stripped[i] <- stripped
        }
        captured$clean <- ptb[c("PTB.IDI", "PTB.TXI")]
        ptb
    }
    idi_inf <- survIDINRI::IDI.INF
    environment(idi_inf) <- local_env
    started <- proc.time()[[3L]]
    result <- idi_inf(indat, covs0 = x_old, covs1 = x_new, t0 = t0, npert = npert, seed1 = seed1)
    elapsed <- proc.time()[[3L]] - started
    idi <- unname(result$m1)
    nri <- unname(result$m2)
    if (length(idi) != 4L || length(nri) != 4L || any(!is.finite(c(idi, nri))) || idi[2] > idi[3] || nri[2] > nri[3] ||
        any(c(idi[4], nri[4]) < 0 | c(idi[4], nri[4]) > 1)) {
        stop("NRI/IDI results are missing, non-finite or have reversed intervals or invalid p-values")
    }
    nri[1:3] <- 2 * nri[1:3]
    names(idi) <- names(nri) <- c("estimate", "lower", "upper", "p_value")
    counts <- lapply(captured$clean, function(v) c(negative = sum(v < 0), zero = sum(v == 0), positive = sum(v >
        0)))
    list(nri = nri, idi = idi, perturbations = list(raw = captured$raw, clean = captured$clean), metadata = list(perturbations_executed = TRUE,
        half_nri_field = "PTB.TXI", stripped_first_slot = captured$stripped, npert_requested = npert, npert_actual = length(captured$clean$PTB.IDI),
        seed = seed1, t0 = t0, counts = counts, p_raw = c(IDI = idi[4], NRI = nri[4]), p_bh_input = c(IDI = ifelse(idi[4] ==
            0, 2/npert, idi[4]), NRI = ifelse(nri[4] == 0, 2/npert, nri[4])), R_version = R.version.string, survIDINRI_version = as.character(utils::packageVersion("survIDINRI")),
        survival_version = as.character(utils::packageVersion("survival")), elapsed_seconds = elapsed))
}
new_index_cal = function(datanew_noscale, datanew) {
    datanew$bode_rs <- with(datanew_noscale, {
        fev1_score <- cut(Fev1, breaks = c(-Inf, 36, 50, 65, Inf), labels = c(3, 2, 1, 0), right = FALSE)
        mwd_score <- cut(MWD, breaks = c(-Inf, 150, 250, 350, Inf), labels = c(3, 2, 1, 0), right = FALSE)
        mmrc_score <- cut(MMRC, breaks = c(-Inf, 1, 2, 3, Inf), labels = c(0, 1, 2, 3), right = TRUE)
        bmi_score <- ifelse(BMI > 21, 0, 1)
        fev1_score <- as.numeric(as.character(fev1_score))
        mwd_score <- as.numeric(as.character(mwd_score))
        mmrc_score <- as.numeric(as.character(mmrc_score))
        bode_score <- fev1_score + mwd_score + mmrc_score + bmi_score
        bode_score
    })
    datanew$update_bode_rs = with(datanew_noscale, {
        fev1_score <- cut(Fev1, breaks = c(-Inf, 36, 65, Inf), labels = c(2, 1, 0), right = FALSE)
        mwd_score <- cut(MWD, breaks = c(-Inf, 150, 250, 350, Inf), labels = c(9, 7, 4, 0), right = FALSE)
        mmrc_score <- cut(MMRC, breaks = c(-Inf, 1, 2, 3, Inf), labels = c(0, 1, 2, 3), right = TRUE)
        bmi_score <- ifelse(BMI > 21, 0, 1)
        fev1_score <- as.numeric(as.character(fev1_score))
        mwd_score <- as.numeric(as.character(mwd_score))
        mmrc_score <- as.numeric(as.character(mmrc_score))
        ubode_score <- fev1_score + mwd_score + mmrc_score + bmi_score
        ubode_score
    })
    datanew$ado_rs <- with(datanew_noscale, {
        age_score <- cut(Age, breaks = c(-Inf, 50, 60, 70, 80, 90, Inf), labels = c(0, 1, 2, 3, 4, 5), right = FALSE)
        mmrc_score <- cut(MMRC, breaks = c(-Inf, 1, 2, 3, Inf), labels = c(0, 1, 2, 3), right = TRUE)
        fev1_score <- cut(Fev1, breaks = c(-Inf, 36, 65, Inf), labels = c(2, 1, 0), right = FALSE)
        age_score <- as.numeric(as.character(age_score))
        fev1_score <- as.numeric(as.character(fev1_score))
        mmrc_score <- as.numeric(as.character(mmrc_score))
        ado_score <- fev1_score + age_score + mmrc_score
        ado_score
    })
    return(datanew)
}
apply_binning <- function(new_data, cuts_list, num_vars) {
    for (var in names(num_vars)) {
        bin_col <- paste0(var, "_bin")
        new_data[[bin_col]] <- cut(new_data[[num_vars[[var]]]], breaks = cuts_list[[var]], include.lowest = FALSE)
    }
    new_data
}
generate_reclass_table <- function(data, base_model, new_model, cutoffs = c(0.05, 0.1, 0.2)) {
    data <- data %>% mutate(base_class = cut(base_model, breaks = c(-Inf, cutoffs, Inf), labels = paste0("Group",
        1:(length(cutoffs) + 1))), new_class = cut(new_model, breaks = c(-Inf, cutoffs, Inf), labels = paste0("Group",
        1:(length(cutoffs) + 1))))
    table_all <- table(data$base_class, data$new_class)
    table_event <- table(data$base_class[data$death == 1], data$new_class[data$death == 1])
    table_nonevent <- table(data$base_class[data$death == 0], data$new_class[data$death == 0])
    list(overall = as.data.frame.matrix(table_all), event = as.data.frame.matrix(table_event), nonevent = as.data.frame.matrix(table_nonevent))
}
risk_classification <- function(data, model_scores, base_model, output_paths = list(), cutoff_probs = c(0.25, 0.5,
    0.75), calibrate = TRUE) {
    dca_data <- data.frame(outcome = data$death)
    if (is.list(model_scores) && !is.data.frame(model_scores)) {
        model_names <- names(model_scores)
        for (nm in model_names) {
            dca_data[[nm]] <- model_scores[[nm]]
        }
    }
    else if (is.data.frame(model_scores)) {
        model_names <- colnames(model_scores)
        for (nm in model_names) {
            dca_data[[nm]] <- model_scores[[nm]]
        }
    }
    else {
        stop("model_scores must be a named list or data.frame")
    }
    time = data$time
    death = data$death
    if (isTRUE(calibrate)) {
        for (nm in model_names) {
            fit_df <- dca_data[, c("outcome", nm)]
            fit_df <- fit_df[stats::complete.cases(fit_df), , drop = FALSE]
            formula <- as.formula(paste0("Surv(time, death) ~ ", nm))
            fit <- coxph(formula, data = fit_df, x = TRUE)
            sf <- survfit(fit, newdata = fit_df)
            S <- summary(sf, times = 60)$surv
            dca_data[[nm]] <- 1 - as.numeric(S)
        }
    }
    cutoffs_base <- stats::quantile(dca_data[[base_model]], probs = cutoff_probs, na.rm = TRUE)
    target_models <- setdiff(model_names, base_model)
    reclass_results <- lapply(target_models, function(nm) {
        res <- generate_reclass_table(data = data, base_model = dca_data[[base_model]], new_model = dca_data[[nm]],
            cutoffs = as.numeric(cutoffs_base))
        overall_tbl <- res$overall
        overall_tbl_df <- data.frame(BaseGroup = rownames(overall_tbl), overall_tbl, row.names = NULL)
        if (!is.null(output_paths[[nm]]) && !is.na(output_paths[[nm]])) {
            write.csv(overall_tbl_df, file = output_paths[[nm]], row.names = FALSE)
        }
        res
    })
    names(reclass_results) <- target_models
    return(reclass_results)
}
generate_dca_plot <- function(outcome, time, model_scores, model_colors, label, output_png, output_pdf, thresholds = seq(0,
    0.25, by = 0.01), y_limits = NULL, y_breaks = seq(-0.02, 0.14, 0.02), x_limits = NULL, span = 0.2, linewidth = 1,
    width = 8, height = 6, units = "in", dpi = 600) {
    if (is.list(model_scores) && !is.data.frame(model_scores)) {
        model_names <- names(model_scores)
        dca_data <- data.frame(outcome = outcome)
        for (nm in model_names) {
            dca_data[[nm]] <- model_scores[[nm]]
        }
    }
    else if (is.data.frame(model_scores)) {
        model_names <- colnames(model_scores)
        dca_data <- data.frame(outcome = outcome, model_scores)
    }
    else {
        stop("model_scores must be a named list of numeric vectors or a data.frame.")
    }
    for (nm in model_names) {
        fit_df <- dca_data[, c("outcome", nm)]
        fit_df <- fit_df[stats::complete.cases(fit_df), , drop = FALSE]
        x_vals <- suppressWarnings(as.numeric(fit_df[[nm]]))
        formula <- as.formula(paste0("Surv(time, outcome) ~ ", nm))
        fit <- coxph(formula, data = fit_df, x = TRUE)
        sf <- survfit(fit, newdata = fit_df)
        S <- summary(sf, times = 60)$surv
        dca_data[[nm]] <- 1 - as.numeric(S)
    }
    f <- as.formula(paste("Surv(time, outcome) ~", paste(model_names, collapse = " + ")))
    lbl <- label
    dca_tbl <- dplyr::filter(tibble::as_tibble(dcurves::dca(data = dca_data, formula = f, label = lbl, time = 60,
        thresholds = thresholds)), !is.na(net_benefit))
    if (is.null(y_limits)) {
        y_limits = range(dca_tbl$net_benefit, na.rm = TRUE)

    }
    if (is.null(x_limits)) {
        x_limits <- range(thresholds, na.rm = TRUE)
    }
    color_values <- model_colors
    color_values <- c(color_values, `Treat All` = "gray60", `Treat None` = "black")
    p <- ggplot2::ggplot(dca_tbl, ggplot2::aes(x = threshold, y = net_benefit, color = label, linetype = label)) +
        geom_line(linewidth = 1.2) + ggplot2::scale_x_continuous(limits = x_limits, expand = c(0, 0)) + ggplot2::scale_y_continuous(limits = y_limits,
        breaks = y_breaks, expand = c(0, 0)) + ggplot2::scale_color_manual(values = color_values) + ggplot2::scale_linetype_manual(values = setNames(rep("solid",
        length(unique(dca_tbl$label))), unique(dca_tbl$label))) + ggplot2::labs(x = "Threshold Probability", y = "Net Benefit",
        color = "Model", linetype = "Model", size = "Model") + ggplot2::theme_bw(base_size = 16, base_family = "Times New Roman") +
        ggplot2::theme(text = ggplot2::element_text(family = "Times New Roman"), panel.grid = ggplot2::element_blank(),
            axis.text = ggplot2::element_text(size = 15, color = "black", family = "Times New Roman"))

    if (!is.null(output_png))
        ggplot2::ggsave(output_png, plot = p, width = width, height = height, units = units, dpi = dpi)
    if (!is.null(output_pdf))
        ggplot2::ggsave(output_pdf, plot = p, width = width, height = height, units = units, device = grDevices::cairo_pdf)
    invisible(p)
}
survival_ability_test = function(train_data) {
    full_fit <- coxph(Surv(time, death) ~ ., data = train_data)
    full_c <- summary(full_fit)$concordance[1]
    vars <- setdiff(names(train_data), c("time", "death"))
    results <- data.frame(variable = character(), delta_c = numeric(), stringsAsFactors = FALSE)
    for (v in vars) {
        formula_str <- paste0("Surv(time, death) ~ . - ", v)
        fit_tmp <- coxph(as.formula(formula_str), data = train_data)
        c_tmp <- summary(fit_tmp)$concordance[1]
        delta_c <- abs(c_tmp - full_c)
        results <- rbind(results, data.frame(variable = v, delta_c = delta_c))
    }
    results <- results[order(results$delta_c, decreasing = TRUE), ]
    return(results)
}
