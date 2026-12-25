source("code/nhanes/analysis_config.R")


tradeoff_config <- function() list(data = list(source_dir = "results/nhanes/figures", output_dir = "results/nhanes/pareto"),

    view = "othercompare", size_metric = "ORIGINAL_FEATURE_COUNT", style = list(width_in = 12,
        height_in = 9.2, font_family = "Times New Roman", dpi = 600L, size_limits = c(0L, 80L), size_breaks = c(10L,
            30L, 50L, 70L), max_size = 11.5), panels = list(a = list(title = "Classification parsimony", x = "ORIGINAL_FEATURE_COUNT",
        x_label = "Mean selected original variables (↓)", x_limits = c(0L, 80L), x_breaks = c(0L, 20L, 40L, 60L,
            80L), log_x = FALSE, x_minimize = TRUE, y_maximize = TRUE, readout = "LogisticRegression", y_metric = "AUC",
        y_label = "LR AUROC (↑)", y_limits = c(0.826, 0.863), y_breaks = c(0.83, 0.84, 0.85, 0.86), y_accuracy = 0.01,
        frontier_scope = "all", explicit_connector_methods = c("PLAIN_GROUP_LASSO", "ADAPTIVE_GROUP_LASSO", "LASSO_LOGISTIC",
            "LASSOCOX", "ELASTIC_NET", "BORUTA", "mySHAP", "AFS", "STABILITY_SELECTION"), preferred_arrow = list(start_x = 0.75,
            start_y = 0.25, text_x = 0.77, text_y = 0.17), x_accuracy = 1L, reference_band_delta = 0.005, label_positions = list(GRASP_GAMMA2 = c(0.25,
            0.8), PLAIN_GROUP_LASSO = c(0.24, 0.95), ADAPTIVE_GROUP_LASSO = c(0.62, 0.62), LASSO_LOGISTIC = c(0.46,
            0.96), LASSOCOX = c(0.59, 0.76), ELASTIC_NET = c(0.6, 0.9), BORUTA = c(0.45, 0.39), mySHAP = c(0.12,
            0.55), AFS = c(0.86, 0.81), STABILITY_SELECTION = c(0.22, 0.08))), b = list(title = "Probabilistic accuracy and correlation",
        x = "COR", x_label = "Mean absolute pairwise correlation (↓)", x_limits = c(0.048, 0.16), x_breaks = c(0.06,
            0.08, 0.1, 0.12, 0.14, 0.16), log_x = FALSE, x_minimize = TRUE, y_maximize = FALSE, readout = "LogisticRegression",
        y_metric = "BRIER", y_label = "LR Brier score (↓)", y_limits = c(0.0947, 0.0982), y_breaks = c(0.095,
            0.096, 0.097, 0.098), y_accuracy = 0.001, frontier_scope = "all", explicit_connector_methods = c("PLAIN_GROUP_LASSO",
            "ADAPTIVE_GROUP_LASSO", "LASSO_LOGISTIC", "LASSOCOX", "ELASTIC_NET", "BORUTA", "mySHAP", "AFS", "STABILITY_SELECTION"),
        preferred_arrow = list(start_x = 0.77, start_y = 0.6, text_x = 0.8, text_y = 0.67), x_accuracy = 0.02,
        reference_band_delta = 5e-04, label_positions = list(GRASP_GAMMA2 = c(0.13, 0.07), PLAIN_GROUP_LASSO = c(0.32,
            0.25), ADAPTIVE_GROUP_LASSO = c(0.31, 0.6), LASSO_LOGISTIC = c(0.41, 0.09), LASSOCOX = c(0.38, 0.49),
            ELASTIC_NET = c(0.58, 0.45), BORUTA = c(0.64, 0.3), mySHAP = c(0.54, 0.8), AFS = c(0.18, 0.91), STABILITY_SELECTION = c(0.8,
                0.92))), c = list(title = "Survival error and collinearity", x = "VIF", x_label = "Mean VIF (log10 scale, ↓)",
        x_limits = list(0.85, 95L), x_breaks = c(1L, 2L, 5L, 10L, 50L), log_x = TRUE, x_minimize = TRUE, y_maximize = FALSE,
        readout = "Cox", y_metric = "IPCWBRIER", y_label = "Cox IBS (↓)", y_limits = c(0.058, 0.0598), y_breaks = c(0.058,
            0.0585, 0.059, 0.0595), y_accuracy = 5e-04, frontier_scope = "complete_5_folds", explicit_connector_methods = c("PLAIN_GROUP_LASSO",
            "ADAPTIVE_GROUP_LASSO", "LASSO_LOGISTIC", "LASSOCOX", "ELASTIC_NET", "BORUTA", "mySHAP", "AFS", "STABILITY_SELECTION"),
        preferred_arrow = list(start_x = 0.79, start_y = 0.18, text_x = 0.8, text_y = 0.26), reference_band_delta = 5e-04,
        label_positions = list(GRASP_GAMMA2 = c(0.17, 0.07), PLAIN_GROUP_LASSO = c(0.37, 0.48), ADAPTIVE_GROUP_LASSO = c(0.61,
            0.34), LASSO_LOGISTIC = c(0.08, 0.55), LASSOCOX = c(0.4, 0.69), ELASTIC_NET = c(0.57, 0.87), BORUTA = c(0.52,
            0.11), mySHAP = c(0.4, 0.6), AFS = c(0.87, 0.55), STABILITY_SELECTION = c(0.2, 0.93))), d = list(title = "Threshold balance and stability",
        x = "ASM", x_label = "Adjusted stability measure (↑)", x_limits = c(0.34, 0.94), x_breaks = c(0.4, 0.5,
            0.6, 0.7, 0.8, 0.9), log_x = FALSE, x_minimize = FALSE, y_maximize = TRUE, readout = "LogisticRegression",
        y_metric = "MCC", y_label = "LR MCC (↑)", y_limits = c(0.348, 0.408), y_breaks = c(0.35, 0.37, 0.39,
            0.4), y_accuracy = 0.01, frontier_scope = "all", explicit_connector_methods = c("PLAIN_GROUP_LASSO",
            "ADAPTIVE_GROUP_LASSO", "LASSO_LOGISTIC", "LASSOCOX", "ELASTIC_NET", "BORUTA", "mySHAP", "AFS", "STABILITY_SELECTION"),
        preferred_arrow = list(start_x = 0.56, start_y = 0.19, text_x = 0.56, text_y = 0.12), x_accuracy = 0.1,
        label_positions = list(GRASP_GAMMA2 = c(0.27, 0.96), PLAIN_GROUP_LASSO = c(0.2, 0.79), ADAPTIVE_GROUP_LASSO = c(0.2,
            0.15), LASSO_LOGISTIC = c(0.43, 0.45), LASSOCOX = c(0.19, 0.7), ELASTIC_NET = c(0.12, 0.45), BORUTA = c(0.55,


            0.88), mySHAP = c(0.51, 0.65), AFS = c(0.64, 0.07), STABILITY_SELECTION = c(0.81, 0.38)))))
compute_pareto_metrics <- function(df, columns, directions) {
    values <- as.matrix(df[, columns, drop = FALSE])
    if (!nrow(values) || any(!is.finite(values)) || length(directions) != ncol(values) || any(!directions %in%
        c(-1, 1))) {
        stop("Pareto inputs must be nonempty and finite, with a direction for each objective")
    }
    values <- sweep(values, 2, directions, "*")
    dominates <- vapply(seq_len(nrow(values)), function(i) {
        vapply(seq_len(nrow(values)), function(j) {
            all(values[i, ] >= values[j, ]) && any(values[i, ] > values[j, ])
        }, logical(1))
    }, logical(nrow(values)))
    df$n_dominated <- colSums(dominates)
    df$n_dominated_by <- rowSums(dominates)
    df$is_pareto <- df$n_dominated_by == 0L
    df
}
compute_pareto_front <- function(df, x_col, y_col, x_minimize = TRUE, y_maximize = TRUE) {
    result <- compute_pareto_metrics(df, c(x_col, y_col), c(if (x_minimize) -1 else 1, if (y_maximize) 1 else -1))
    result[order(result[[x_col]], result[[y_col]], result$method_id), , drop = FALSE]
}




required_tradeoff_metrics <- function(cfg) {
    rows <- lapply(cfg$panels, function(p) data.frame(readout = c("selection", p$readout), metric = c(p$x, p$y_metric)))
    rows[[length(rows) + 1L]] <- data.frame(readout = "selection", metric = cfg$size_metric)
    unique(do.call(rbind, rows))
}
load_tradeoff <- function(input_dir = "results/nhanes/figures", output_dir = "results/nhanes/pareto") {

    packages <- c("ggplot2", "ggrepel", "patchwork", "scales", "yaml", "jsonlite", "pdftools")
    missing <- packages[!vapply(packages, requireNamespace, logical(1), quietly = TRUE)]
    if (length(missing))
        stop("Missing R packages: ", paste(missing, collapse = ", "))
    cfg <- tradeoff_config()
    cfg$data$source_dir <- input_dir
    cfg$data$output_dir <- output_dir
    if (!is.character(cfg$size_metric) || length(cfg$size_metric) != 1L || !cfg$size_metric %in% c("ORIGINAL_FEATURE_COUNT",
        "FEATURE_COUNT"))
        stop("Invalid size_metric")
    for (key in names(cfg$panels)) {
        spec <- cfg$panels[[key]]
        for (direction in c("x_minimize", "y_maximize")) {
            value <- spec[[direction]]
            if (!is.logical(value) || length(value) != 1L || is.na(value))
                stop("An explicit direction is required: ", key, "/", direction)
        }
        arrow <- unlist(spec$preferred_arrow)
        if (length(arrow) != 4L || any(!is.finite(arrow)))
            stop("Preferred coordinates must contain four finite values")
        cfg$panels[[key]]$x_limits <- unlist(cfg$panels[[key]]$x_limits)
    }
    root <- getwd()


    source_dir <- analysis_path(cfg$data$source_dir, "figure inputs")
    output_dir <- analysis_path(cfg$data$output_dir, "Pareto outputs")
    if (normalizePath(source_dir, winslash = "/") == normalizePath(output_dir, winslash = "/", mustWork = FALSE)) {
        stop("Output and frozen-input directories must differ")
    }
    paths <- file.path(source_dir, c("plot_data.csv", "resolved_methods.csv", "comparisons.csv"))
    if (!all(file.exists(paths)))
        stop("Missing frozen-input CSV files")

    read_table <- function(path) read.csv(path, stringsAsFactors = FALSE, check.names = FALSE, fileEncoding = "UTF-8")
    points <- read_table(paths[1])
    methods <- read_table(paths[2])
    methods <- methods[methods$view == cfg$view, ]
    methods <- methods[order(methods$order), ]
    reference <- unique(methods$reference)
    if (length(reference) != 1L || !reference %in% methods$method_id) stop("Missing comparison reference")
    cfg$highlight_method <- reference
    methods$label[methods$method_id == cfg$highlight_method] <- "GRASP"
    comparisons <- read_table(paths[3])
    comparisons <- comparisons[comparisons$view == cfg$view & comparisons$reference == cfg$highlight_method, ]
    if (nrow(methods) != 10L || anyDuplicated(methods$method_id) || !cfg$highlight_method %in% methods$method_id ||
        any(!grepl("^#[0-9A-Fa-f]{6}$", methods$color)))
        stop("Invalid ten-method comparison or color registry")
    required <- required_tradeoff_metrics(cfg)
    for (id in methods$method_id) for (j in seq_len(nrow(required))) {
        spec <- required[j, ]
        row <- points[points$method_id == id & points$readout == spec$readout & points$metric == spec$metric, ]
        if (nrow(row) != 1L || !is.finite(row$estimate) || row$status != "ok")
            stop("Missing, duplicate or non-finite metric: ", id, "/", spec$metric)







        maximum <- if (spec$metric %in% c("ASM", "JI")) 10L else 5L
        if (!is.finite(row$n_valid) || row$n_valid < 1L || row$n_valid > maximum)
            stop("Invalid number of available folds: ", id, "/", spec$metric)
        positive <- spec$metric %in% c("VIF", "ORIGINAL_FEATURE_COUNT", "FEATURE_COUNT") || any(vapply(cfg$panels,
            function(p) isTRUE(p$log_x) && p$x == spec$metric, logical(1)))
        if (positive && row$estimate <= 0)
            stop("Size and log-scale metrics must be positive")
    }
    highlight_tau <- methods$tau[methods$method_id == cfg$highlight_method]
    if (length(highlight_tau) != 1L || !is.finite(highlight_tau))
        stop("Missing highlighted tau")
    font <- systemfonts::match_font(cfg$style$font_family)$path
    if (!file.exists(font) || !isTRUE(capabilities("cairo")))
        stop("Times New Roman or Cairo is unavailable")



    list(cfg = cfg, root = root, source_dir = source_dir, output_dir = output_dir,
        points = points, methods = methods, comparisons = comparisons, highlight_tau = highlight_tau)
}
tradeoff_summary <- function(input) {
    reference <- input$cfg$highlight_method
    required <- required_tradeoff_metrics(input$cfg)
    rows <- input$points[input$points$method_id %in% input$methods$method_id & paste(input$points$readout, input$points$metric) %in%
        paste(required$readout, required$metric), ]
    result <- lapply(seq_len(nrow(rows)), function(i) {
        row <- rows[i, ]
        ref <- rows[rows$method_id == reference & rows$readout == row$readout & rows$metric == row$metric, ]
        prediction <- row$readout != "selection"
        out <- data.frame(method_id = row$method_id, readout = row$readout, metric = row$metric, estimate = row$estimate,
            n_valid = row$n_valid, estimate_lower_95 = if (prediction)
                row$lower
            else NA_real_, estimate_upper_95 = if (prediction)
                row$upper
            else NA_real_, reference_plot_mean = ref$estimate, reference_common_mean = NA_real_, method_common_mean = NA_real_,
            n_pairs = NA_integer_, n_common_folds = NA_integer_, common_folds = NA_character_, delta_comparator_minus_grasp = row$estimate -
                ref$estimate, se_jackknife = NA_real_, ci_lower_95 = NA_real_, ci_upper_95 = NA_real_, p_value = NA_real_,
            p_adj = NA_real_, inference_note = if (prediction)
                "paired_patient_jackknife_common_valid_folds"
            else "descriptive_only_dependent_folds", stringsAsFactors = FALSE)
        if (prediction && row$method_id != reference) {
            cmp <- input$comparisons[input$comparisons$method_id == row$method_id & input$comparisons$readout ==
                row$readout & input$comparisons$metric == row$metric, ]
            if (nrow(cmp) != 1L || cmp$status != "ok" || cmp$test != "paired_patient_jackknife" || any(!is.finite(c(cmp$difference,

                cmp$se_jackknife))) || cmp$se_jackknife < 0 || cmp$n_pairs != row$n_patients ||
                cmp$n_common_folds != length(intersect(jsonlite::fromJSON(row$valid_folds), jsonlite::fromJSON(ref$valid_folds))) ||
                abs(cmp$difference - (cmp$method_common_mean - cmp$reference_common_mean)) > 1e-12) {
                stop("Invalid paired prediction comparison: ", row$method_id, "/", row$metric)
            }
            for (name in c("reference_common_mean", "method_common_mean", "n_pairs", "n_common_folds", "common_folds",
                "se_jackknife", "p_value", "p_adj")) out[[name]] <- cmp[[name]]
            out$delta_comparator_minus_grasp <- cmp$difference
            out$ci_lower_95 <- cmp$difference - 1.96 * cmp$se_jackknife
            out$ci_upper_95 <- cmp$difference + 1.96 * cmp$se_jackknife
        }
        else if (prediction) {
            out$reference_common_mean <- out$method_common_mean <- row$estimate
            out$n_common_folds <- row$n_valid


            out$n_pairs <- row$n_patients
            out$common_folds <- row$valid_folds
            out$se_jackknife <- out$ci_lower_95 <- out$ci_upper_95 <- 0
            out$inference_note <- "reference_identity_zero_difference"
        }
        out
    })
    do.call(rbind, result)
}
panel_data <- function(input, spec) {
    df <- input$methods
    metric <- function(readout, name, column = "estimate") {
        selected <- input$points[input$points$readout == readout & input$points$metric == name, ]
        selected[[column]][match(df$method_id, selected$method_id)]
    }
    df$x <- metric("selection", spec$x)
    df$y <- metric(spec$readout, spec$y_metric)
    df$n_valid <- metric(spec$readout, spec$y_metric, "n_valid")
    df$feature_count <- metric("selection", input$cfg$size_metric)
    df$eligible <- spec$frontier_scope == "all" | df$n_valid == 5L
    if (any(!is.finite(c(df$x, df$y, df$feature_count))) || (spec$log_x && any(df$x <= 0)))
        stop("Invalid coordinates")
    labels <- c(PLAIN_GROUP_LASSO = "Plain group LASSO", ADAPTIVE_GROUP_LASSO = "Adaptive group LASSO", LASSO_LOGISTIC = "LASSO",
        LASSOCOX = "Cox LASSO", ELASTIC_NET = "Elastic net", STABILITY_SELECTION = "Stability selection", BORUTA = "Boruta",
        mySHAP = "Direct SHAP", AFS = "AFS")
    replace <- match(df$method_id, names(labels))
    df$label[!is.na(replace)] <- unname(labels[replace[!is.na(replace)]])
    df$partial_cox <- spec$readout == "Cox" & df$n_valid != 5L
    df
}
pareto_membership <- function(input) {
    records <- lapply(names(input$cfg$panels), function(panel) {
        spec <- input$cfg$panels[[panel]]
        df <- panel_data(input, spec)
        primary <- compute_pareto_front(df[df$eligible, ], "x", "y", x_minimize = spec$x_minimize, y_maximize = spec$y_maximize)
        all10 <- compute_pareto_front(df, "x", "y", x_minimize = spec$x_minimize, y_maximize = spec$y_maximize)
        idx <- match(df$method_id, primary$method_id)
        ia <- match(df$method_id, all10$method_id)
        data.frame(panel = panel, scope = spec$frontier_scope, method_id = df$method_id, x_metric = spec$x, y_metric = spec$y_metric,
            x = df$x, y = df$y, third_value = NA_real_, n_valid = df$n_valid, eligible = df$eligible, is_pareto = primary$is_pareto[idx],
            n_dominated = primary$n_dominated[idx], n_dominated_by = primary$n_dominated_by[idx], n_comparators = ifelse(df$eligible,
                nrow(primary) - 1L, NA_integer_), all10_available_folds_is_pareto = all10$is_pareto[ia], all10_available_folds_n_dominated = all10$n_dominated[ia],
            all10_available_folds_n_dominated_by = all10$n_dominated_by[ia])
    })
    do.call(rbind, records)
}
draw_tradeoff_panel <- function(input, key) {
    spec <- input$cfg$panels[[key]]
    df <- panel_data(input, spec)
    front <- compute_pareto_front(df[df$eligible, ], "x", "y", x_minimize = spec$x_minimize, y_maximize = spec$y_maximize)
    front <- front[front$is_pareto, ]
    highlight <- df$method_id == input$cfg$highlight_method
    df$fill <- df$color
    df$alpha <- ifelse(highlight, 1, 0.78)
    df$stroke <- ifelse(highlight, 1.15, 0.45)
    df$edge <- ifelse(highlight, "#252525", df$color)
    xrange <- if (spec$log_x)
        log10(spec$x_limits)
    else spec$x_limits
    yrange <- spec$y_limits
    xp <- function(f) {
        x <- xrange[1] + f * diff(xrange)
        if (spec$log_x)
            10^x
        else x
    }
    yp <- function(f) yrange[1] + f * diff(yrange)
    p <- ggplot2::ggplot(df, ggplot2::aes(x, y))
    if (!is.null(spec$reference_band_delta)) {
        best <- if (spec$y_maximize)
            max(df$y[df$eligible])
        else min(df$y[df$eligible])
        band <- if (spec$y_maximize)
            c(best - spec$reference_band_delta, best)
        else c(best, best + spec$reference_band_delta)
        p <- p + ggplot2::annotate("rect", xmin = spec$x_limits[1], xmax = spec$x_limits[2], ymin = band[1], ymax = band[2],
            fill = "#EFF4F9", alpha = 0.65)
    }
    if (length(spec$vif_ref_lines))
        p <- p + ggplot2::geom_vline(xintercept = spec$vif_ref_lines, colour = "#8C96A0", linetype = "dotted",
            linewidth = 0.3)
    p <- p + ggplot2::geom_path(data = front, ggplot2::aes(linetype = "Pareto frontier"), colour = "#4A5D6E", linewidth = 0.65) +
        ggplot2::geom_point(ggplot2::aes(size = feature_count, fill = fill, colour = edge, alpha = alpha, stroke = stroke),
            shape = 21) + ggplot2::scale_fill_identity() + ggplot2::scale_colour_identity() + ggplot2::scale_alpha_identity() +
        ggplot2::scale_size_area(name = "Mean selected original variables", limits = input$cfg$style$size_limits,
            breaks = input$cfg$style$size_breaks, max_size = input$cfg$style$max_size) + ggplot2::scale_linetype_manual(name = NULL,
        values = c(`Pareto frontier` = "dashed")) + ggplot2::guides(size = ggplot2::guide_legend(override.aes = list(shape = 21,
        fill = "#999999", colour = "#555555", alpha = 1, stroke = 0.45)))
    if (spec$log_x) {
        p <- p + ggplot2::scale_x_log10(breaks = spec$x_breaks)
    }
    else p <- p + ggplot2::scale_x_continuous(breaks = spec$x_breaks, labels = scales::label_number(accuracy = spec$x_accuracy))
    p <- p + ggplot2::scale_y_continuous(breaks = spec$y_breaks, labels = scales::label_number(accuracy = spec$y_accuracy)) +
        ggplot2::coord_cartesian(xlim = spec$x_limits, ylim = spec$y_limits, expand = FALSE) + ggplot2::labs(title = paste0(key,
        " ", spec$title), x = spec$x_label, y = spec$y_label) + ggplot2::theme_classic(base_family = input$cfg$style$font_family,
        base_size = 13.5) + ggplot2::theme(plot.title = ggplot2::element_text(size = 17, face = "bold", margin = ggplot2::margin(b = 9)),
        panel.grid = ggplot2::element_blank(), axis.title = ggplot2::element_text(size = 15), axis.text = ggplot2::element_text(size = 13.5,
            colour = "#252525"), axis.line = ggplot2::element_line(linewidth = 0.4), axis.ticks = ggplot2::element_line(linewidth = 0.4),
        plot.margin = ggplot2::margin(8, 12, 8, 8), legend.title = ggplot2::element_text(size = 13), legend.text = ggplot2::element_text(size = 13))
    label_args <- list(mapping = ggplot2::aes(label = label), family = input$cfg$style$font_family, seed = 42,
        size = 12.5/ggplot2::.pt, box.padding = 0.4, point.padding = 0.4, max.overlaps = Inf, min.segment.length = 0,
        segment.colour = "#8C96A0", segment.size = 0.3, max.iter = 1, max.time = Inf, force = 0, force_pull = 0,
        direction = "y")
    positions <- do.call(rbind, spec$label_positions)[df$method_id, , drop = FALSE]
    if (any(!is.finite(positions)) || any(positions <= 0 | positions >= 1))
        stop("Invalid label position")
    dx <- xrange[1] + positions[, 1] * diff(xrange) - if (spec$log_x)
        log10(df$x)
    else df$x
    dy <- yp(positions[, 2]) - df$y
    automatic <- !highlight & !df$method_id %in% unlist(spec$explicit_connector_methods)
    p <- p + do.call(ggrepel::geom_text_repel, c(list(data = df[automatic, ], nudge_x = dx[automatic], nudge_y = dy[automatic]),
        label_args))
    lasso <- df[df$method_id %in% unlist(spec$explicit_connector_methods), , drop = FALSE]
    if (nrow(lasso)) {
        position <- do.call(rbind, spec$label_positions)[lasso$method_id, , drop = FALSE]
        lasso$label_x <- xp(position[, 1])
        lasso$label_y <- yp(position[, 2])
        lasso$line_end_y <- lasso$label_y + sign(lasso$y - lasso$label_y) * diff(yrange) * 0.04
        p <- p + ggplot2::geom_segment(data = lasso, ggplot2::aes(x = x, y = y, xend = label_x, yend = line_end_y),
            inherit.aes = FALSE, colour = "#8C96A0", linewidth = 0.3) + ggplot2::geom_text(data = lasso, ggplot2::aes(x = label_x,
            y = label_y, label = label), inherit.aes = FALSE, family = input$cfg$style$font_family, size = 12.5/ggplot2::.pt)
    }
    label_args$size <- 13.5/ggplot2::.pt
    p <- p + do.call(ggrepel::geom_label_repel, c(list(data = df[highlight, ], fontface = "bold", fill = "#F2F9F3",
        colour = "#165E22", label.size = 0.25, label.padding = grid::unit(0.1, "lines"), nudge_x = dx[highlight],
        nudge_y = dy[highlight]), label_args))
    arrow <- spec$preferred_arrow
    p <- p + ggplot2::annotate("segment", x = xp(arrow$start_x), xend = xp(arrow$start_x + if (spec$x_minimize)
        -0.09
    else 0.09), y = yp(arrow$start_y), yend = yp(arrow$start_y + if (spec$y_maximize)
        0.11
    else -0.11), arrow = grid::arrow(length = grid::unit(0.11, "inches")), colour = "#52616B", linewidth = 0.45) +
        ggplot2::annotate("text", x = xp(arrow$text_x), y = yp(arrow$text_y), label = "Preferred", family = input$cfg$style$font_family,
            size = 11.5/ggplot2::.pt)
    p
}
tradeoff_legend <- function(input, membership, summary) c("Four independent two-dimensional Pareto fronts: variable count/AUROC, correlation/Brier, VIF/IBS, ASM/MCC.",
    "Panel c primary front includes only methods with five valid Cox folds; all-ten-method available-fold membership is also saved.",
    "Prediction inference uses fixed-model paired patient jackknife; selection quality/stability intervals remain descriptive.")
run_tradeoff <- function(input_dir = "results/nhanes/figures", output_dir = "results/nhanes/pareto", check_only = FALSE) {
    input <- load_tradeoff(input_dir, output_dir)
    summary <- tradeoff_summary(input)
    membership <- pareto_membership(input)
    if (check_only) {


        message("Pareto inputs checked: ", nrow(input$methods), " methods, ", nrow(summary), " summary rows")
        return(invisible(input))
    }
    if (dir.exists(input$output_dir) && length(list.files(input$output_dir, all.files = TRUE, no.. = TRUE)))
        stop("Choose an unused Pareto output directory")
    dir.create(input$output_dir, recursive = TRUE, showWarnings = FALSE)
    out <- function(name) file.path(input$output_dir, name)
    pdf <- out("tradeoff_othercompare.pdf")
    plots <- lapply(names(input$cfg$panels), function(key) draw_tradeoff_panel(input, key))
    combined <- patchwork::wrap_plots(plots, ncol = 2, guides = "collect") & ggplot2::theme(legend.position = "bottom",
        legend.box = "horizontal")
    grDevices::cairo_pdf(pdf, width = input$cfg$style$width_in, height = input$cfg$style$height_in, family = input$cfg$style$font_family,
        bg = "white", onefile = TRUE)
    tryCatch(print(combined), finally = grDevices::dev.off())
    invisible(suppressWarnings(pdftools::pdf_convert(pdf, format = "png", dpi = input$cfg$style$dpi, filenames = out("tradeoff_othercompare.png"),
        verbose = FALSE)))
    write.csv(summary, out("tradeoff_summary.csv"), row.names = FALSE, na = "NA", fileEncoding = "UTF-8")
    write.csv(membership, out("pareto_membership.csv"), row.names = FALSE, na = "NA", fileEncoding = "UTF-8")
    writeLines(tradeoff_legend(input, membership, summary), out("figure_legend.md"), useBytes = TRUE)
    invisible(input)
}
if (sys.nframe() == 0L) {
    args <- commandArgs(trailingOnly = TRUE)
    if ("--help" %in% args) {

        cat("Usage: Rscript code/nhanes/pareto_frontier.R [--config FILE] [--input-dir DIR] [--output-dir DIR] [--check-only]\n")
        quit(save = "no", status = 0)
    }
    value <- function(key, default) {
        i <- match(key, args)
        if (is.na(i))
            default

        else {
            if (i == length(args) || startsWith(args[i + 1L], "--")) stop(key, " requires a value")
            args[i + 1L]
        }
    }

    config <- load_analysis_config(value("--config", "configs/nhanes.yml"), "output_dir")
    run_tradeoff(value("--input-dir", file.path(config$output_dir, "figures")), value("--output-dir", file.path(config$output_dir, "pareto")),
        "--check-only" %in% args)
}
