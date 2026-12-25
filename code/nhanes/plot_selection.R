









source("code/nhanes/analysis_config.R")

fp_read <- function(path) {
    if (!file.exists(path))
        stop("Missing input: ", path)
    read.csv(path, check.names = FALSE, stringsAsFactors = FALSE, fileEncoding = "UTF-8-BOM")
}
fp_fold_jackknife_interval <- function(values, metric) {
    if (metric %in% c("JI", "ASM")) {
        if (length(values) != 10L || any(!is.finite(values)))
            stop("Stability requires ten finite fold pairs ordered as combn(1:5, 2)")
        pairs <- utils::combn(1:5, 2)
        deletes <- vapply(1:5, function(f) mean(values[colSums(pairs == f) == 0L]), numeric(1))
        estimate <- mean(values)
        k <- 5L
    }
    else {
        if (!metric %in% c("SHAP", "COR", "VIF", "FEATURE_COUNT", "ORIGINAL_FEATURE_COUNT"))
            stop("Unknown delete-one-fold metric: ", metric)
        finite <- values[is.finite(values)]
        k <- length(finite)
        if (k < 2L)
            return(data.frame(y = if (k) finite[1L] else NA_real_, ymin = NA_real_, ymax = NA_real_))
        estimate <- mean(finite)
        deletes <- vapply(seq_len(k), function(j) mean(finite[-j]), numeric(1))
    }
    se <- sqrt((k - 1)/k * sum((deletes - mean(deletes))^2))
    margin <- stats::qt(0.975, k - 1L) * se
    data.frame(y = estimate, ymin = estimate - margin, ymax = estimate + margin)
}
fp_prepare <- function(cfg, root) {
    methods <- unlist(cfg$methods$order, use.names = FALSE)

    folder <- cfg$data$result_dir
    year <- cfg$data$year
    files <- character()
    data <- list()
    vectors <- list()
    coverage <- list()
    problems <- character()


    load_csv <- function(name, directory = folder) {
        path <- file.path(directory, name)
        files <<- unique(c(files, path))
        fp_read(path)
    }
    add <- function(method, readout, metric, estimate, lower, upper, values = NULL, source, interval) {
        key <- paste(method, readout, metric, sep = "|")
        if (!is.null(data[[key]]))
            stop("Duplicate plot record: ", key)
        ok <- all(is.finite(c(estimate, lower, upper)))
        if (ok && (lower > upper || estimate < lower || estimate > upper))
            stop("Invalid interval order: ", key)
        data[[key]] <<- data.frame(method_id = method, readout = readout, metric = metric, estimate = estimate,
            lower = lower, upper = upper, n_valid = if (is.null(values))
                NA_integer_
            else sum(is.finite(values)), status = if (ok)
                "ok"
            else if (is.finite(estimate))
                "interval_unavailable"

            else "not_estimable", source_file = source, interval_source = interval,
            n_patients = NA_integer_, valid_folds = NA_character_)
        if (!is.null(values))
            vectors[[key]] <<- as.numeric(values)
    }
    prediction_comparisons <- NULL
    n_patients <- n_events <- NULL
    {














        intervals <- load_csv("prediction_intervals.csv")
        keys <- paste(intervals$method_id, intervals$readout, intervals$metric, sep = "|")
        n_patients <- unique(intervals$n_patients)
        if (anyDuplicated(keys) || length(n_patients) != 1L || !is.finite(n_patients) || n_patients < 2L)
            stop("Invalid patient interval keys or sample count")
        prediction_comparisons <- load_csv("prediction_comparisons.csv")
        if (!"n_pairs" %in% names(prediction_comparisons) || anyNA(prediction_comparisons$n_pairs) || any(prediction_comparisons$n_pairs !=
            n_patients))
            stop("Paired comparison participant counts differ")








        binary <- data.frame(`Feature Set` = methods, check.names = FALSE)
        for (survival in c(FALSE, TRUE)) {
            table <- load_csv(if (survival)
                "survival_folds.csv"

            else "classification_folds.csv", cfg$data$evaluation_dir)
            bases <- if (survival)
                "Cox"
            else unlist(cfg$prediction$readouts)
            metrics <- if (survival)
                unlist(cfg$panels$survival)
            else unlist(cfg$panels$classification)
            mapping <- c(AUC = "auc", BRIER = "brier", MCC = "mcc", F1 = "f1", ACC = "acc", CINDEX = "cindex",
                AUC_5YR = "auc_5yr", IPCWBRIER = "ipcwbrier")
            for (method in methods) for (base in bases) for (metric in metrics) {
                d <- table[table$method == method, , drop = FALSE]
                if (!survival)
                  d <- d[d[["base model"]] == base, , drop = FALSE]
                if (!identical(sort(as.integer(d$fold)), 1:5))
                  stop("Fold records are missing or duplicated")
                v <- d[[paste0("test_", mapping[[metric]])]]
                finite <- v[is.finite(v)]

                  b <- intervals[intervals$method_id == method & intervals$readout == base & intervals$metric ==
                    metric, , drop = FALSE]
                  expected <- if (length(finite))
                    mean(finite)
                  else NA_real_
                  if (nrow(b) != 1L || b$n_valid_folds != length(finite) || !identical(as.integer(jsonlite::fromJSON(b$valid_folds)),
                    as.integer(d$fold[is.finite(v)])) || !isTRUE(all.equal(b$estimate, expected, tolerance = 1e-10,
                    check.attributes = FALSE)))
                    stop("Patient intervals are missing or inconsistent with fold means or valid folds: ", method, "/", base, "/", metric)






                  add(method, base, metric, b$estimate, b$lower, b$upper, v, "frozen_holdout_predictions", "patient_jackknife")









                key <- paste(method, base, metric, sep = "|")
                data[[key]]$n_patients <- b$n_patients
                data[[key]]$valid_folds <- b$valid_folds
            }
        }
    }
    quality <- list()
    for (pair in list(c("SHAP", "shap_impor_df.csv"), c("COR", "cor_mean_df.csv"), c("VIF", "vif_mean_df.csv"))) {
        if (pair[1] %in% unlist(cfg$panels$quality)) {
            table <- load_csv(pair[2])
            ids <- names(table)
            if (anyDuplicated(ids))
                stop("Duplicate method in quality table: ", pair[2])
            for (method in intersect(methods, ids)) quality[[paste(method, pair[1], sep = "|")]] <- as.numeric(table[[which(ids ==
                method)]])
        }
    }
    for (method in methods) {
        if (length(cfg$panels$selection)) {


            feature_file <- file.path(cfg$data$selection_dir, "fea_num", paste0(method, "_features_", year, "_years.csv"))
            stability_file <- file.path(cfg$data$selection_dir, "stability_indice", paste0(method, "_indices.xlsx"))
            if (any(c("FEATURE_COUNT", "ORIGINAL_FEATURE_COUNT") %in% unlist(cfg$panels$selection))) {
                files <- c(files, feature_file)
                if (!file.exists(feature_file))
                  problems <- c(problems, paste("Missing selection file", method))
                else {
                  table <- fp_read(feature_file)
                  if (!identical(names(table), paste0("Fold_", 1:5)) && !identical(names(table), paste0("Fold",
                    1:5)))
                    stop("Invalid five-fold selection columns: ", method)
                  quality[[paste(method, "FEATURE_COUNT", sep = "|")]] <- vapply(table, function(x) sum(!is.na(x) &
                    nzchar(trimws(as.character(x)))), numeric(1))
                  if ("ORIGINAL_FEATURE_COUNT" %in% unlist(cfg$panels$selection)) {
                    counts <- load_csv("selection_counts.csv")
                    counts <- counts[counts$method == method, ]
                    counts <- counts[order(counts$fold), ]
                    if (nrow(counts) != 5L || !identical(as.integer(counts$fold), 1:5) || any(counts$encoded_column_count !=
                      quality[[paste(method, "FEATURE_COUNT", sep = "|")]]))
                      stop("Original variable counts or encoded-column sources do not align")
                    quality[[paste(method, "ORIGINAL_FEATURE_COUNT", sep = "|")]] <- counts$original_variable_count
                  }
                }
            }
            if (any(c("JI", "ASM") %in% unlist(cfg$panels$selection))) {
                files <- c(files, stability_file)
                if (!file.exists(stability_file))
                  problems <- c(problems, paste("Missing stability file", method))
                else {
                  table <- as.data.frame(readxl::read_xlsx(stability_file))
                  for (m in intersect(c("JI", "ASM"), unlist(cfg$panels$selection))) {
                    col <- if (m == "JI")
                      "JS Index"
                    else "ASM Index"
                    if (!col %in% names(table))
                      stop("Missing stability column: ", method, ":", col)
                    quality[[paste(method, m, sep = "|")]] <- as.numeric(table[[col]])
                  }
                }
            }
        }
    }
    for (key in names(quality)) {
        parts <- strsplit(key, "|", fixed = TRUE)[[1]]
        v <- quality[[key]]
        finite <- v[is.finite(v)]
        fold_interval <- identical(cfg$statistics$quality_interval, "delete_one_fold_jackknife_t")
        bounds <- if (fold_interval)
            fp_fold_jackknife_interval(v, parts[2])
        else if (length(finite) > 1)
            ggplot2::mean_cl_normal(finite)
        else data.frame(y = if (length(finite))
            finite
        else NA_real_, ymin = NA_real_, ymax = NA_real_)
        if (parts[2] == "VIF") {
            if (length(v) != 5L)
                stop("VIF inputs must contain five folds")
        }
        add(parts[1], "selection", parts[2], bounds$y, bounds$ymin, bounds$ymax, v, "quality_or_fold_summary",
            if (fold_interval)
                "delete_one_fold_jackknife_t"
            else if (parts[2] == "VIF")
                "mean_t_sem_raw_vif"
            else "legacy_mean_cl_normal")
    }
    expected <- rbind(expand.grid(method_id = methods, readout = unlist(cfg$prediction$readouts), metric = unlist(cfg$panels$classification),
        stringsAsFactors = FALSE), expand.grid(method_id = methods, readout = "Cox", metric = unlist(cfg$panels$survival),
        stringsAsFactors = FALSE), expand.grid(method_id = methods, readout = "selection", metric = c(unlist(cfg$panels$quality),
        unlist(cfg$panels$selection)), stringsAsFactors = FALSE))
    for (i in seq_len(nrow(expected))) {
        key <- paste(expected$method_id[i], expected$readout[i], expected$metric[i], sep = "|")
        present <- !is.null(data[[key]])
        has_vector <- !is.null(vectors[[key]])
        coverage[[i]] <- cbind(expected[i, ], present = present, comparison_vector_present = has_vector)
        if (!present)
            problems <- c(problems, paste("Missing method/readout/metric", key))
        if (cfg$statistics$show_significance && present && !has_vector)
            problems <- c(problems, paste("Missing test vector", key))
    }
    if (length(problems))
        stop(paste(unique(problems), collapse = "\n"))
    for (key in names(data)) {
        v <- vectors[[key]]
        data[[key]]$fold_values <- if (is.null(v))
            ""
        else paste(ifelse(is.finite(v), format(v, digits = 17, trim = TRUE), "NA"), collapse = ";")
        data[[key]]$n_rank_deficient <- NA_integer_
    }
    status_path <- file.path(folder, "feature_selection_method_compare_status.csv")
    if (file.exists(status_path)) {
        states <- fp_read(status_path)
        files <- unique(c(files, status_path))
        for (key in names(data)) if (data[[key]]$metric == "VIF") {
            st <- states[states$method == data[[key]]$method_id, , drop = FALSE]
            if (nrow(st) != 5L || anyDuplicated(st$fold))
                stop("VIF status table does not contain all five folds: ", data[[key]]$method_id)
            data[[key]]$n_rank_deficient <- sum(grepl("rank_deficient", st$reason, fixed = TRUE))
        }
    }
    plots <- do.call(rbind, data)
    available <- unique(binary[["Feature Set"]])
    list(data = plots, vectors = vectors, coverage = do.call(rbind, coverage), files = unique(files), excluded = setdiff(available,
        methods), prediction_comparisons = prediction_comparisons, n_patients = n_patients, n_events = n_events)
}
fp_views <- function(cfg) {
    if (!setequal(names(cfg$views), c("othercompare", "selfcompare")))
        stop("Views must be othercompare and selfcompare")
    mapping <- unlist(cfg$grasp_labels$values)
    if (!identical(cfg$grasp_labels$symbol, "τ") || !length(mapping) || anyDuplicated(names(mapping)) || anyDuplicated(mapping) ||
        !is.numeric(mapping) || any(!is.finite(mapping) | mapping <= 0))
        stop("Invalid tau mapping")
    views <- list()
    for (name in names(cfg$views)) {
        v <- cfg$views[[name]]
        if (!is.logical(v$enabled) || length(v$enabled) != 1L || is.na(v$enabled))
            stop("Invalid view switch: ", name)
        if (name == "othercompare") {
            if (length(v$grasp_method) != 1L || !v$grasp_method %in% names(mapping))
                stop("GRASP parameter mapping is missing from the comparator view")
            others <- unlist(v$comparator_methods, use.names = FALSE)
            if (!length(others) || any(grepl("^GRASP", others)))
                stop("The non-GRASP comparator list must exclude GRASP settings")
            methods <- c(v$grasp_method, others)
            reference <- v$grasp_method
        }
        else {
            methods <- unlist(v$methods, use.names = FALSE)
            reference <- v$reference
        }
        if (!length(methods) || anyDuplicated(methods) || any(!methods %in% unlist(cfg$methods$order)) || length(reference) !=
            1L || !reference %in% methods)
            stop("Invalid view methods or reference: ", name)
        if (any(grepl("^GRASP", methods) & !methods %in% names(mapping)))
            stop("Missing GRASP tau mapping: ", name)
        if (isTRUE(v$enabled)) {
            view <- cfg
            view$methods$order <- methods
            view$methods$reference <- reference
            view$view <- name
            if (!is.null(v$colors))
                view$methods$colors <- utils::modifyList(view$methods$colors, v$colors)


            view$methods$labels <- utils::modifyList(view$methods$labels, cfg$publication_style$labels)
            for (m in intersect(methods, names(mapping))) view$methods$labels[[m]] <- if (name == "othercompare")
                "GRASP"
            else paste0("GRASP (τ = ", mapping[[m]], ")")
            views[[name]] <- view
        }
    }
    if (!length(views) || !setequal(unique(unlist(lapply(views, function(v) v$methods$order))), unlist(cfg$methods$order)))
        stop("Enabled-view method union does not match the input method list")
    views
}
fp_font_check <- function(family) {
    if (!requireNamespace("systemfonts", quietly = TRUE))
        stop("Missing R dependency: systemfonts")
    fonts <- systemfonts::system_fonts()
    if (!any(tolower(fonts$family) == tolower(family)))
        stop("Font is unavailable: ", family)
    invisible(TRUE)
}
fp_display_bounds <- function(data, limits, log_axis = FALSE) {
    d <- data
    if (length(limits) != 2L || any(!is.finite(limits)) || diff(limits) <= 0 || any(is.infinite(d$estimate)) ||
        (log_axis && (limits[1] <= 0 || any(is.finite(d$estimate) & d$estimate <= 0))))
        stop("Invalid publication display limits or log-scale means")
    finite <- is.finite(d$estimate)
    ci <- is.finite(d$lower) & is.finite(d$upper)
    d$bar_end <- ifelse(finite, pmin(pmax(d$estimate, limits[1]), limits[2]), NA_real_)
    d$ci_visible <- ci & d$upper >= limits[1] & d$lower <= limits[2]
    d$ci_lower <- ifelse(d$ci_visible, pmax(d$lower, limits[1]), NA_real_)
    d$ci_upper <- ifelse(d$ci_visible, pmin(d$upper, limits[2]), NA_real_)
    d$left_arrow <- (finite & d$estimate < limits[1]) | (ci & (d$lower < limits[1] | d$upper < limits[1]))
    d$right_arrow <- (finite & d$estimate > limits[2]) | (ci & (d$lower > limits[2] | d$upper > limits[2]))
    d$mean_outside <- finite & (d$estimate < limits[1] | d$estimate > limits[2])
    d
}
fp_publication_panel <- function(data, comparisons, cfg, metric, readout) {
    methods <- unlist(cfg$methods$order)
    d <- data[data$metric == metric & data$readout == readout, , drop = FALSE]
    d <- d[match(methods, d$method_id), , drop = FALSE]
    limits <- unlist(cfg$metrics[[metric]]$limits)
    log_axis <- metric == "VIF"
    d <- fp_display_bounds(d, limits, log_axis)
    d$position <- rev(seq_along(methods))
    labels <- unname(unlist(cfg$methods$labels)[methods])
    d$star <- ""
    comp <- comparisons[comparisons$metric == metric & comparisons$readout == readout, , drop = FALSE]
    for (j in seq_along(cfg$statistics$significance_levels)) {
        hits <- comp$method_id[is.finite(comp$p_adj) & comp$p_adj < cfg$statistics$significance_levels[[j]]]
        d$star[d$method_id %in% hits] <- cfg$statistics$significance_labels[[j]]
    }
    d$note <- ifelse(d$status == "not_estimable", "NA", "")
    d$mean_text <- ifelse(d$mean_outside, if (metric == "VIF")
        sprintf("%.0f", d$estimate)
    else sprintf("%.2f", d$estimate), "")
    d$note[d$mean_outside] <- d$mean_text[d$mean_outside]
    space <- if (log_axis)
        log10(limits)
    else limits
    at <- function(f) {
        v <- space[1] + diff(space) * f
        if (log_axis)
            10^v
        else v
    }
    d$note_x <- at(ifelse(d$note %in% c("NA", "CI NA") & d$star == "", 1.2, 1.36))
    font <- cfg$style$font_family
    size <- cfg$style$font_size
    p <- ggplot2::ggplot(d, ggplot2::aes(y = position)) + ggplot2::geom_rect(ggplot2::aes(xmin = limits[1], xmax = bar_end,
        ymin = position - 0.34, ymax = position + 0.34, fill = method_id), colour = "black", linewidth = 0.3, na.rm = TRUE) +
        ggplot2::geom_segment(data = d[d$ci_visible, , drop = FALSE], ggplot2::aes(x = ci_lower, xend = ci_upper,
            yend = position), linewidth = 0.4) + ggplot2::geom_segment(data = d[d$ci_visible & is.finite(d$lower) &
        d$lower >= limits[1] & d$lower <= limits[2], , drop = FALSE], ggplot2::aes(x = lower, xend = lower, y = position -
        0.13, yend = position + 0.13), linewidth = 0.4) + ggplot2::geom_segment(data = d[d$ci_visible & is.finite(d$upper) &
        d$upper >= limits[1] & d$upper <= limits[2], , drop = FALSE], ggplot2::aes(x = upper, xend = upper, y = position -
        0.13, yend = position + 0.13), linewidth = 0.4) + ggplot2::geom_segment(data = d[d$left_arrow, , drop = FALSE],
        ggplot2::aes(x = at(0.07), xend = limits[1], yend = position), linewidth = 0.45, arrow = grid::arrow(length = grid::unit(1.4,
            "mm"), type = "closed")) + ggplot2::geom_segment(data = d[d$right_arrow, , drop = FALSE], ggplot2::aes(x = at(0.93),
        xend = limits[2], yend = position), linewidth = 0.45, arrow = grid::arrow(length = grid::unit(1.4, "mm"),
        type = "closed")) + ggplot2::geom_segment(data = d[is.finite(d$estimate) & d$estimate == limits[1], , drop = FALSE],
        ggplot2::aes(x = limits[1], xend = limits[1], y = position - 0.13, yend = position + 0.13), linewidth = 0.45) +
        ggplot2::geom_text(ggplot2::aes(x = at(1.04), label = star), hjust = 0, family = font, size = size/ggplot2::.pt) +
        ggplot2::geom_text(ggplot2::aes(x = note_x, label = note), hjust = 0, family = font, size = size/ggplot2::.pt) +
        ggplot2::scale_fill_manual(values = unlist(cfg$methods$colors)[methods], drop = FALSE) + ggplot2::scale_y_continuous(breaks = d$position,
        labels = labels, expand = ggplot2::expansion(add = 0.55)) + ggplot2::labs(x = if (log_axis)
        "VIF (log10 scale)"
    else NULL, y = NULL, title = cfg$metrics[[metric]]$title) + ggplot2::coord_cartesian(xlim = limits, expand = FALSE,
        clip = "off") + ggplot2::theme_classic(base_family = font, base_size = size) + ggplot2::theme(legend.position = "none",
        axis.text = ggplot2::element_text(size = size, colour = "black"), axis.title = ggplot2::element_text(size = size),
        plot.title = ggplot2::element_text(size = size, lineheight = 0.95), plot.title.position = "panel", plot.margin = ggplot2::margin(4,
            49, 4, 4), axis.ticks.y = ggplot2::element_blank())
    breaks <- unlist(cfg$metrics[[metric]]$breaks)
    labels_x <- unlist(cfg$metrics[[metric]]$tick_labels)
    if (log_axis)
        p <- p + ggplot2::scale_x_log10(breaks = breaks, labels = labels_x, expand = ggplot2::expansion(mult = 0))
    else p <- p + ggplot2::scale_x_continuous(breaks = breaks, labels = labels_x, expand = ggplot2::expansion(mult = 0))
    if (!isTRUE(cfg$show_method_labels))
        p <- p + ggplot2::theme(axis.text.y = ggplot2::element_blank())
    attr(p, "publication_display") <- d
    p
}

fp_export <- function(plot, output, name, width, height, cfg) {
    temporary <- !"pdf" %in% unlist(cfg$export$formats)
    vector <- if (temporary)
        tempfile(".feature_plot_", tmpdir = output, fileext = ".pdf")
    else file.path(output, paste0(name, ".pdf"))
    if (temporary)
        on.exit(unlink(vector), add = TRUE)
    ggplot2::ggsave(vector, plot, width = width, height = height, units = "in", device = grDevices::cairo_pdf,
        limitsize = FALSE, bg = "white")









    if ("png" %in% unlist(cfg$export$formats))
        suppressWarnings(pdftools::pdf_convert(vector, format = "png", dpi = cfg$export$dpi,
            filenames = file.path(output, paste0(name, ".png")), verbose = FALSE))
    invisible(NULL)
}







fp_validate <- function(cfg) {
  methods <- unlist(cfg$methods$order)


  if(!length(methods) || anyDuplicated(methods) || !cfg$methods$reference %in% methods)
    stop("The comparison requires distinct methods and a configured reference")
  if(!identical(unlist(cfg$prediction$readouts),"LogisticRegression") ||
     cfg$data$prediction_source!="five_fold_holdout" || cfg$statistics$prediction_interval!="patient_jackknife" ||
     cfg$statistics$quality_interval!="delete_one_fold_jackknife_t" || cfg$statistics$quality_test!="none" ||
     cfg$statistics$p_adjust!="BH") stop("Unsupported statistical comparison protocol")
  for(key in c("labels","colors")) if(!all(methods %in% names(cfg$methods[[key]]))) stop("Missing method ",key)
  if(any(!grepl("^#[0-9A-Fa-f]{6}$",unlist(cfg$methods$colors)))) stop("Invalid method colors")
  fp_views(cfg)
  invisible(TRUE)
}

fp_comparisons <- function(prepared,cfg) {
  methods <- unlist(cfg$methods$order)
  reference <- cfg$methods$reference
  panels <- unique(prepared$data[c("readout","metric")])
  result <- list()
  for(i in seq_len(nrow(panels))) {
    readout <- panels$readout[i]
    metric <- panels$metric[i]
    current <- lapply(setdiff(methods,reference),function(method) {
      if(readout=="selection") return(data.frame(reference=reference,method_id=method,readout=readout,metric=metric,
        n_pairs=NA_integer_,p_value=NA_real_,p_adj=NA_real_,status="not_tested",reason="descriptive_only_overlapping_folds",test="none"))
      d <- prepared$prediction_comparisons
      d <- d[d$reference==reference & d$method_id==method & d$readout==readout & d$metric==metric,,drop=FALSE]
      if(nrow(d)!=1L) stop("Missing or duplicated paired patient comparison")
      d$p_adj <- NA_real_
      d$test <- "paired_patient_jackknife"
      d
    })
    table <- do.call(rbind,current)
    if(readout!="selection") table$p_adj <- p.adjust(table$p_value,method="BH",n=length(methods)-1L)
    result[[length(result)+1L]] <- table
  }
  columns <- unique(unlist(lapply(result,names)))
  result <- lapply(result,function(d) {
    for(name in setdiff(columns,names(d))) d[[name]] <- NA
    d[columns]
  })
  do.call(rbind,result)
}

main <- function(args=commandArgs(trailingOnly=TRUE)) {
  if("--help" %in% args) {
    cat("Usage: Rscript code/nhanes/plot_selection.R [--config FILE] [--check-only]\n")
    return(invisible(NULL))
  }
  index <- match("--config",args)
  if (!is.na(index) && (index == length(args) || startsWith(args[index + 1L], "--"))) stop("--config requires a file")
  cfg <- yaml::read_yaml(if(!is.na(index)) args[index+1L] else "configs/feature_plots.yml")
  analysis <- load_analysis_config(cfg$analysis_config, "output_dir")
  cfg$methods$order <- analysis$methods
  cfg$methods$reference <- analysis$reference
  cfg$views$othercompare$grasp_method <- analysis$reference
  cfg$views$selfcompare$reference <- analysis$reference
  cfg$data$result_dir <- file.path(analysis$output_dir, "comparison")
  cfg$data$evaluation_dir <- file.path(analysis$output_dir, "evaluation")
  cfg$data$selection_dir <- analysis$output_dir
  cfg$data$output_root <- file.path(analysis$output_dir, "figures")
  root <- getwd()
  fp_validate(cfg)
  fp_font_check(cfg$style$font_family)
  frozen <- fp_prepare(cfg,root)
  views <- fp_views(cfg)
  if("--check-only" %in% args) {
    cat("Plot inputs checked:",length(cfg$methods$order),"methods,",nrow(frozen$data),"metric rows\n")
    return(invisible(frozen))
  }

  stage <- cfg$data$output_root
  if(dir.exists(stage) && length(list.files(stage,all.files=FALSE))) stop("Choose an unused figure output directory")
  dir.create(stage,recursive=TRUE,showWarnings=FALSE)
  measurement <- tempfile(fileext=".pdf")
  grDevices::cairo_pdf(measurement,family=cfg$style$font_family)
  on.exit({grDevices::dev.off();unlink(measurement)},add=TRUE)




  groups <- list(classification_LogisticRegression = list(readout = "LogisticRegression", metrics = unlist(cfg$panels$classification)),
                 feature_quality = list(readout = "selection", metrics = unlist(cfg$panels$quality)),
                 selection_stability = list(readout = "selection", metrics = unlist(cfg$panels$selection)),
                 survival_Cox = list(readout = "Cox", metrics = unlist(cfg$panels$survival)))
  resolved <- comparisons <- displays <- list()
  for (name in names(views)) {
    view <- views[[name]]
    methods <- unlist(view$methods$order)


    comparison <- fp_comparisons(frozen, view)



    comparison$view <- name
    comparison$adjustment_n <- length(methods) - 1L
    comparison$comparison_methods <- paste(setdiff(methods, view$methods$reference), collapse = ";")
    comparisons[[name]] <- comparison
    tau <- unlist(cfg$grasp_labels$values)[methods]







    resolved[[name]] <- data.frame(view = name, method_id = methods, tau = unname(tau),
        label = unname(unlist(view$methods$labels)[methods]), order = seq_along(methods),
        color = unname(unlist(view$methods$colors)[methods]), reference = view$methods$reference)
    for (group in names(groups)) {



      g <- groups[[group]]
      panel_cfg <- view
      panel_cfg$metrics <- utils::modifyList(view$metrics, cfg$publication_style$metrics)
      panel_cfg$style <- utils::modifyList(view$style, cfg$publication_style$style)
      plots <- lapply(seq_along(g$metrics), function(i) {
        panel_cfg$show_method_labels <- i == 1L
        fp_publication_panel(frozen$data, comparison, panel_cfg, g$metrics[i], g$readout)
      })
      for (p in plots) {
        display <- attr(p, "publication_display")
        display$view <- name
        displays[[length(displays) + 1L]] <- display
      }
      grobs <- lapply(plots, ggplot2::ggplotGrob)
      column <- grobs[[1]]$layout$l[grobs[[1]]$layout$name == "axis-l"]
      grobs[[1]]$widths[column] <- grid::unit(126, "pt")
      plot <- Reduce(function(a, b) cbind(a, b, size = "max"), grobs)
      width <- cfg$publication_style$width_pt / 72
      height <- if (group == "feature_quality") cfg$publication_style$quality_height_pt[[name]] / 72
                else cfg$publication_style$row_height_pt[[name]] / 72
      file <- paste0(group, "_", name)
      fp_export(plot, stage, file, width, height, panel_cfg)
      cat("Saved: ", file, "\n", sep = "")
    }

  }

  write.csv(frozen$data,file.path(stage,"plot_data.csv"),row.names=FALSE,na="")
  write.csv(do.call(rbind,resolved),file.path(stage,"resolved_methods.csv"),row.names=FALSE,na="")
  write.csv(do.call(rbind,comparisons),file.path(stage,"comparisons.csv"),row.names=FALSE,na="")
  if(length(displays)) write.csv(do.call(rbind,displays),file.path(stage,"publication_display.csv"),row.names=FALSE,na="")
}
if(sys.nframe()==0L) main()
