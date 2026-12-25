
analysis_path <- function(value, key) {
    if (is.null(value) || length(value) != 1L || !nzchar(trimws(value))) stop("Set a nonempty path for ", key)
    absolute <- grepl("^(/|[A-Za-z]:[/\\\\]|\\\\\\\\)", value)
    normalizePath(if (absolute) value else file.path(getwd(), value), winslash = "/", mustWork = FALSE)
}
load_analysis_config <- function(path = "configs/nhanes.yml", required = character()) {
    config <- yaml::read_yaml(path)
    methods <- unlist(config$methods)
    if (!length(methods) || anyDuplicated(methods) || !config$reference %in% methods) stop("Invalid methods or reference")
    for (key in c("data_dir", "output_dir", "dictionary", "shap_file")) {
        value <- config[[key]]
        config[[key]] <- if (is.null(value) || !nzchar(value)) NULL else analysis_path(value, key)
        if (key %in% required && is.null(config[[key]])) stop("Set a nonempty path for ", key)
    }
    if (!is.null(config$data_dir) && !is.null(config$output_dir)) {
        input <- config$data_dir
        output <- config$output_dir
        if (input == output || startsWith(input, paste0(output, "/")) || startsWith(output, paste0(input, "/")))
            stop("Keep input data and analysis outputs in separate directories")
    }
    config
}
