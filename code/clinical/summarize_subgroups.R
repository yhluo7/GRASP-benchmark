

if ("--help" %in% commandArgs(trailingOnly = TRUE)) {
    cat("Usage: Rscript code/clinical/summarize_subgroups.R [--config FILE] [--check-only]\n")
    quit(save = "no", status = 0)
}
clinical_step <- "summarize_subgroups"
source("code/clinical/clinical_config.R")
definitions <- list(NHANES = c(Age = "age_group", Gender = "Gender", Race = "ethnicity", Smoking = "smoking_ever"),
    UKB = c(Age = "age_group", Gender = "Gender", Race = "p21000_i0", Smoking = "p20116_i0"))
rows <- list()
for (cohort in names(definitions)) {
    folder <- clinical_path(if (cohort == "NHANES")

        "nhanes_output"
    else "ukb_output")
    for (group in names(definitions[[cohort]])) {
        for (level in 0:1) {
            path <- file.path(folder, paste0(cohort, "_analysis_results_subgroup_", definitions[[cohort]][[group]],
                "_", level, ".csv"))
            data <- read.csv(path, check.names = FALSE)
            selected <- data[data$Model == "CMNU-Con", , drop = FALSE]


            rows[[length(rows) + 1L]] <- cbind(data.frame(cohort = cohort, subgroup = group, level = level), selected[c("Model",
                "AUC", "A_Lower", "A_Upper", "CPE", "CPE_Lower", "CPE_Upper")])
        }
    }
}
result <- do.call(rbind, rows)


folder <- clinical_output("subgroup_output")
output_file <- file.path(folder, "CMNU_Con_subgroup_summary.csv")
if (file.exists(output_file)) stop("Subgroup summary already exists: ", output_file)
write.csv(result, output_file, row.names = FALSE)
