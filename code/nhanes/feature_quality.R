
args <- commandArgs(trailingOnly=TRUE)
if ("--help" %in% args) {

  cat("Usage: Rscript code/nhanes/feature_quality.R [--config FILE] [--check-only]\n")
  quit(save="no",status=0)
}
index <- match("--config",args)

if (!is.na(index) && (index == length(args) || startsWith(args[index + 1L], "--"))) stop("--config requires a file")
source("code/nhanes/analysis_config.R")
config <- load_analysis_config(if(!is.na(index)) args[index+1L] else "configs/nhanes.yml", c("data_dir", "output_dir", "shap_file"))

feature_vif <- function(values) {
  values <- as.matrix(values)
  reason <- ""
  value <- NA_real_
  if(!ncol(values)) reason <- "empty_selection"
  else if(!is.numeric(values) || any(!is.finite(values))) reason <- "nonfinite_or_nonnumeric_columns"
  else if(nrow(values)<2L || any(apply(values,2,stats::sd)==0)) reason <- "constant_column"
  else if(qr(sweep(values,2,colMeans(values)))$rank<ncol(values)) reason <- "rank_deficient"
  else if(ncol(values)==1L) value <- 1
  else value <- tryCatch(mean(diag(solve(stats::cor(values)))),error=function(e) {
    reason <<- conditionMessage(e)
    NA_real_
  })
  if(!is.finite(value) && !nzchar(reason)) reason <- "nonfinite_vif"
  list(value=value,status=if(is.finite(value)) "ok" else "not_estimable",reason=reason)
}

quality_values <- function(matrix,features,shap) {
  if(!length(features)) return(list(shap=NA_real_,vif=NA_real_,cor=NA_real_,shap_status="not_estimable",
    vif_status="not_estimable",cor_status="not_estimable",reason="empty_selection"))
  values <- as.matrix(matrix[,features,drop=FALSE])
  positions <- match(features,shap$X)
  if(anyNA(positions) || anyDuplicated(features)) stop("Selected columns are missing from SHAP or duplicated")
  vif <- feature_vif(values)
  cor_reason <- ""
  correlation <- NA_real_
  if(length(features)<2L) cor_reason <- "fewer_than_two_columns"
  else if(any(!is.finite(values)) || any(apply(values,2,stats::sd)==0)) cor_reason <- "nonfinite_or_constant_column"
  else {
    correlations <- stats::cor(values,use="complete.obs")
    correlation <- mean(abs(correlations[lower.tri(correlations)]))
  }
  list(shap=mean(shap$X0[positions]),vif=vif$value,cor=correlation,shap_status="ok",
       vif_status=vif$status,cor_status=if(is.finite(correlation)) "ok" else "not_estimable",
       reason=paste(c(if(nzchar(vif$reason)) paste0("vif: ",vif$reason),
                      if(nzchar(cor_reason)) paste0("cor: ",cor_reason)),collapse="; "))
}

main <- function(config) {
  matrix <- read.csv(file.path(config$data_dir,"X_train_processed5.csv"),check.names=FALSE)
  names(matrix) <- sub("^(num|cat)__","",names(matrix))
  shap <- read.csv(config$shap_file)
  if(anyDuplicated(shap$X) || any(!is.finite(shap$X0))) stop("SHAP feature names or values are invalid")
  if ("--check-only" %in% args) {
    for (method in config$methods) {
      path <- file.path(config$output_dir, "fea_num", paste0(method, "_features_5_years.csv"))
      if (!file.exists(path)) stop("Missing selection file: ", path)
    }
    cat("Feature-quality inputs checked\n")
    return(invisible(NULL))
  }
  quality_output <- file.path(config$output_dir, "comparison")
  existing <- file.path(quality_output, c("shap_impor_df.csv", "vif_mean_df.csv", "cor_mean_df.csv", "feature_selection_method_compare_status.csv"))
  if (any(file.exists(existing))) stop("Feature-quality outputs already exist; choose a new output directory")
  shap_values <- vif_values <- cor_values <- list()
  states <- list()
  for(method in config$methods) {
    folds <- read.csv(file.path(config$output_dir,"fea_num",paste0(method,"_features_5_years.csv")))
    if(!identical(names(folds),paste0("Fold_",1:5))) stop("Five named selection folds are required")
    metrics <- lapply(1:5,function(fold) {
      features <- as.character(folds[[fold]])
      features <- sub("^(num|cat)__","",features[!is.na(features) & nzchar(features)])
      result <- quality_values(matrix,features,shap)
      states[[length(states)+1L]] <<- data.frame(method=method,fold=fold,n_columns=length(features),
        shap_status=result$shap_status,vif_status=result$vif_status,cor_status=result$cor_status,reason=result$reason)
      result
    })
    shap_values[[method]] <- vapply(metrics,`[[`,numeric(1),"shap")
    vif_values[[method]] <- vapply(metrics,`[[`,numeric(1),"vif")
    cor_values[[method]] <- vapply(metrics,`[[`,numeric(1),"cor")
  }
  output <- file.path(config$output_dir,"comparison")
  dir.create(output,recursive=TRUE,showWarnings=FALSE)
  write.csv(as.data.frame(shap_values),file.path(output,"shap_impor_df.csv"),row.names=FALSE)
  write.csv(as.data.frame(vif_values),file.path(output,"vif_mean_df.csv"),row.names=FALSE)
  write.csv(as.data.frame(cor_values),file.path(output,"cor_mean_df.csv"),row.names=FALSE)
  write.csv(do.call(rbind,states),file.path(output,"feature_selection_method_compare_status.csv"),row.names=FALSE)
}
if(sys.nframe()==0L) main(config)
