# ==============================================================================
# run_all.R
# 一键复现本项目全部 R 统计分析与建模管道（Step 01 ~ Step 04）
# ==============================================================================

t0 <- Sys.time()
cat("==============================================================\n")
cat("  AI 辅助学习拐杖效应：全套 R 统计分析与建模管道启动\n")
cat("==============================================================\n\n")

base_dir <- if (dir.exists("project_genai_learning/code/r_modeling")) {
  "project_genai_learning/code/r_modeling"
} else if (dir.exists("code/r_modeling")) {
  "code/r_modeling"
} else {
  "."
}

scripts <- c(
  "01_preprocess_eda.R",
  "02_hypothesis_anova_corr.R",
  "03_regression_models.R",
  "04_classification_bn.R"
)

for (sc in scripts) {
  cat(sprintf("\n>>> Running %s ...\n", sc))
  source(file.path(base_dir, sc), local = FALSE)
  rm(list = setdiff(ls(), c("t0", "base_dir", "scripts", "sc")))
}

elapsed <- round(as.numeric(difftime(Sys.time(), t0, units = "secs")), 1)
cat("\n==============================================================\n")
cat(sprintf("  全部 4 个 R 统计建模模块执行完毕！总耗时: %.1f 秒\n", elapsed))
cat("==============================================================\n")
