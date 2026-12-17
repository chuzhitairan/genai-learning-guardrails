# ==============================================================================
# 公共初始化与辅助函数（所有 R 建模脚本共享）
# ==============================================================================

init_project_env <- function() {
  # 自动定位项目根目录 project_genai_learning
  candidates <- c(
    "project_genai_learning",
    ".",
    "..",
    "../.."
  )
  proj_root <- NULL
  for (cand in candidates) {
    if (file.exists(file.path(cand, "data", "raw", "final_data.csv"))) {
      proj_root <- normalizePath(cand, winslash = "/")
      break
    }
  }
  if (is.null(proj_root)) {
    stop("无法定位 project_genai_learning/data/raw/final_data.csv，请在工作区或项目目录运行。")
  }

  # 优先挂载项目自带的 .r_lib，确保跨环境自包含可复现
  local_lib <- file.path(proj_root, ".r_lib")
  if (dir.exists(local_lib)) {
    .libPaths(c(normalizePath(local_lib, winslash = "/"), R.home("library")))
  }

  dir.create(file.path(proj_root, "data", "processed"), recursive = TRUE, showWarnings = FALSE)
  dir.create(file.path(proj_root, "code", "artifacts"), recursive = TRUE, showWarnings = FALSE)

  list(
    root = proj_root,
    raw_csv = file.path(proj_root, "data", "raw", "final_data.csv"),
    gpt_csv = file.path(proj_root, "data", "raw", "gpt_answers_full.csv"),
    proc_dir = file.path(proj_root, "data", "processed"),
    art_dir = file.path(proj_root, "code", "artifacts")
  )
}

write_artifact_json <- function(obj, path) {
  suppressPackageStartupMessages(library(jsonlite))
  write_json(
    obj,
    path = path,
    auto_unbox = TRUE,
    pretty = TRUE,
    digits = 6,
    na = "null"
  )
  cat(sprintf("[OK] Exported JSON: %s\n", path))
}

safe_num <- function(x, digits = 4) {
  if (is.null(x) || length(x) == 0 || is.na(x) || !is.finite(x)) return(NA_real_)
  round(as.numeric(x), digits)
}

cohens_d <- function(x, y) {
  x <- x[is.finite(x)]
  y <- y[is.finite(y)]
  nx <- length(x); ny <- length(y)
  sp <- sqrt(((nx - 1) * var(x) + (ny - 1) * var(y)) / (nx + ny - 2))
  if (sp == 0) return(0)
  (mean(x) - mean(y)) / sp
}
