# 一键安装本项目所需的 R 统计建模扩展包
# 默认优先使用清华大学 CRAN 镜像（与第 1 讲课件一致）

args <- commandArgs(trailingOnly = TRUE)
lib_dir <- if (length(args) >= 1) args[1] else "project_genai_learning/.r_lib"
if (nzchar(lib_dir)) {
  dir.create(lib_dir, recursive = TRUE, showWarnings = FALSE)
  .libPaths(c(normalizePath(lib_dir, winslash = "/"), R.home("library")))
}

required_pkgs <- c(
  "jsonlite",
  "sandwich",
  "lmtest",
  "car",
  "lme4",
  "lmerTest",
  "e1071",
  "pROC",
  "bnlearn",
  "randomForest",
  "mice"
)

installed <- rownames(installed.packages(lib.loc = .libPaths()))
# 检查已装包是否存在缺失依赖
check_loadable <- function(pkg) {
  tryCatch(suppressPackageStartupMessages(requireNamespace(pkg, quietly = TRUE)), error = function(e) FALSE)
}
to_install <- required_pkgs[!vapply(required_pkgs, check_loadable, logical(1))]

if (length(to_install) > 0) {
  cat("Installing R packages (self-contained):", paste(to_install, collapse = ", "), "\n")
  install.packages(
    to_install,
    lib = .libPaths()[1],
    repos = "https://mirrors.tuna.tsinghua.edu.cn/CRAN/",
    dependencies = c("Depends", "Imports", "LinkingTo"),
    type = if (.Platform$OS.type == "windows") "binary" else getOption("pkgType")
  )
} else {
  cat("All required R packages are already installed and loadable.\n")
}

still_missing <- required_pkgs[!vapply(required_pkgs, check_loadable, logical(1))]
if (length(still_missing) > 0) {
  cat("WARNING: Still missing or unloadable packages:", paste(still_missing, collapse = ", "), "\n")
  quit(status = 1)
} else {
  cat("SUCCESS: All required R packages verified!\n")
}
