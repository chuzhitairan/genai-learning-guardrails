# ==============================================================================
# 02_hypothesis_anova_corr.R
# 分布检验、随机化平衡检验、假设检验(t/Wilcoxon)、单/双因素ANOVA与相关分析（第5~8讲）
# ==============================================================================

common_candidates <- c(
  "project_genai_learning/code/r_modeling/_common.R",
  "code/r_modeling/_common.R",
  "_common.R"
)
source(common_candidates[file.exists(common_candidates)][1])
paths <- init_project_env()

suppressPackageStartupMessages({
  library(jsonlite)
  library(car)
  library(e1071)
})

cat("=== [Step 02] Running hypothesis tests, ANOVA, and correlation analysis ===\n")
df_main <- read.csv(file.path(paths$proc_dir, "clean_main.csv"), stringsAsFactors = FALSE)
df_all  <- read.csv(file.path(paths$proc_dir, "clean_all.csv"), stringsAsFactors = FALSE)

df_main$arm_code <- factor(df_main$arm_code, levels = c("control", "vanilla", "augmented"))
df_main$gpa_tier <- factor(df_main$gpa_tier, levels = c("低基础 (Bottom 33%)", "中基础 (Middle 33%)", "高基础 (Top 33%)"))
df_all$arm_code  <- factor(df_all$arm_code, levels = c("control", "vanilla", "augmented"))
df_all$Honors_f  <- factor(df_all$Honors, levels = c(0, 1), labels = c("普通班 (Regular)", "重点班 (Honors)"))

# ------------------------------------------------------------------------------
# 1. 核心变量分布形态与正态性检验（第 5 讲）
# ------------------------------------------------------------------------------
dist_vars <- list(
  list(col = "Part2Tot", label = "Part 2 辅助练习得分率"),
  list(col = "Part3Tot", label = "Part 3 独立考试得分率"),
  list(col = "crutch_gap", label = "AI 拐杖落差 (Part2 - Part3)"),
  list(col = "gpa_prev_imp", label = "既往 GPA"),
  list(col = "perceived_learning", label = "自评学习收获 (1~5)"),
  list(col = "perceived_performance", label = "自评考试表现 (1~5)"),
  list(col = "illusion_gap", label = "能力错觉指数 (Z_感知 - Z_实考)")
)

distribution_tests <- lapply(dist_vars, function(item) {
  x <- df_main[[item$col]]
  x <- x[is.finite(x)]
  # Shapiro-Wilk 最大样本 5000，这里 n<=2898 直接全量检验
  sw <- shapiro.test(x)
  # 与同均值方差正态分布做 KS 检验
  ks <- suppressWarnings(ks.test(x, "pnorm", mean = mean(x), sd = sd(x)))
  list(
    variable = item$col,
    label = item$label,
    n = length(x),
    mean = safe_num(mean(x), 4),
    sd = safe_num(sd(x), 4),
    median = safe_num(median(x), 4),
    skewness = safe_num(e1071::skewness(x), 4),
    kurtosis = safe_num(e1071::kurtosis(x), 4),
    shapiro_W = safe_num(sw$statistic, 4),
    shapiro_p = safe_num(sw$p.value, 6),
    ks_D = safe_num(ks$statistic, 4),
    ks_p = safe_num(ks$p.value, 6),
    normal_conclusion = ifelse(sw$p.value < 0.05, "偏离严格正态(大样本下结合非参数交叉验证)", "近似正态分布")
  )
})

# ------------------------------------------------------------------------------
# 2. 实验前协变量随机化平衡检验（第 6、7 讲）
# ------------------------------------------------------------------------------
bal_cont <- list(
  list(col = "gpa_prev_imp", label = "既往 GPA"),
  list(col = "education_parent", label = "家长受教育程度"),
  list(col = "weekday_study_win", label = "工作日学习时长(缩尾)"),
  list(col = "weekend_study_win", label = "周末学习时长(缩尾)"),
  list(col = "math_hw_completion", label = "数学作业完成度"),
  list(col = "class_enjoyment", label = "课堂喜爱度")
)

balance_tests <- lapply(bal_cont, function(item) {
  fit <- aov(df_main[[item$col]] ~ df_main$arm_code)
  sm <- summary(fit)[[1]]
  means <- tapply(df_main[[item$col]], df_main$arm_code, mean, na.rm = TRUE)
  list(
    variable = item$col,
    label = item$label,
    test_type = "单因素 ANOVA (F检验)",
    control_mean = safe_num(means["control"], 4),
    gptbase_mean = safe_num(means["vanilla"], 4),
    gpttutor_mean = safe_num(means["augmented"], 4),
    statistic = safe_num(sm[["F value"]][1], 4),
    p_value = safe_num(sm[["Pr(>F)"]][1], 4),
    balanced = ifelse(sm[["Pr(>F)"]][1] >= 0.05, "平衡 (p >= 0.05)", "存在轻微差异 (回归中已控制)")
  )
})

# 二分类协变量用卡方独立性检验
bal_bin <- list(
  list(col = "female", label = "女性比例"),
  list(col = "private_tutorship", label = "接受校外私教比例"),
  list(col = "hw_help", label = "作业获得他人帮助比例")
)

balance_bin_tests <- lapply(bal_bin, function(item) {
  tbl <- table(df_main$arm_code, df_main[[item$col]])
  cs <- chisq.test(tbl)
  props <- prop.table(tbl, 1)[, "1"]
  list(
    variable = item$col,
    label = item$label,
    test_type = "卡方独立性检验 (Chi-square)",
    control_mean = safe_num(props["control"], 4),
    gptbase_mean = safe_num(props["vanilla"], 4),
    gpttutor_mean = safe_num(props["augmented"], 4),
    statistic = safe_num(cs$statistic, 4),
    p_value = safe_num(cs$p.value, 4),
    balanced = ifelse(cs$p.value >= 0.05, "平衡 (p >= 0.05)", "存在轻微差异 (回归中已控制)")
  )
})
balance_tests <- c(balance_tests, balance_bin_tests)

# ------------------------------------------------------------------------------
# 3. 三组两两假设检验：Welch t 检验 + Wilcoxon 秩和检验 + Cohen's d（第 6 讲）
# ------------------------------------------------------------------------------
pair_defs <- list(
  list(a = "vanilla", b = "control", name = "GPT Base vs Control"),
  list(a = "augmented", b = "control", name = "GPT Tutor vs Control"),
  list(a = "augmented", b = "vanilla", name = "GPT Tutor vs GPT Base")
)

test_metrics <- list(
  list(col = "Part2Tot", label = "Part 2 辅助练习分"),
  list(col = "Part3Tot", label = "Part 3 独立考试分"),
  list(col = "crutch_gap", label = "AI 拐杖落差 (Part2-Part3)"),
  list(col = "perceived_learning", label = "自评学习收获"),
  list(col = "perceived_performance", label = "自评考试表现"),
  list(col = "illusion_gap", label = "能力错觉指数")
)

pairwise_tests <- list()
k <- 1
for (m in test_metrics) {
  for (pr in pair_defs) {
    xa <- df_main[[m$col]][df_main$arm_code == pr$a]
    xb <- df_main[[m$col]][df_main$arm_code == pr$b]
    xa <- xa[is.finite(xa)]; xb <- xb[is.finite(xb)]
    tt <- t.test(xa, xb)
    wt <- wilcox.test(xa, xb)
    vt <- var.test(xa, xb)
    pairwise_tests[[k]] <- list(
      metric = m$col,
      metric_label = m$label,
      comparison = pr$name,
      mean_a = safe_num(mean(xa), 4),
      mean_b = safe_num(mean(xb), 4),
      diff = safe_num(mean(xa) - mean(xb), 4),
      ci_low = safe_num(tt$conf.int[1], 4),
      ci_high = safe_num(tt$conf.int[2], 4),
      t_stat = safe_num(tt$statistic, 4),
      t_p = safe_num(tt$p.value, 6),
      wilcox_p = safe_num(wt$p.value, 6),
      var_test_p = safe_num(vt$p.value, 6),
      cohens_d = safe_num(cohens_d(xa, xb), 4),
      significant = ifelse(tt$p.value < 0.001, "*** (p<0.001)",
                    ifelse(tt$p.value < 0.01, "** (p<0.01)",
                    ifelse(tt$p.value < 0.05, "* (p<0.05)", "不显著")))
    )
    k <- k + 1
  }
}

# 比例检验：三组高危率 (high_risk = 1) 两两卡方/比例检验
prop_tests <- list()
for (i in seq_along(pair_defs)) {
  pr <- pair_defs[[i]]
  xa <- df_main$high_risk[df_main$arm_code == pr$a]
  xb <- df_main$high_risk[df_main$arm_code == pr$b]
  pt <- prop.test(c(sum(xa), sum(xb)), c(length(xa), length(xb)), correct = FALSE)
  prop_tests[[i]] <- list(
    comparison = pr$name,
    rate_a_pct = round(100 * mean(xa), 2),
    rate_b_pct = round(100 * mean(xb), 2),
    diff_pp = round(100 * (mean(xa) - mean(xb)), 2),
    chi2_stat = safe_num(pt$statistic, 4),
    p_value = safe_num(pt$p.value, 6)
  )
}

# ------------------------------------------------------------------------------
# 4. 单因素与双因素方差分析 ANOVA（第 7 讲）
# ------------------------------------------------------------------------------
extract_anova_table <- function(aov_fit) {
  sm <- as.data.frame(summary(aov_fit)[[1]])
  sm$Term <- trimws(rownames(sm))
  lapply(seq_len(nrow(sm)), function(i) {
    list(
      term = sm$Term[i],
      df = as.integer(sm$Df[i]),
      sum_sq = safe_num(sm$`Sum Sq`[i], 4),
      mean_sq = safe_num(sm$`Mean Sq`[i], 4),
      f_value = safe_num(sm$`F value`[i], 4),
      p_value = safe_num(sm$`Pr(>F)`[i], 6)
    )
  })
}

extract_tukey <- function(tukey_obj, term_name = "arm_code") {
  mat <- as.data.frame(tukey_obj[[term_name]])
  mat$pair <- rownames(mat)
  lapply(seq_len(nrow(mat)), function(i) {
    list(
      pair = mat$pair[i],
      diff = safe_num(mat$diff[i], 4),
      lwr = safe_num(mat$lwr[i], 4),
      upr = safe_num(mat$upr[i], 4),
      p_adj = safe_num(mat$`p adj`[i], 6)
    )
  })
}

# 4.1 单因素 ANOVA：Part2Tot, Part3Tot, crutch_gap
aov_p2 <- aov(Part2Tot ~ arm_code, data = df_main)
aov_p3 <- aov(Part3Tot ~ arm_code, data = df_main)
aov_cg <- aov(crutch_gap ~ arm_code, data = df_main)

lev_p3 <- car::leveneTest(Part3Tot ~ arm_code, data = df_main)
kw_p3  <- kruskal.test(Part3Tot ~ arm_code, data = df_main)
kw_p2  <- kruskal.test(Part2Tot ~ arm_code, data = df_main)

# 4.2 双因素 ANOVA（含交互作用）
# (A) AI分组 × 既往GPA层次 -> Part3Tot
aov_2way_gpa_p3 <- aov(Part3Tot ~ arm_code * gpa_tier, data = df_main)
# (B) AI分组 × 既往GPA层次 -> crutch_gap
aov_2way_gpa_cg <- aov(crutch_gap ~ arm_code * gpa_tier, data = df_main)
# (C) AI分组 × 是否重点班(Honors) -> Part3Tot (全样本)
aov_2way_honors <- aov(Part3Tot ~ arm_code * Honors_f, data = df_all)
# (D) AI分组 × 性别 -> Part3Tot
df_main$female_f <- factor(df_main$female, levels = c(0, 1), labels = c("男", "女"))
aov_2way_gender <- aov(Part3Tot ~ arm_code * female_f, data = df_main)

anova_results <- list(
  oneway_part2 = list(
    title = "单因素 ANOVA：AI 分组 → Part 2 辅助练习得分",
    table = extract_anova_table(aov_p2),
    tukey = extract_tukey(TukeyHSD(aov_p2)),
    kruskal_chi2 = safe_num(kw_p2$statistic, 4),
    kruskal_p = safe_num(kw_p2$p.value, 6)
  ),
  oneway_part3 = list(
    title = "单因素 ANOVA：AI 分组 → Part 3 独立考试得分",
    table = extract_anova_table(aov_p3),
    tukey = extract_tukey(TukeyHSD(aov_p3)),
    levene_F = safe_num(lev_p3$`F value`[1], 4),
    levene_p = safe_num(lev_p3$`Pr(>F)`[1], 6),
    kruskal_chi2 = safe_num(kw_p3$statistic, 4),
    kruskal_p = safe_num(kw_p3$p.value, 6)
  ),
  oneway_crutch_gap = list(
    title = "单因素 ANOVA：AI 分组 → AI 拐杖落差 (Part2 - Part3)",
    table = extract_anova_table(aov_cg),
    tukey = extract_tukey(TukeyHSD(aov_cg))
  ),
  twoway_arm_gpa_part3 = list(
    title = "双因素 ANOVA（含交互）：AI 分组 × GPA基础层次 → Part 3 独立考试得分",
    table = extract_anova_table(aov_2way_gpa_p3)
  ),
  twoway_arm_gpa_crutch = list(
    title = "双因素 ANOVA（含交互）：AI 分组 × GPA基础层次 → AI 拐杖落差",
    table = extract_anova_table(aov_2way_gpa_cg)
  ),
  twoway_arm_honors = list(
    title = "双因素 ANOVA（含交互，全样本）：AI 分组 × 是否重点班 → Part 3 独立考试得分",
    table = extract_anova_table(aov_2way_honors)
  ),
  twoway_arm_gender = list(
    title = "双因素 ANOVA（含交互）：AI 分组 × 性别 → Part 3 独立考试得分",
    table = extract_anova_table(aov_2way_gender)
  )
)

# ------------------------------------------------------------------------------
# 5. 相关分析：Pearson & Spearman 矩阵与显著性检验（第 8 讲）
# ------------------------------------------------------------------------------
corr_cols <- c(
  "Part3Tot", "Part2Tot", "crutch_gap", "gpa_prev_imp",
  "perceived_learning", "perceived_performance", "illusion_gap",
  "weekday_study_win", "weekend_study_win", "math_hw_completion",
  "class_enjoyment", "education_parent", "chatgpt_use"
)
corr_labels <- c(
  "独立考试分(Part3)", "辅助练习分(Part2)", "拐杖落差(Gap)", "既往GPA",
  "自评收获(Q1)", "自评表现(Q2)", "能力错觉指数",
  "工作日学习时长", "周末学习时长", "数学作业完成度",
  "课堂喜爱度", "家长学历", "既往ChatGPT使用"
)

mat_corr <- df_main[, corr_cols]
p_n <- length(corr_cols)
pearson_r <- matrix(NA_real_, p_n, p_n)
pearson_p <- matrix(NA_real_, p_n, p_n)
spearman_r <- matrix(NA_real_, p_n, p_n)
spearman_p <- matrix(NA_real_, p_n, p_n)

for (i in seq_len(p_n)) {
  for (j in seq_len(p_n)) {
    if (i == j) {
      pearson_r[i, j] <- 1; pearson_p[i, j] <- 0
      spearman_r[i, j] <- 1; spearman_p[i, j] <- 0
    } else {
      ct_p <- cor.test(mat_corr[[i]], mat_corr[[j]], method = "pearson")
      ct_s <- suppressWarnings(cor.test(mat_corr[[i]], mat_corr[[j]], method = "spearman"))
      pearson_r[i, j] <- round(unname(ct_p$estimate), 4)
      pearson_p[i, j] <- round(ct_p$p.value, 6)
      spearman_r[i, j] <- round(unname(ct_s$estimate), 4)
      spearman_p[i, j] <- round(ct_s$p.value, 6)
    }
  }
}

# 与核心结局 Part3Tot 的相关性排行表
corr_with_part3 <- lapply(seq(2, p_n), function(j) {
  list(
    variable = corr_cols[j],
    label = corr_labels[j],
    pearson_r = pearson_r[1, j],
    pearson_p = pearson_p[1, j],
    spearman_rho = spearman_r[1, j],
    spearman_p = spearman_p[1, j]
  )
})

inference_payload <- list(
  distribution_tests = distribution_tests,
  balance_tests = balance_tests,
  pairwise_tests = pairwise_tests,
  high_risk_prop_tests = prop_tests,
  anova_results = anova_results,
  correlation = list(
    variables = corr_cols,
    labels = corr_labels,
    pearson_r = pearson_r,
    pearson_p = pearson_p,
    spearman_r = spearman_r,
    spearman_p = spearman_p,
    target_part3_ranking = corr_with_part3
  )
)

write_artifact_json(inference_payload, file.path(paths$art_dir, "02_inference_results.json"))
cat("=== [Step 02] Completed successfully ===\n")
