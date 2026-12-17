# ==============================================================================
# 01_preprocess_eda.R
# 数据清洗、真实脏数据修复、异常值检测、缺失值插补与探索性统计分析（对应第3、4、5讲）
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
  library(mice)
})

cat("=== [Step 01] Loading raw dataset ===\n")
raw <- read.csv(paths$raw_csv, check.names = FALSE, stringsAsFactors = FALSE)

# ------------------------------------------------------------------------------
# 1. 原始数据体检与脏数据审计
# ------------------------------------------------------------------------------
n_raw_rows <- nrow(raw)
n_raw_cols <- ncol(raw)

# 标准化列名
names(raw)[names(raw) == "Student ID"] <- "student_id"
names(raw)[names(raw) == "Treatment arm"] <- "treatment_arm"
names(raw)[names(raw) == "Survey Q1"] <- "survey_q1_raw"
names(raw)[names(raw) == "Survey Q2"] <- "survey_q2_raw"
names(raw)[names(raw) == "Survey Q3"] <- "survey_q3_raw"
names(raw)[names(raw) == "Survey Q4"] <- "survey_q4_raw"
names(raw)[names(raw) == "Survey Q5"] <- "survey_q5_raw"

# 统计原始缺失值（仅含标准 NA，不含伪缺失 "-"）
raw_na_counts <- colSums(is.na(raw))

# 审计问卷 5 列的真实脏值（拼写错误、大小写混乱、伪缺失符号 "-"、乱码）
count_val <- function(vec, val) sum(!is.na(vec) & vec == val)

dirty_audit <- list(
  list(
    column = "Survey Q1 (自评学习收获)",
    issue_type = "拼写错误 / 大小写混乱 / 伪缺失",
    examples = "'A litttle' (528条拼写多t), 'moderately'/'quite a lot' 大小写不统一, '-' 伪缺失",
    affected_rows = count_val(raw$survey_q1_raw, "A litttle") +
                    count_val(raw$survey_q1_raw, "moderately") +
                    count_val(raw$survey_q1_raw, "quite a lot") +
                    count_val(raw$survey_q1_raw, "-"),
    fix_action = "统一拼写与大小写，'-' 转为 NA，映射为 1~5 有序 Likert 分值"
  ),
  list(
    column = "Survey Q2 (自评考试表现)",
    issue_type = "乱码录入 / 大小写混乱 / 伪缺失",
    examples = "'Abı' (土耳其语乱码), 'Above Average'/'Below Average'/'Very Poorly' 大小写不统一, '-'",
    affected_rows = count_val(raw$survey_q2_raw, "Abı") +
                    count_val(raw$survey_q2_raw, "Above Average") +
                    count_val(raw$survey_q2_raw, "Below Average") +
                    count_val(raw$survey_q2_raw, "Very Poorly") +
                    count_val(raw$survey_q2_raw, "-"),
    fix_action = "乱码与 '-' 置为 NA，统一大小写后映射为 1~5 有序分值"
  ),
  list(
    column = "Survey Q3 (考试用时区间)",
    issue_type = "漏字笔误 / 伪缺失",
    examples = "'15-2 min' (漏打0), '-' 伪缺失",
    affected_rows = count_val(raw$survey_q3_raw, "15-2 min") +
                    count_val(raw$survey_q3_raw, "-"),
    fix_action = "修正为 '15-20 min'，'-' 转 NA，按区间中点数值化（分钟）"
  ),
  list(
    column = "Survey Q4 (练习有效性感知)",
    issue_type = "大小写混乱 / 伪缺失",
    examples = "'ineffective', 'neutral', 'somewhat ineffective' 首字母大小写不统一, '-'",
    affected_rows = count_val(raw$survey_q4_raw, "ineffective") +
                    count_val(raw$survey_q4_raw, "neutral") +
                    count_val(raw$survey_q4_raw, "somewhat ineffective") +
                    count_val(raw$survey_q4_raw, "-"),
    fix_action = "统一大小写，'-' 转 NA，映射为 1~5 有序 Likert 分值"
  ),
  list(
    column = "Survey Q5 (时间权衡偏好)",
    issue_type = "逆序笔误 / 伪缺失",
    examples = "'15-10 min' (起止写反), '-' 伪缺失",
    affected_rows = count_val(raw$survey_q5_raw, "15-10 min") +
                    count_val(raw$survey_q5_raw, "-"),
    fix_action = "修正为 '10-15 min'，'-' 转 NA，按区间中点数值化（分钟）"
  ),
  list(
    column = "Grader & gpa_prev",
    issue_type = "关键字段缺失",
    examples = sprintf("Grader 缺失 %d 条；gpa_prev 缺失 %d 条（主样本 %d 条）",
                       sum(is.na(raw$Grader)), sum(is.na(raw$gpa_prev)),
                       sum(is.na(raw$gpa_prev[raw$Honors == 0]))),
    affected_rows = sum(is.na(raw$Grader)) + sum(is.na(raw$gpa_prev)),
    fix_action = "剔除 1 条 Grader 缺失记录；对 gpa_prev 采用班级中位数+mice PMM 插补并做 KS 一致性检验"
  )
)

# ------------------------------------------------------------------------------
# 2. 执行问卷字符串规范化与数值映射
# ------------------------------------------------------------------------------
df <- raw

# Q1: perceived_learning (1~5)
q1 <- tolower(trimws(df$survey_q1_raw))
q1[q1 == "a litttle"] <- "a little"
q1[q1 %in% c("-", "")] <- NA
q1_map <- c(
  "nothing at all" = 1,
  "a little" = 2,
  "moderately" = 3,
  "quite a lot" = 4,
  "a great deal" = 5
)
df$perceived_learning <- unname(q1_map[q1])

# Q2: perceived_performance (1~5)
q2 <- tolower(trimws(df$survey_q2_raw))
q2[q2 %in% c("-", "", "abı", "abi")] <- NA
q2_map <- c(
  "very poorly" = 1,
  "below average" = 2,
  "average" = 3,
  "above average" = 4,
  "excellent" = 5
)
df$perceived_performance <- unname(q2_map[q2])

# Q3: exam_duration_min (中点分钟)
q3 <- tolower(trimws(df$survey_q3_raw))
q3[q3 == "15-2 min"] <- "15-20 min"
q3[q3 %in% c("-", "")] <- NA
q3_map <- c(
  "0-5 min" = 2.5,
  "5-10 min" = 7.5,
  "10-15 min" = 12.5,
  "15-20 min" = 17.5,
  "20-25 min" = 22.5,
  "25-30 min" = 27.5
)
df$exam_duration_min <- unname(q3_map[q3])

# Q4: perceived_value (1~5)
q4 <- tolower(trimws(df$survey_q4_raw))
q4[q4 %in% c("-", "")] <- NA
q4_map <- c(
  "ineffective" = 1,
  "somewhat ineffective" = 2,
  "neutral" = 3,
  "somewhat effective" = 4,
  "effective" = 5
)
df$perceived_value <- unname(q4_map[q4])

# Q5: time_tradeoff_min
q5 <- tolower(trimws(df$survey_q5_raw))
q5[q5 == "15-10 min"] <- "10-15 min"
q5[q5 %in% c("-", "")] <- NA
df$time_tradeoff_min <- unname(q3_map[q5])

# ------------------------------------------------------------------------------
# 3. 缺失值模式诊断（mice::md.pattern）与 gpa_prev 插补验证
# ------------------------------------------------------------------------------
# 剔除 1 条 Grader 缺失（占比 0.03%）
n_grader_na <- sum(is.na(df$Grader))
df <- df[!is.na(df$Grader), ]

# 缺失值总览（清洗伪缺失后）
miss_cols <- c("gpa_prev", "perceived_learning", "perceived_performance",
               "exam_duration_min", "perceived_value", "time_tradeoff_min")
miss_summary <- lapply(miss_cols, function(cn) {
  n_m <- sum(is.na(df[[cn]]))
  list(
    variable = cn,
    missing_count = n_m,
    missing_pct = round(100 * n_m / nrow(df), 2),
    valid_count = nrow(df) - n_m
  )
})

# mice 缺失模式（选取核心分析列）
md_mat <- mice::md.pattern(df[, miss_cols], plot = FALSE)
md_patterns_top <- head(data.frame(
  pattern_count = as.integer(rownames(md_mat)[-nrow(md_mat)]),
  n_missing_vars = as.integer(md_mat[-nrow(md_mat), ncol(md_mat)]),
  stringsAsFactors = FALSE
), 8)

# 保存原始未插补 gpa_prev 用于完全案例基准对照 & 插补前后一致性检验
df$gpa_prev_raw <- df$gpa_prev

# 对 gpa_prev 进行 mice PMM 多重插补（按班级、年级、学习习惯预测）
set.seed(2026)
imp_vars <- c("gpa_prev", "Year", "Honors", "female", "education_parent",
              "math_hw_completion", "class_enjoyment", "n_weekday_study_hours",
              "n_weekend_study_hours", "private_tutorship")
imp_sub <- df[, imp_vars]
imp_obj <- mice::mice(imp_sub, m = 1, method = "pmm", maxit = 10, printFlag = FALSE, seed = 2026)
imp_completed <- mice::complete(imp_obj, 1)
df$gpa_prev_imp <- imp_completed$gpa_prev

# KS 分布一致性检验（插补前 vs 插补后，验证未扭曲原始分布）
ks_gpa <- suppressWarnings(ks.test(
  df$gpa_prev_raw[df$Honors == 0 & !is.na(df$gpa_prev_raw)],
  df$gpa_prev_imp[df$Honors == 0]
))

imputation_check <- list(
  n_imputed_all = sum(is.na(df$gpa_prev_raw)),
  n_imputed_main = sum(is.na(df$gpa_prev_raw[df$Honors == 0])),
  raw_mean = safe_num(mean(df$gpa_prev_raw[df$Honors == 0], na.rm = TRUE), 5),
  raw_sd = safe_num(sd(df$gpa_prev_raw[df$Honors == 0], na.rm = TRUE), 5),
  raw_median = safe_num(median(df$gpa_prev_raw[df$Honors == 0], na.rm = TRUE), 5),
  imp_mean = safe_num(mean(df$gpa_prev_imp[df$Honors == 0]), 5),
  imp_sd = safe_num(sd(df$gpa_prev_imp[df$Honors == 0]), 5),
  imp_median = safe_num(median(df$gpa_prev_imp[df$Honors == 0]), 5),
  ks_statistic = safe_num(ks_gpa$statistic, 5),
  ks_pvalue = safe_num(ks_gpa$p.value, 5)
)

# ------------------------------------------------------------------------------
# 4. 异常值检测（1.5 IQR 箱线图法，对应第 4 讲）与缩尾处理
# ------------------------------------------------------------------------------
iqr_audit <- function(x, var_name, label) {
  xv <- x[is.finite(x)]
  q1 <- unname(quantile(xv, 0.25))
  q2 <- unname(quantile(xv, 0.50))
  q3 <- unname(quantile(xv, 0.75))
  iqr_v <- q3 - q1
  lo <- q1 - 1.5 * iqr_v
  hi <- q3 + 1.5 * iqr_v
  n_low <- sum(xv < lo)
  n_high <- sum(xv > hi)
  list(
    variable = var_name,
    label = label,
    q1 = safe_num(q1, 4),
    median = safe_num(q2, 4),
    q3 = safe_num(q3, 4),
    iqr = safe_num(iqr_v, 4),
    lower_bound = safe_num(lo, 4),
    upper_bound = safe_num(hi, 4),
    min_val = safe_num(min(xv), 4),
    max_val = safe_num(max(xv), 4),
    n_outliers_low = n_low,
    n_outliers_high = n_high,
    n_outliers_total = n_low + n_high,
    outlier_pct = round(100 * (n_low + n_high) / length(xv), 2)
  )
}

df0_idx <- df$Honors == 0
outlier_report <- list(
  iqr_audit(df$n_weekday_study_hours[df0_idx], "n_weekday_study_hours", "工作日每日学习时长(小时)"),
  iqr_audit(df$n_weekend_study_hours[df0_idx], "n_weekend_study_hours", "周末每日学习时长(小时)"),
  iqr_audit(df$gpa_prev_imp[df0_idx], "gpa_prev", "既往 GPA"),
  iqr_audit(df$Part2Tot[df0_idx], "Part2Tot", "Part 2 辅助练习得分率"),
  iqr_audit(df$Part3Tot[df0_idx], "Part3Tot", "Part 3 独立考试得分率")
)

# 对学习时长异常高值做 99% / 合理上界缩尾（Winsorize：工作日上限 6 小时，周末上限 9 小时）
winsorize_upper <- function(x, cap) pmin(x, cap)
df$weekday_study_win <- winsorize_upper(df$n_weekday_study_hours, 6)
df$weekend_study_win <- winsorize_upper(df$n_weekend_study_hours, 9)

# ------------------------------------------------------------------------------
# 5. 特征工程：实验分组标签、AI拐杖落差、能力错觉指数与高危分类标签
# ------------------------------------------------------------------------------
df$arm_code <- factor(df$treatment_arm, levels = c("control", "vanilla", "augmented"))
arm_cn_map <- c(
  "control" = "Control (无AI对照组)",
  "vanilla" = "GPT Base (无护栏AI)",
  "augmented" = "GPT Tutor (带护栏AI)"
)
df$arm_label <- unname(arm_cn_map[as.character(df$arm_code)])

# AI 拐杖落差（练习分 - 独立考试分）：正值越大说明撤AI后跌落越惨
df$crutch_gap <- df$Part2Tot - df$Part3Tot

# 标记实验记录中 5 个存在规程执行偏差的班级场次（Non-compliers），用于稳健性验证
df$is_non_complier <- as.integer(
  (df$Class == "11S" & df$Session == 2) |
  (df$Class == "11S" & df$Session == 4) |
  (df$Class == "10A" & df$Session == 2) |
  (df$Class == "9J"  & df$Session == 1) |
  (df$Class == "10B" & df$Session == 3)
)

# 在主样本(Honors==0)上计算 gpa 三分位切点并推广至全样本
gpa_cuts <- unname(quantile(df$gpa_prev_imp[df$Honors == 0], probs = c(1/3, 2/3)))
df$gpa_tier <- cut(
  df$gpa_prev_imp,
  breaks = c(-Inf, gpa_cuts[1], gpa_cuts[2], Inf),
  labels = c("低基础 (Bottom 33%)", "中基础 (Middle 33%)", "高基础 (Top 33%)"),
  include.lowest = TRUE
)

# 分类目标变量 1（主分类任务）：独立考试未达标高危（Part3Tot < 0.30，即低于主样本均值0.309，占比约54.4%，有效避开0分地板效应）
df$high_risk <- as.integer(df$Part3Tot < 0.30)

# 分类目标变量 2（辅助任务）：显著依赖滑坡（crutch_gap >= 0.30）
df$severe_drop <- as.integer(df$crutch_gap >= 0.30)

# 能力错觉指数（Illusion of Competence）：主观自评表现 Z-score - 实际独立考试分 Z-score
p3_m <- mean(df$Part3Tot[df$Honors == 0], na.rm = TRUE)
p3_s <- sd(df$Part3Tot[df$Honors == 0], na.rm = TRUE)
pp_m <- mean(df$perceived_performance[df$Honors == 0], na.rm = TRUE)
pp_s <- sd(df$perceived_performance[df$Honors == 0], na.rm = TRUE)
df$illusion_gap <- ((df$perceived_performance - pp_m) / pp_s) - ((df$Part3Tot - p3_m) / p3_s)

# ------------------------------------------------------------------------------
# 6. 写出清洗后数据集 & EDA 统计汇总 JSON
# ------------------------------------------------------------------------------
df_main <- df[df$Honors == 0, ]

write.csv(df, file.path(paths$proc_dir, "clean_all.csv"), row.names = FALSE)
write.csv(df_main, file.path(paths$proc_dir, "clean_main.csv"), row.names = FALSE)
cat(sprintf("[OK] Saved clean_all.csv (%d rows) and clean_main.csv (%d rows)\n", nrow(df), nrow(df_main)))

# 各分组描述统计汇总（主样本 Honors==0）
summarize_group <- function(sub, group_name) {
  list(
    group = group_name,
    n_obs = nrow(sub),
    n_students = length(unique(sub$student_id)),
    part2_mean = safe_num(mean(sub$Part2Tot, na.rm = TRUE)),
    part2_sd = safe_num(sd(sub$Part2Tot, na.rm = TRUE)),
    part2_median = safe_num(median(sub$Part2Tot, na.rm = TRUE)),
    part3_mean = safe_num(mean(sub$Part3Tot, na.rm = TRUE)),
    part3_sd = safe_num(sd(sub$Part3Tot, na.rm = TRUE)),
    part3_median = safe_num(median(sub$Part3Tot, na.rm = TRUE)),
    crutch_gap_mean = safe_num(mean(sub$crutch_gap, na.rm = TRUE)),
    crutch_gap_sd = safe_num(sd(sub$crutch_gap, na.rm = TRUE)),
    gpa_mean = safe_num(mean(sub$gpa_prev_imp, na.rm = TRUE)),
    high_risk_rate = round(100 * mean(sub$high_risk, na.rm = TRUE), 2),
    severe_drop_rate = round(100 * mean(sub$severe_drop, na.rm = TRUE), 2),
    perceived_learning_mean = safe_num(mean(sub$perceived_learning, na.rm = TRUE), 3),
    perceived_perf_mean = safe_num(mean(sub$perceived_performance, na.rm = TRUE), 3),
    perceived_value_mean = safe_num(mean(sub$perceived_value, na.rm = TRUE), 3),
    illusion_gap_mean = safe_num(mean(sub$illusion_gap, na.rm = TRUE), 3)
  )
}

arm_levels <- c("control", "vanilla", "augmented")
group_stats_main <- lapply(arm_levels, function(a) {
  summarize_group(df_main[df_main$treatment_arm == a, ], unname(arm_cn_map[a]))
})

group_stats_honors <- lapply(arm_levels, function(a) {
  summarize_group(df[df$Honors == 1 & df$treatment_arm == a, ], unname(arm_cn_map[a]))
})

# 按 GPA 层次 × AI 分组交叉汇总（用于展示异质性）
tier_levels <- levels(df_main$gpa_tier)
tier_arm_stats <- list()
idx <- 1
for (t_lv in tier_levels) {
  for (a in arm_levels) {
    sub <- df_main[df_main$gpa_tier == t_lv & df_main$treatment_arm == a, ]
    tier_arm_stats[[idx]] <- list(
      gpa_tier = t_lv,
      arm_code = a,
      arm_label = unname(arm_cn_map[a]),
      n = nrow(sub),
      part2_mean = safe_num(mean(sub$Part2Tot, na.rm = TRUE)),
      part3_mean = safe_num(mean(sub$Part3Tot, na.rm = TRUE)),
      part3_se = safe_num(sd(sub$Part3Tot, na.rm = TRUE) / sqrt(nrow(sub))),
      crutch_gap_mean = safe_num(mean(sub$crutch_gap, na.rm = TRUE)),
      high_risk_rate = round(100 * mean(sub$high_risk, na.rm = TRUE), 2)
    )
    idx <- idx + 1
  }
}

# GPT 本身在练习题上的错误率统计（来自 gpt_answers_full.csv）
gpt_raw <- read.csv(paths$gpt_csv, check.names = FALSE, stringsAsFactors = FALSE)
gpt_error_summary <- list(
  n_problems = nrow(gpt_raw),
  avg_accuracy_pct = round(100 * mean(gpt_raw$total_correct / 10, na.rm = TRUE), 2),
  avg_logical_error_pct = round(100 * mean(gpt_raw$logical_errors / 10, na.rm = TRUE), 2),
  avg_arithmetic_error_pct = round(100 * mean(gpt_raw$arithmetic_errors / 10, na.rm = TRUE), 2),
  problems_with_any_error_pct = round(100 * mean(gpt_raw$total_correct < 10, na.rm = TRUE), 2)
)

eda_payload <- list(
  dataset_overview = list(
    raw_rows = n_raw_rows,
    raw_cols = n_raw_cols,
    clean_all_rows = nrow(df),
    clean_main_rows = nrow(df_main),
    honors_rows = sum(df$Honors == 1),
    n_students_all = length(unique(df$student_id)),
    n_students_main = length(unique(df_main$student_id)),
    n_classes_all = length(unique(df$Class)),
    n_classes_main = length(unique(df_main$Class)),
    n_teachers = length(unique(df$teacher)),
    n_sessions = length(unique(df$Session)),
    n_non_complier_rows = sum(df_main$is_non_complier == 1),
    grader_na_dropped = n_grader_na,
    gpa_tier_cuts = round(gpa_cuts, 4),
    high_risk_threshold = 0.30,
    high_risk_overall_pct = round(100 * mean(df_main$high_risk), 2)
  ),
  dirty_data_audit = dirty_audit,
  missing_summary = miss_summary,
  mice_top_patterns = md_patterns_top,
  imputation_check = imputation_check,
  outlier_report = outlier_report,
  group_stats_main = group_stats_main,
  group_stats_honors = group_stats_honors,
  tier_arm_stats = tier_arm_stats,
  gpt_error_summary = gpt_error_summary
)

write_artifact_json(eda_payload, file.path(paths$art_dir, "01_eda_preprocess.json"))
cat("=== [Step 01] Completed successfully ===\n")
