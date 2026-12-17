# ==============================================================================
# 03_regression_models.R
# 回归模型族：PNAS原论文OLS复现、全协变量OLS、AIC逐步回归优化、
# 多项式非线性回归、线性混合效应模型(LMM)、回归诊断与稳健性检验（对应第9、11讲）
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
  library(sandwich)
  library(lmtest)
  library(car)
  library(lme4)
  library(lmerTest)
})

cat("=== [Step 03] Running Regression & Mixed-Effects Modeling ===\n")
df_main <- read.csv(file.path(paths$proc_dir, "clean_main.csv"), stringsAsFactors = FALSE)
df_all  <- read.csv(file.path(paths$proc_dir, "clean_all.csv"), stringsAsFactors = FALSE)

prep_factors <- function(d) {
  d$teacher <- as.factor(d$teacher)
  d$Session <- as.factor(d$Session)
  d$Year    <- as.factor(d$Year)
  d$Grader  <- as.factor(d$Grader)
  d$Class   <- as.factor(d$Class)
  d$student_id <- as.factor(d$student_id)
  d$gpa_c   <- d$gpa_prev_imp - mean(d$gpa_prev_imp, na.rm = TRUE) # 中心化便于交互项与多项式解释
  d
}

df_main <- prep_factors(df_main)
df_all  <- prep_factors(df_all)

# 原始未插补 gpa 的完全案例集（用于与 PNAS 原论文逐位核对）
df_orig_cc <- df_main[!is.na(df_main$gpa_prev_raw), ]

# 辅助：提取回归系数表（含普通SE与可选聚类稳健SE）
extract_lm_coefs <- function(model, cluster_vec = NULL, keep_terms = NULL) {
  sm <- summary(model)$coefficients
  terms <- rownames(sm)
  if (!is.null(cluster_vec)) {
    vc <- sandwich::vcovCL(model, cluster = cluster_vec)
    ct <- lmtest::coeftest(model, vcov. = vc)
    cl_se <- ct[, "Std. Error"]
    cl_t  <- ct[, "t value"]
    cl_p  <- ct[, "Pr(>|t|)"]
  } else {
    cl_se <- rep(NA_real_, length(terms))
    cl_t  <- rep(NA_real_, length(terms))
    cl_p  <- rep(NA_real_, length(terms))
  }
  idx <- if (is.null(keep_terms)) seq_along(terms) else which(terms %in% keep_terms)
  lapply(idx, function(i) {
    list(
      term = terms[i],
      estimate = safe_num(sm[i, "Estimate"], 5),
      std_error = safe_num(sm[i, "Std. Error"], 5),
      t_value = safe_num(sm[i, "t value"], 4),
      p_value = safe_num(sm[i, "Pr(>|t|)"], 6),
      cluster_se = safe_num(cl_se[i], 5),
      cluster_t = safe_num(cl_t[i], 4),
      cluster_p = safe_num(cl_p[i], 6)
    )
  })
}

# 辅助：按学生分组的 5 折交叉验证（防止同一学生跨折泄露）
set.seed(2026)
uniq_students <- unique(as.character(df_main$student_id))
fold_assign <- sample(rep(1:5, length.out = length(uniq_students)))
names(fold_assign) <- uniq_students
df_main$cv_fold <- unname(fold_assign[as.character(df_main$student_id)])

cv_eval_lm <- function(formula_obj, data) {
  preds <- rep(NA_real_, nrow(data))
  y_name <- all.vars(formula_obj)[1]
  for (f in 1:5) {
    tr <- data[data$cv_fold != f, ]
    te <- data[data$cv_fold == f, ]
    fit <- lm(formula_obj, data = tr)
    # 防止某折中极少数 factor level 缺失
    preds[data$cv_fold == f] <- suppressWarnings(predict(fit, newdata = te))
  }
  ok <- is.finite(preds) & is.finite(data[[y_name]])
  err <- data[[y_name]][ok] - preds[ok]
  rmse <- sqrt(mean(err^2))
  mae  <- mean(abs(err))
  r2_cv <- 1 - sum(err^2) / sum((data[[y_name]][ok] - mean(data[[y_name]][ok]))^2)
  list(cv_rmse = safe_num(rmse, 4), cv_mae = safe_num(mae, 4), cv_r2 = safe_num(r2_cv, 4))
}

cv_eval_lmer <- function(formula_obj, data) {
  preds <- rep(NA_real_, nrow(data))
  y_name <- all.vars(formula_obj)[1]
  for (f in 1:5) {
    tr <- data[data$cv_fold != f, ]
    te <- data[data$cv_fold == f, ]
    fit <- suppressMessages(lme4::lmer(formula_obj, data = tr, REML = FALSE))
    preds[data$cv_fold == f] <- predict(fit, newdata = te, allow.new.levels = TRUE)
  }
  ok <- is.finite(preds) & is.finite(data[[y_name]])
  err <- data[[y_name]][ok] - preds[ok]
  rmse <- sqrt(mean(err^2))
  mae  <- mean(abs(err))
  r2_cv <- 1 - sum(err^2) / sum((data[[y_name]][ok] - mean(data[[y_name]][ok]))^2)
  list(cv_rmse = safe_num(rmse, 4), cv_mae = safe_num(mae, 4), cv_r2 = safe_num(r2_cv, 4))
}

# ------------------------------------------------------------------------------
# 1. PNAS 2025 原论文精准复现（Part 2 与 Part 3，完全案例 + 班级聚类标准误）
# ------------------------------------------------------------------------------
f_pnas_p2 <- Part2Tot ~ GPTBase + GPTTutor + gpa_prev_raw + teacher + Session + Grader + Year
f_pnas_p3 <- Part3Tot ~ GPTBase + GPTTutor + gpa_prev_raw + teacher + Session + Grader + Year

rep_p2 <- lm(f_pnas_p2, data = df_orig_cc)
rep_p3 <- lm(f_pnas_p3, data = df_orig_cc)

ctrl_p2_mean <- mean(df_orig_cc$Part2Tot[df_orig_cc$treatment_arm == "control"])
ctrl_p3_mean <- mean(df_orig_cc$Part3Tot[df_orig_cc$treatment_arm == "control"])

pnas_replication <- list(
  n_complete_case = nrow(df_orig_cc),
  control_part2_mean = safe_num(ctrl_p2_mean, 4),
  control_part3_mean = safe_num(ctrl_p3_mean, 4),
  part2_gptbase_rel_pct = round(100 * unname(coef(rep_p2)["GPTBase"]) / ctrl_p2_mean, 1),
  part2_gpttutor_rel_pct = round(100 * unname(coef(rep_p2)["GPTTutor"]) / ctrl_p2_mean, 1),
  part3_gptbase_rel_pct = round(100 * unname(coef(rep_p3)["GPTBase"]) / ctrl_p3_mean, 1),
  part3_gpttutor_rel_pct = round(100 * unname(coef(rep_p3)["GPTTutor"]) / ctrl_p3_mean, 1),
  part2_coefs = extract_lm_coefs(rep_p2, df_orig_cc$Class, c("(Intercept)", "GPTBase", "GPTTutor", "gpa_prev_raw")),
  part3_coefs = extract_lm_coefs(rep_p3, df_orig_cc$Class, c("(Intercept)", "GPTBase", "GPTTutor", "gpa_prev_raw")),
  part2_r2 = safe_num(summary(rep_p2)$r.squared, 4),
  part3_r2 = safe_num(summary(rep_p3)$r.squared, 4)
)

# ------------------------------------------------------------------------------
# 2. 主任务回归模型对比与优化体系（基于插补后完整主样本 n = 2898）
# ------------------------------------------------------------------------------

# Model R1: OLS 基准模型（复现原论文固定效应结构）
f_r1 <- Part3Tot ~ GPTBase + GPTTutor + gpa_prev_imp + teacher + Session + Grader + Year
m_r1 <- lm(f_r1, data = df_main)
cv_r1 <- cv_eval_lm(f_r1, df_main)

# Model R2: 全协变量扩展 OLS 模型（加入学习习惯与家庭特征，排除不同期采集的 chatgpt_use）
f_r2 <- Part3Tot ~ GPTBase + GPTTutor + gpa_prev_imp +
  female + education_parent + n_household_members + n_household_children +
  class_enjoyment + class_participation_likelihood +
  weekday_study_win + weekend_study_win + math_hw_completion +
  hw_help + private_tutorship + visit_training_center +
  teacher + Session + Grader + Year
m_r2 <- lm(f_r2, data = df_main)
cv_r2 <- cv_eval_lm(f_r2, df_main)

# Model R3: AIC 双向逐步回归优化模型（第 9 讲 step()）
m_r3 <- step(m_r2, direction = "both", trace = 0)
f_r3 <- formula(m_r3)
cv_r3 <- cv_eval_lm(f_r3, df_main)

# Model R4: 多项式非线性与交互效应回归模型（第 11 讲多项式 + 交互项）
# 检验 gpa_prev 是否存在二次非线性效应，以及 AI 分组与 GPA 的交互作用
f_r4 <- Part3Tot ~ (GPTBase + GPTTutor) * gpa_c + I(gpa_c^2) +
  female + education_parent + class_enjoyment + weekday_study_win +
  math_hw_completion + private_tutorship + teacher + Session + Grader + Year
m_r4 <- lm(f_r4, data = df_main)
cv_r4 <- cv_eval_lm(f_r4, df_main)

# 嵌套 F 检验：对比不含二次项/交互项的基准与 R4
m_r4_base <- lm(Part3Tot ~ GPTBase + GPTTutor + gpa_c +
  female + education_parent + class_enjoyment + weekday_study_win +
  math_hw_completion + private_tutorship + teacher + Session + Grader + Year, data = df_main)
nested_f_poly <- anova(m_r4_base, m_r4)

# Model R5: 线性混合效应模型 LMM（第 11 讲 lme4 / lmerTest）
# 严格遵循实验的教师内整群随机化设计（保留 teacher/Session/Year/Grader 固定效应），
# 同时对嵌套结构 (1|Class) 班级随机截距 + (1|student_id) 学生个体重复测量随机截距建模
f_r5 <- Part3Tot ~ GPTBase + GPTTutor + gpa_c + I(gpa_c^2) +
  female + education_parent + class_enjoyment + weekday_study_win +
  math_hw_completion + private_tutorship + teacher + Session + Year + Grader +
  (1 | Class) + (1 | student_id)
m_r5_reml <- suppressMessages(lmerTest::lmer(f_r5, data = df_main, REML = TRUE))
m_r5_ml   <- suppressMessages(lme4::lmer(f_r5, data = df_main, REML = FALSE))
cv_r5     <- cv_eval_lmer(f_r5, df_main)

# 计算 LMM 的方差分量、ICC 与 Nakagawa 近似边际/条件 R2
vc_df <- as.data.frame(lme4::VarCorr(m_r5_reml))
var_student <- vc_df$vcov[vc_df$grp == "student_id"]
var_class   <- vc_df$vcov[vc_df$grp == "Class"]
var_resid   <- vc_df$vcov[vc_df$grp == "Residual"]
var_total_rand <- var_student + var_class + var_resid
icc_student <- var_student / var_total_rand
icc_class   <- var_class / var_total_rand
icc_total   <- (var_student + var_class) / var_total_rand

# 固定效应预测方差（边际 R2）与含随机效应预测方差（条件 R2）
var_fixed <- var(as.numeric(predict(m_r5_reml, re.form = NA)))
r2_marginal    <- var_fixed / (var_fixed + var_total_rand)
r2_conditional <- (var_fixed + var_student + var_class) / (var_fixed + var_total_rand)

# 似然比检验（LMM vs 无随机效应 OLS，验证分层随机效应极其显著）
m_r5_no_re <- lm(Part3Tot ~ GPTBase + GPTTutor + gpa_c + I(gpa_c^2) +
  female + education_parent + class_enjoyment + weekday_study_win +
  math_hw_completion + private_tutorship + teacher + Session + Year + Grader, data = df_main)
lrt_re <- lmtest::lrtest(m_r5_no_re, m_r5_ml)

# 提取 LMM 固定效应系数表（Satterthwaite 自由度与 p 值）
sm_lmm <- summary(m_r5_reml)$coefficients
lmm_keep <- c("(Intercept)", "GPTBase", "GPTTutor", "gpa_c", "I(gpa_c^2)",
              "female", "education_parent", "class_enjoyment", "weekday_study_win",
              "math_hw_completion", "private_tutorship")
lmm_coefs <- lapply(intersect(lmm_keep, rownames(sm_lmm)), function(tn) {
  list(
    term = tn,
    estimate = safe_num(sm_lmm[tn, "Estimate"], 5),
    std_error = safe_num(sm_lmm[tn, "Std. Error"], 5),
    df = safe_num(sm_lmm[tn, "df"], 1),
    t_value = safe_num(sm_lmm[tn, "t value"], 4),
    p_value = safe_num(sm_lmm[tn, "Pr(>|t|)"], 6)
  )
})

# ------------------------------------------------------------------------------
# 3. 辅助回归模型：直接对“AI 拐杖落差 (crutch_gap = Part2 - Part3)”建模
# ------------------------------------------------------------------------------
m_crutch <- lm(crutch_gap ~ GPTBase + GPTTutor + gpa_c +
  female + education_parent + class_enjoyment + weekday_study_win +
  math_hw_completion + private_tutorship + Session + Year + Grader, data = df_main)
crutch_coefs <- extract_lm_coefs(
  m_crutch, df_main$Class,
  c("(Intercept)", "GPTBase", "GPTTutor", "gpa_c", "female", "class_enjoyment", "weekday_study_win", "math_hw_completion")
)

# ------------------------------------------------------------------------------
# 4. 模型汇总对比表
# ------------------------------------------------------------------------------
get_lm_metrics <- function(name, desc, m, cv) {
  sm <- summary(m)
  list(
    model_id = name,
    description = desc,
    n_obs = nobs(m),
    n_params = length(coef(m)),
    r_squared = safe_num(sm$r.squared, 4),
    adj_r_squared = safe_num(sm$adj.r.squared, 4),
    rse = safe_num(sm$sigma, 4),
    aic = safe_num(AIC(m), 2),
    bic = safe_num(BIC(m), 2),
    cv_rmse = cv$cv_rmse,
    cv_mae = cv$cv_mae,
    cv_r2 = cv$cv_r2
  )
}

model_comparison <- list(
  get_lm_metrics("R1: PNAS基准OLS", "复现原论文固定效应OLS(AI+GPA+教师/场次/阅卷/年级)", m_r1, cv_r1),
  get_lm_metrics("R2: 全协变量OLS", "纳入12个学生学习习惯与家庭背景特征", m_r2, cv_r2),
  get_lm_metrics("R3: AIC逐步回归OLS", "基于双向AIC准则自动筛选最优特征子集", m_r3, cv_r3),
  get_lm_metrics("R4: 多项式+交互OLS", "引入GPA二次非线性项与AI×GPA交互项", m_r4, cv_r4),
  list(
    model_id = "R5: 多层混合效应LMM",
    description = "含(1|Class)+(1|student_id)双层随机截距模型",
    n_obs = nobs(m_r5_ml),
    n_params = attr(logLik(m_r5_ml), "df"),
    r_squared = safe_num(r2_conditional, 4),
    adj_r_squared = safe_num(r2_marginal, 4), # 标注：边际R2(仅固定效应) vs 条件R2(含随机效应)
    rse = safe_num(sqrt(var_resid), 4),
    aic = safe_num(AIC(m_r5_ml), 2),
    bic = safe_num(BIC(m_r5_ml), 2),
    cv_rmse = cv_r5$cv_rmse,
    cv_mae = cv_r5$cv_mae,
    cv_r2 = cv_r5$cv_r2
  )
)

# ------------------------------------------------------------------------------
# 5. 回归诊断数据（基于 R3 AIC 优化模型，对应第 9 讲 4 大诊断图 + VIF + 异方差检验）
# ------------------------------------------------------------------------------
# 使用不含 teacher 因子共线性干扰的核心可解释模型计算 VIF（更直观展示自变量共线性）
m_vif_model <- lm(Part3Tot ~ GPTBase + GPTTutor + gpa_prev_imp + female + education_parent +
  n_household_members + class_enjoyment + class_participation_likelihood +
  weekday_study_win + weekend_study_win + math_hw_completion + hw_help +
  private_tutorship + visit_training_center, data = df_main)
vif_vals <- car::vif(m_vif_model)
vif_table <- lapply(names(vif_vals), function(vn) {
  list(variable = vn, vif = safe_num(vif_vals[vn], 3))
})

bp_test <- lmtest::bptest(m_r3)
diag_fit <- fitted(m_r3)
diag_res <- resid(m_r3)
diag_std_res <- rstandard(m_r3)
diag_hat <- hatvalues(m_r3)
diag_cook <- cooks.distance(m_r3)

# 为前端 Plotly 导出轻量化抽样诊断点（800点保留全部高 Cook 距离强影响点）
set.seed(2026)
top_cook_idx <- order(diag_cook, decreasing = TRUE)[1:30]
rest_idx <- setdiff(seq_along(diag_fit), top_cook_idx)
sample_idx <- sort(c(top_cook_idx, sample(rest_idx, min(770, length(rest_idx)))))

qq_obj <- qqnorm(diag_std_res[sample_idx], plot.it = FALSE)

diagnostics_payload <- list(
  bptest_stat = safe_num(bp_test$statistic, 4),
  bptest_p = safe_num(bp_test$p.value, 6),
  max_cook = safe_num(max(diag_cook, na.rm = TRUE), 5),
  n_cook_gt_4n = sum(diag_cook > 4 / nrow(df_main), na.rm = TRUE),
  vif_table = vif_table,
  points = list(
    fitted = round(as.numeric(diag_fit[sample_idx]), 4),
    residuals = round(as.numeric(diag_res[sample_idx]), 4),
    std_residuals = round(as.numeric(diag_std_res[sample_idx]), 4),
    sqrt_abs_std_res = round(sqrt(abs(as.numeric(diag_std_res[sample_idx]))), 4),
    leverage = round(as.numeric(diag_hat[sample_idx]), 5),
    cooks_d = round(as.numeric(diag_cook[sample_idx]), 5),
    qq_theoretical = round(as.numeric(qq_obj$x), 4),
    qq_sample = round(as.numeric(qq_obj$y), 4)
  )
)

# ------------------------------------------------------------------------------
# 6. 稳健性敏感性分析（剔除 5 个 non-complier 场次 & 纳入 Honors 重点班全样本）
# ------------------------------------------------------------------------------
df_comp <- df_main[df_main$is_non_complier == 0, ]
m_rob_comp <- lm(f_r1, data = df_comp)
m_rob_all  <- lm(Part3Tot ~ GPTBase + GPTTutor + gpa_prev_imp + Honors + teacher + Session + Grader + Year, data = df_all)

robustness_checks <- list(
  list(
    scenario = "基准主样本 (Honors=0, 插补后完整样本)",
    n = nrow(df_main),
    gptbase_coef = safe_num(coef(m_r1)["GPTBase"], 4),
    gptbase_cl_p = safe_num(lmtest::coeftest(m_r1, vcov. = sandwich::vcovCL(m_r1, ~Class))["GPTBase", 4], 5),
    gpttutor_coef = safe_num(coef(m_r1)["GPTTutor"], 4),
    gpttutor_cl_p = safe_num(lmtest::coeftest(m_r1, vcov. = sandwich::vcovCL(m_r1, ~Class))["GPTTutor", 4], 5)
  ),
  list(
    scenario = "剔除5个未合规实验场次 (Drop Non-compliers)",
    n = nrow(df_comp),
    gptbase_coef = safe_num(coef(m_rob_comp)["GPTBase"], 4),
    gptbase_cl_p = safe_num(lmtest::coeftest(m_rob_comp, vcov. = sandwich::vcovCL(m_rob_comp, ~Class))["GPTBase", 4], 5),
    gpttutor_coef = safe_num(coef(m_rob_comp)["GPTTutor"], 4),
    gpttutor_cl_p = safe_num(lmtest::coeftest(m_rob_comp, vcov. = sandwich::vcovCL(m_rob_comp, ~Class))["GPTTutor", 4], 5)
  ),
  list(
    scenario = "纳入重点班全样本 (Include Honors=1)",
    n = nrow(df_all),
    gptbase_coef = safe_num(coef(m_rob_all)["GPTBase"], 4),
    gptbase_cl_p = safe_num(lmtest::coeftest(m_rob_all, vcov. = sandwich::vcovCL(m_rob_all, ~Class))["GPTBase", 4], 5),
    gpttutor_coef = safe_num(coef(m_rob_all)["GPTTutor"], 4),
    gpttutor_cl_p = safe_num(lmtest::coeftest(m_rob_all, vcov. = sandwich::vcovCL(m_rob_all, ~Class))["GPTTutor", 4], 5)
  ),
  list(
    scenario = "多层混合效应模型 LMM (控制班级+学生个体随机效应)",
    n = nrow(df_main),
    gptbase_coef = safe_num(sm_lmm["GPTBase", "Estimate"], 4),
    gptbase_cl_p = safe_num(sm_lmm["GPTBase", "Pr(>|t|)"], 5),
    gpttutor_coef = safe_num(sm_lmm["GPTTutor", "Estimate"], 4),
    gpttutor_cl_p = safe_num(sm_lmm["GPTTutor", "Pr(>|t|)"], 5)
  )
)

# ------------------------------------------------------------------------------
# 7. 导出供 Python 原型“AI 教学护栏模拟器”实时调用的精确 R 回归预测模型参数
# 拟合时严格控制 teacher + Session + Grader 固定效应（防止教师混杂偏倚），
# 导出时将 teacher/Session/Grader 的样本加权平均效应折入“典型平均教学环境基准截距”，
# 保证模拟器预测严格忠实于 PNAS 因果效应，且能输出 95% 置信区间！
# ------------------------------------------------------------------------------
df_main$Year_num <- as.numeric(as.character(df_main$Year))
sim_f_p2 <- Part2Tot ~ GPTBase + GPTTutor + gpa_prev_imp + I(gpa_prev_imp^2) +
  GPTBase:gpa_prev_imp + GPTTutor:gpa_prev_imp +
  weekday_study_win + math_hw_completion + class_enjoyment +
  female + education_parent + private_tutorship + Year_num + teacher + Session + Grader
sim_f_p3 <- Part3Tot ~ GPTBase + GPTTutor + gpa_prev_imp + I(gpa_prev_imp^2) +
  GPTBase:gpa_prev_imp + GPTTutor:gpa_prev_imp +
  weekday_study_win + math_hw_completion + class_enjoyment +
  female + education_parent + private_tutorship + Year_num + teacher + Session + Grader

m_sim_p2 <- lm(sim_f_p2, data = df_main)
m_sim_p3 <- lm(sim_f_p3, data = df_main)

export_sim_model <- function(m, data_df) {
  cf <- coef(m)
  cf[is.na(cf)] <- 0
  mm <- model.matrix(m, data = data_df)
  keep_core <- c("(Intercept)", "GPTBase", "GPTTutor", "gpa_prev_imp", "I(gpa_prev_imp^2)",
                 "weekday_study_win", "math_hw_completion", "class_enjoyment",
                 "female", "education_parent", "private_tutorship", "Year_num",
                 "GPTBase:gpa_prev_imp", "GPTTutor:gpa_prev_imp")
  nuisance <- setdiff(names(cf), keep_core)
  nuisance_offset <- if (length(nuisance) > 0) {
    sum(colMeans(mm[, nuisance, drop = FALSE]) * cf[nuisance])
  } else 0
  core_coefs <- cf[keep_core]
  core_coefs["(Intercept)"] <- core_coefs["(Intercept)"] + nuisance_offset
  vc_full <- vcov(m)
  vc_full[is.na(vc_full)] <- 0
  vc_core <- vc_full[keep_core, keep_core, drop = FALSE]
  list(
    terms = keep_core,
    coefs = as.numeric(core_coefs),
    vcov = unname(as.matrix(vc_core)),
    rse = as.numeric(summary(m)$sigma),
    df_resid = as.integer(df.residual(m)),
    r_squared = safe_num(summary(m)$r.squared, 4)
  )
}

# 提取重点系数表（R3 AIC最优模型核心非固定效应项 & R4多项式交互项）
r3_core_terms <- intersect(
  c("(Intercept)", "GPTBase", "GPTTutor", "gpa_prev_imp", "female", "education_parent",
    "n_household_members", "n_household_children", "class_enjoyment",
    "class_participation_likelihood", "weekday_study_win", "weekend_study_win",
    "math_hw_completion", "hw_help", "private_tutorship", "visit_training_center"),
  names(coef(m_r3))
)
r4_core_terms <- c("(Intercept)", "GPTBase", "GPTTutor", "gpa_c", "I(gpa_c^2)",
                   "GPTBase:gpa_c", "GPTTutor:gpa_c", "female", "education_parent",
                   "class_enjoyment", "weekday_study_win", "math_hw_completion", "private_tutorship")

regression_payload <- list(
  pnas_replication = pnas_replication,
  model_comparison = model_comparison,
  r3_stepwise_selected_terms = r3_core_terms,
  r3_stepwise_coefs = extract_lm_coefs(m_r3, df_main$Class, r3_core_terms),
  r4_poly_inter_coefs = extract_lm_coefs(m_r4, df_main$Class, r4_core_terms),
  r4_nested_f_test = list(
    f_stat = safe_num(nested_f_poly$F[2], 4),
    df_diff = as.integer(nested_f_poly$Df[2]),
    p_value = safe_num(nested_f_poly$`Pr(>F)`[2], 6)
  ),
  r5_lmm_details = list(
    fixed_effects = lmm_coefs,
    var_student = safe_num(var_student, 5),
    var_class = safe_num(var_class, 5),
    var_resid = safe_num(var_resid, 5),
    icc_student_pct = round(100 * icc_student, 2),
    icc_class_pct = round(100 * icc_class, 2),
    icc_total_pct = round(100 * icc_total, 2),
    r2_marginal = safe_num(r2_marginal, 4),
    r2_conditional = safe_num(r2_conditional, 4),
    lrt_vs_ols_chi2 = safe_num(lrt_re$Chisq[2], 3),
    lrt_vs_ols_p = safe_num(lrt_re$`Pr(>Chisq)`[2], 8),
    gpa_center_mean = safe_num(mean(df_main$gpa_prev_imp), 5)
  ),
  crutch_gap_model = list(
    r_squared = safe_num(summary(m_crutch)$r.squared, 4),
    adj_r_squared = safe_num(summary(m_crutch)$adj.r.squared, 4),
    coefs = crutch_coefs
  ),
  diagnostics = diagnostics_payload,
  robustness_checks = robustness_checks,
  simulator_models = list(
    part2_model = export_sim_model(m_sim_p2, df_main),
    part3_model = export_sim_model(m_sim_p3, df_main)
  )
)

write_artifact_json(regression_payload, file.path(paths$art_dir, "03_regression_results.json"))
cat("=== [Step 03] Completed successfully ===\n")
