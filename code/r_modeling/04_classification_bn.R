# ==============================================================================
# 04_classification_bn.R
# 分类模型族（逻辑回归+OR+AIC优化+约登指数阈值、朴素贝叶斯、扩展随机森林基准）
# 与贝叶斯网络（bnlearn 爬山法结构学习、Bootstrap边强度与 cpquery 反事实推断）
# （对应第 10、12 讲）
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
  library(pROC)
  library(e1071)
  library(lmtest)
  library(randomForest)
  library(bnlearn)
})

cat("=== [Step 04] Running Classification Models & Bayesian Network ===\n")
df_main <- read.csv(file.path(paths$proc_dir, "clean_main.csv"), stringsAsFactors = FALSE)

df_main$teacher <- as.factor(df_main$teacher)
df_main$Grader  <- as.factor(df_main$Grader)
df_main$Session <- as.factor(df_main$Session)
df_main$Year    <- as.factor(df_main$Year)
df_main$Year_num <- as.numeric(as.character(df_main$Year))
df_main$high_risk_f <- factor(df_main$high_risk, levels = c(0, 1), labels = c("LowRisk", "HighRisk"))

# ------------------------------------------------------------------------------
# 1. 按学生分组划分 80% 训练集 / 20% 独立测试集（严防同一学生跨集信息泄露）
# ------------------------------------------------------------------------------
set.seed(2026)
uniq_stu <- unique(df_main$student_id)
train_stu <- sample(uniq_stu, size = round(0.8 * length(uniq_stu)))
df_train <- df_main[df_main$student_id %in% train_stu, ]
df_test  <- df_main[!(df_main$student_id %in% train_stu), ]

cat(sprintf("Split by student_id: train=%d obs (%d students), test=%d obs (%d students)\n",
            nrow(df_train), length(unique(df_train$student_id)),
            nrow(df_test), length(unique(df_test$student_id))))

# 辅助：计算二分类混淆矩阵与 6 大指标
calc_clf_metrics <- function(y_true, prob, threshold = 0.5) {
  pred <- as.integer(prob >= threshold)
  tp <- sum(pred == 1 & y_true == 1)
  tn <- sum(pred == 0 & y_true == 0)
  fp <- sum(pred == 1 & y_true == 0)
  fn <- sum(pred == 0 & y_true == 1)
  acc  <- (tp + tn) / length(y_true)
  rec  <- ifelse(tp + fn > 0, tp / (tp + fn), 0)  # Sensitivity / TPR
  prec <- ifelse(tp + fp > 0, tp / (tp + fp), 0)
  spec <- ifelse(tn + fp > 0, tn / (tn + fp), 0)  # Specificity / TNR
  fpr  <- 1 - spec
  f1   <- ifelse(prec + rec > 0, 2 * prec * rec / (prec + rec), 0)
  youden <- rec + spec - 1
  list(
    threshold = safe_num(threshold, 4),
    tp = as.integer(tp), tn = as.integer(tn),
    fp = as.integer(fp), fn = as.integer(fn),
    accuracy = safe_num(acc, 4),
    precision = safe_num(prec, 4),
    recall = safe_num(rec, 4),
    specificity = safe_num(spec, 4),
    fpr = safe_num(fpr, 4),
    f1 = safe_num(f1, 4),
    youden = safe_num(youden, 4)
  )
}

# 辅助：抽样 ROC 曲线点供 Plotly 绘制（均匀 80 个点）
extract_roc_curve <- function(roc_obj) {
  n_pts <- length(roc_obj$thresholds)
  idx <- unique(round(seq(1, n_pts, length.out = min(100, n_pts))))
  fpr <- 1 - roc_obj$specificities[idx]
  tpr <- roc_obj$sensitivities[idx]
  thr <- roc_obj$thresholds[idx]
  # 排序确保单调美观
  ord <- order(fpr, tpr)
  list(
    auc = safe_num(as.numeric(pROC::auc(roc_obj)), 4),
    auc_ci_low = safe_num(as.numeric(pROC::ci.auc(roc_obj))[1], 4),
    auc_ci_high = safe_num(as.numeric(pROC::ci.auc(roc_obj))[3], 4),
    fpr = round(fpr[ord], 4),
    tpr = round(tpr[ord], 4),
    thresholds = round(ifelse(is.finite(thr[ord]), thr[ord], -1), 4)
  )
}

# 辅助：生成阈值扫描表（0.10 到 0.90 每 0.02 步长，供原型系统实时拖动滑块！）
build_threshold_grid <- function(y_true, prob) {
  grid <- seq(0.10, 0.90, by = 0.02)
  lapply(grid, function(th) calc_clf_metrics(y_true, prob, th))
}

# ------------------------------------------------------------------------------
# 2. 视角 A（课前策略规划预警模型）：仅用先验画像 + 拟分配AI策略预测高危
# ------------------------------------------------------------------------------
# 为了 OR 业务解读直观，令 gpa_10pct = gpa_prev_imp * 10（即 GPA 每提高 0.1 / 10个百分点对应的 OR！）
df_train$gpa_10pct <- df_train$gpa_prev_imp * 10
df_test$gpa_10pct  <- df_test$gpa_prev_imp * 10
df_main$gpa_10pct  <- df_main$gpa_prev_imp * 10

# 严格遵循实验分层随机化设计，纳入 teacher + Grader + Year + Session 消除教师混杂偏倚
# 额外对比一个“未控制 teacher 的朴素 GLM”用于展示辛普森悖论/混杂偏倚修正！
f_glm_unadjusted <- high_risk ~ GPTBase + GPTTutor + gpa_10pct + Year + Session
m_glm_unadj_full <- glm(f_glm_unadjusted, data = df_main, family = binomial(link = "logit"))

f_glm_full <- high_risk ~ GPTBase + GPTTutor + gpa_10pct +
  female + education_parent + n_household_members + n_household_children +
  class_enjoyment + class_participation_likelihood +
  weekday_study_win + weekend_study_win + math_hw_completion +
  hw_help + private_tutorship + visit_training_center +
  teacher + Grader + Year + Session

# C1: 逻辑回归全模型（控制实验分层固定效应）
m_glm_full <- glm(f_glm_full, data = df_train, family = binomial(link = "logit"))
prob_glm_full <- suppressWarnings(predict(m_glm_full, newdata = df_test, type = "response"))
roc_glm_full  <- pROC::roc(df_test$high_risk, prob_glm_full, quiet = TRUE)

# C2: AIC 双向逐步优化逻辑回归（固定保留核心实验设计项 GPTBase+GPTTutor+teacher+Session+Grader+Year，筛选学生协变量）
f_glm_lower <- high_risk ~ GPTBase + GPTTutor + gpa_10pct + teacher + Grader + Year + Session
m_glm_step <- step(m_glm_full, scope = list(lower = f_glm_lower, upper = f_glm_full), direction = "both", trace = 0)
prob_glm_step_tr <- suppressWarnings(predict(m_glm_step, newdata = df_train, type = "response"))
prob_glm_step    <- suppressWarnings(predict(m_glm_step, newdata = df_test, type = "response"))
roc_glm_step_tr  <- pROC::roc(df_train$high_risk, prob_glm_step_tr, quiet = TRUE)
roc_glm_step     <- pROC::roc(df_test$high_risk, prob_glm_step, quiet = TRUE)

# 严格在训练集上寻找约登指数最优阈值，再应用到测试集（无数据泄露！）
best_coords <- pROC::coords(roc_glm_step_tr, "best", best.method = "youden", ret = c("threshold", "sensitivity", "specificity"))
opt_threshold <- as.numeric(best_coords$threshold[1])

# 似然比检验：空模型 vs C2 逐步优化模型
m_glm_null <- glm(high_risk ~ 1, data = df_train, family = binomial(link = "logit"))
lrt_glm <- lmtest::lrtest(m_glm_null, m_glm_step)

# C2b: 课中实时预警扩展模型（加入 Part2Tot 练习分与自评认知）
df_tr_in <- df_train[!is.na(df_train$perceived_learning) & !is.na(df_train$perceived_performance), ]
df_te_in <- df_test[!is.na(df_test$perceived_learning) & !is.na(df_test$perceived_performance), ]
f_glm_inclass <- high_risk ~ GPTBase + GPTTutor + gpa_10pct + Part2Tot +
  perceived_learning + perceived_performance +
  weekday_study_win + math_hw_completion + class_enjoyment +
  female + education_parent + teacher + Grader + Year + Session
m_glm_inclass <- glm(f_glm_inclass, data = df_tr_in, family = binomial(link = "logit"))
prob_glm_inclass <- suppressWarnings(predict(m_glm_inclass, newdata = df_te_in, type = "response"))
roc_glm_inclass  <- pROC::roc(df_te_in$high_risk, prob_glm_inclass, quiet = TRUE)

# 提取逻辑回归 OR 优势比表（仅展示核心解释变量，隐藏冗长的 teacher/Grader 哑变量以聚焦业务解读）
extract_glm_or <- function(model, hide_fe = TRUE) {
  sm <- summary(model)$coefficients
  ci <- suppressMessages(confint.default(model))
  terms <- rownames(sm)
  if (hide_fe) {
    keep <- !grepl("^(teacher|Grader)", terms)
    terms <- terms[keep]
    sm <- sm[keep, , drop = FALSE]
    ci <- ci[keep, , drop = FALSE]
  }
  lapply(seq_along(terms), function(i) {
    est <- sm[i, "Estimate"]
    list(
      term = terms[i],
      estimate = safe_num(est, 4),
      std_error = safe_num(sm[i, "Std. Error"], 4),
      z_value = safe_num(sm[i, "z value"], 4),
      p_value = safe_num(sm[i, "Pr(>|z|)"], 6),
      odds_ratio = safe_num(exp(est), 4),
      or_ci_low = safe_num(exp(ci[i, 1]), 4),
      or_ci_high = safe_num(exp(ci[i, 2]), 4)
    )
  })
}

# 在全主样本上重新拟合最终优化公式，用于参数定量解读（最充分利用 2898 样本）
m_glm_step_fullsample <- glm(formula(m_glm_step), data = df_main, family = binomial(link = "logit"))

# 辛普森悖论/混杂偏倚对比记录（未控教师 vs 控制教师+阅卷固定效应）
confounding_demo <- list(
  unadjusted_gptbase_or = safe_num(exp(coef(m_glm_unadj_full)["GPTBase"]), 4),
  unadjusted_gptbase_p  = safe_num(summary(m_glm_unadj_full)$coefficients["GPTBase", 4], 5),
  adjusted_gptbase_or   = safe_num(exp(coef(m_glm_step_fullsample)["GPTBase"]), 4),
  adjusted_gptbase_p    = safe_num(summary(m_glm_step_fullsample)$coefficients["GPTBase", 4], 5),
  adjusted_gpttutor_or  = safe_num(exp(coef(m_glm_step_fullsample)["GPTTutor"]), 4),
  adjusted_gpttutor_p   = safe_num(summary(m_glm_step_fullsample)$coefficients["GPTTutor", 4], 5)
)

# 原型“AI教学护栏模拟器”专用洁净逻辑回归（拟合时控制 teacher/Session/Grader，导出时折入平均教学环境截距）
f_sim_clf <- high_risk ~ GPTBase + GPTTutor + gpa_prev_imp +
  GPTBase:gpa_prev_imp + GPTTutor:gpa_prev_imp +
  weekday_study_win + math_hw_completion + class_enjoyment +
  female + education_parent + private_tutorship + Year_num + teacher + Session + Grader
m_sim_clf <- glm(f_sim_clf, data = df_main, family = binomial(link = "logit"))

export_sim_clf <- function(m, data_df, opt_th) {
  cf <- coef(m)
  cf[is.na(cf)] <- 0
  mm <- model.matrix(m, data = data_df)
  keep_core <- c("(Intercept)", "GPTBase", "GPTTutor", "gpa_prev_imp",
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
    opt_threshold = safe_num(opt_th, 4)
  )
}

# ------------------------------------------------------------------------------
# 3. C3: 朴素贝叶斯分类器（第 12 讲 e1071::naiveBayes + 拉普拉斯平滑调优）
# ------------------------------------------------------------------------------
nb_features <- c("treatment_arm", "gpa_10pct", "female", "education_parent",
                 "class_enjoyment", "weekday_study_win", "math_hw_completion",
                 "private_tutorship", "Year", "Session")
df_tr_nb <- df_train[, c("high_risk_f", nb_features)]
df_te_nb <- df_test[, c("high_risk_f", nb_features)]
df_tr_nb$treatment_arm <- as.factor(df_tr_nb$treatment_arm)
df_te_nb$treatment_arm <- factor(df_te_nb$treatment_arm, levels = levels(df_tr_nb$treatment_arm))

nb_tuning <- list()
for (i in seq_along(c(0, 1, 2))) {
  lp <- c(0, 1, 2)[i]
  m_nb_i <- e1071::naiveBayes(high_risk_f ~ ., data = df_tr_nb, laplace = lp)
  pr_nb_i <- predict(m_nb_i, newdata = df_te_nb, type = "raw")[, "HighRisk"]
  roc_nb_i <- pROC::roc(df_test$high_risk, pr_nb_i, quiet = TRUE)
  met_nb_i <- calc_clf_metrics(df_test$high_risk, pr_nb_i, 0.5)
  nb_tuning[[i]] <- list(
    laplace = lp,
    auc = safe_num(as.numeric(pROC::auc(roc_nb_i)), 4),
    accuracy = met_nb_i$accuracy,
    f1 = met_nb_i$f1,
    recall = met_nb_i$recall
  )
}

m_nb_best <- e1071::naiveBayes(high_risk_f ~ ., data = df_tr_nb, laplace = 1)
prob_nb <- predict(m_nb_best, newdata = df_te_nb, type = "raw")[, "HighRisk"]
roc_nb  <- pROC::roc(df_test$high_risk, prob_nb, quiet = TRUE)

# ------------------------------------------------------------------------------
# 4. C4: 扩展对比基准 — 随机森林（回应项目说明“扩展模型须以课程模型为对比基准”）
# ------------------------------------------------------------------------------
set.seed(2026)
rf_features <- c("GPTBase", "GPTTutor", "gpa_10pct", "female", "education_parent",
                 "n_household_members", "class_enjoyment", "class_participation_likelihood",
                 "weekday_study_win", "weekend_study_win", "math_hw_completion",
                 "hw_help", "private_tutorship", "visit_training_center", "Year", "Session")
m_rf <- randomForest::randomForest(
  x = df_train[, rf_features],
  y = df_train$high_risk_f,
  ntree = 300,
  importance = TRUE
)
prob_rf <- predict(m_rf, newdata = df_test[, rf_features], type = "prob")[, "HighRisk"]
roc_rf  <- pROC::roc(df_test$high_risk, prob_rf, quiet = TRUE)

rf_imp_mat <- randomForest::importance(m_rf)
rf_imp_df <- data.frame(
  variable = rownames(rf_imp_mat),
  mean_decrease_acc = round(rf_imp_mat[, "MeanDecreaseAccuracy"], 3),
  mean_decrease_gini = round(rf_imp_mat[, "MeanDecreaseGini"], 3),
  stringsAsFactors = FALSE
)
rf_imp_df <- rf_imp_df[order(-rf_imp_df$mean_decrease_gini), ]

# 分类模型总对比表
clf_comparison <- list(
  c(list(
      model_id = "C1: 全变量逻辑回归 (GLM)",
      category = "课程核心模型",
      auc = safe_num(as.numeric(pROC::auc(roc_glm_full)), 4),
      aic = safe_num(AIC(m_glm_full), 2)
    ), calc_clf_metrics(df_test$high_risk, prob_glm_full, 0.5)),
  c(list(
      model_id = "C2a: AIC逐步逻辑回归 (默认阈值0.50)",
      category = "课程核心模型(优化)",
      auc = safe_num(as.numeric(pROC::auc(roc_glm_step)), 4),
      aic = safe_num(AIC(m_glm_step), 2)
    ), calc_clf_metrics(df_test$high_risk, prob_glm_step, 0.5)),
  c(list(
      model_id = sprintf("C2b: AIC逐步逻辑回归 (约登阈值%.2f)", opt_threshold),
      category = "课程核心模型(阈值优化)",
      auc = safe_num(as.numeric(pROC::auc(roc_glm_step)), 4),
      aic = safe_num(AIC(m_glm_step), 2)
    ), calc_clf_metrics(df_test$high_risk, prob_glm_step, opt_threshold)),
  c(list(
      model_id = "C3: 朴素贝叶斯 (Laplace=1)",
      category = "课程核心模型",
      auc = safe_num(as.numeric(pROC::auc(roc_nb)), 4),
      aic = NA_real_
    ), calc_clf_metrics(df_test$high_risk, prob_nb, 0.5)),
  c(list(
      model_id = "C4: 随机森林 (扩展对比基准)",
      category = "扩展对比模型",
      auc = safe_num(as.numeric(pROC::auc(roc_rf)), 4),
      aic = NA_real_
    ), calc_clf_metrics(df_test$high_risk, prob_rf, 0.5)),
  c(list(
      model_id = "C5: 课中实时预警GLM (+练习分与自评)",
      category = "场景拓展模型",
      auc = safe_num(as.numeric(pROC::auc(roc_glm_inclass)), 4),
      aic = safe_num(AIC(m_glm_inclass), 2)
    ), calc_clf_metrics(df_te_in$high_risk, prob_glm_inclass, 0.5))
)

# ------------------------------------------------------------------------------
# 5. 贝叶斯网络结构学习与反事实推断（第 12 讲 bnlearn::hc + boot.strength + cpquery）
# ------------------------------------------------------------------------------
bn_df <- df_main[!is.na(df_main$perceived_performance), ]
bn_data <- data.frame(
  GPA_Level = factor(
    ifelse(bn_df$gpa_prev_imp < 0.7828, "Low",
    ifelse(bn_df$gpa_prev_imp < 0.8886, "Mid", "High")),
    levels = c("Low", "Mid", "High")
  ),
  Study_Habit = factor(
    ifelse(bn_df$math_hw_completion >= 3 & bn_df$weekday_study_win >= 2, "Strong", "Weak"),
    levels = c("Weak", "Strong")
  ),
  Parent_Edu = factor(
    ifelse(bn_df$education_parent >= 7, "CollegePlus", "BelowCollege"),
    levels = c("BelowCollege", "CollegePlus")
  ),
  AI_Arm = factor(
    ifelse(bn_df$treatment_arm == "control", "Control",
    ifelse(bn_df$treatment_arm == "vanilla", "GPT_Base", "GPT_Tutor")),
    levels = c("Control", "GPT_Base", "GPT_Tutor")
  ),
  Practice_Perf = factor(
    ifelse(bn_df$Part2Tot < 0.35, "Low",
    ifelse(bn_df$Part2Tot < 0.70, "Mid", "High")),
    levels = c("Low", "Mid", "High")
  ),
  Self_Confidence = factor(
    ifelse(bn_df$perceived_performance >= 4, "HighConf", "NormalOrLow"),
    levels = c("NormalOrLow", "HighConf")
  ),
  Exam_Risk = factor(
    ifelse(bn_df$high_risk == 1, "HighRisk", "LowRisk"),
    levels = c("LowRisk", "HighRisk")
  )
)

# 按时间因果顺序构造黑名单（未来结果不能指向过去基线，且 AI_Arm 为随机分配不被学生基线决定）
baseline_nodes <- c("GPA_Level", "Study_Habit", "Parent_Edu")
treatment_node <- c("AI_Arm")
mid_nodes      <- c("Practice_Perf", "Self_Confidence")
outcome_node   <- c("Exam_Risk")

bl_pairs <- list()
add_bl <- function(from_vec, to_vec) {
  for (u in from_vec) for (v in to_vec) if (u != v) bl_pairs[[length(bl_pairs) + 1]] <<- c(u, v)
}
# 1. 任何节点不能指向随机分配的 AI_Arm（RCT 实验外生性）
add_bl(c(baseline_nodes, mid_nodes, outcome_node), treatment_node)
# 2. 中间过程与结果不能指向基线特征
add_bl(c(treatment_node, mid_nodes, outcome_node), baseline_nodes)
# 3. 最终考试风险不能指向课中练习表现
add_bl(outcome_node, mid_nodes)
blacklist_mat <- do.call(rbind, bl_pairs)
colnames(blacklist_mat) <- c("from", "to")

# 爬山法 hc() + BIC 准则学习 DAG 结构（严格贴合第 12 讲！）
bn_dag <- bnlearn::hc(bn_data, score = "bic", blacklist = blacklist_mat)
# 额外确保 AI_Arm -> Exam_Risk 的直接因果检验通道（若 BIC 未自动连边则记录纯 hc 边，并另算 bootstrap 强度）
set.seed(2026)
bn_boot <- bnlearn::boot.strength(bn_data, R = 200, algorithm = "hc",
                                  algorithm.args = list(score = "bic", blacklist = blacklist_mat))

# 拟合贝叶斯参数（带拉普拉斯/Dirichlet 先验 iss = 10 防止零概率）
bn_fit <- bnlearn::bn.fit(bn_dag, data = bn_data, method = "bayes", iss = 10)

# 若 hc 学出的纯 BIC 图中 AI_Arm 与 Exam_Risk 是通过 Practice_Perf 间接相连或直连，均如实记录
dag_arcs <- as.data.frame(bnlearn::arcs(bn_dag), stringsAsFactors = FALSE)
dag_edges_list <- lapply(seq_len(nrow(dag_arcs)), function(i) {
  u <- dag_arcs$from[i]; v <- dag_arcs$to[i]
  st <- bn_boot$strength[bn_boot$from == u & bn_boot$to == v]
  dr <- bn_boot$direction[bn_boot$from == u & bn_boot$to == v]
  list(
    from = u,
    to = v,
    strength = safe_num(ifelse(length(st) > 0, st[1], 1), 3),
    direction = safe_num(ifelse(length(dr) > 0, dr[1], 1), 3)
  )
})

# 同时构造“包含 AI_Arm -> Exam_Risk 直接因果边”的领域混合贝叶斯网络用于精准反事实推断
bn_dag_cf <- bn_dag
if (!any(dag_arcs$from == "AI_Arm" & dag_arcs$to == "Exam_Risk")) {
  bn_dag_cf <- bnlearn::set.arc(bn_dag_cf, from = "AI_Arm", to = "Exam_Risk")
}
bn_fit_cf <- bnlearn::bn.fit(bn_dag_cf, data = bn_data, method = "bayes", iss = 10)
cf_arcs <- as.data.frame(bnlearn::arcs(bn_dag_cf), stringsAsFactors = FALSE)
cf_edges_list <- lapply(seq_len(nrow(cf_arcs)), function(i) {
  u <- cf_arcs$from[i]; v <- cf_arcs$to[i]
  st <- bn_boot$strength[bn_boot$from == u & bn_boot$to == v]
  is_prior <- !any(dag_arcs$from == u & dag_arcs$to == v)
  list(
    from = u,
    to = v,
    strength = safe_num(ifelse(length(st) > 0, st[1], 0), 3),
    source = ifelse(is_prior, "实验因果先验边", "BIC爬山法学习边")
  )
})

# 辅助：用 bnlearn::cpquery 执行大样本逻辑采样推断（n = 50000，复现第 12 讲 cpquery）
run_cpq <- function(fit_obj, ev_list) {
  set.seed(2026)
  bnlearn::cpquery(fit_obj, event = (Exam_Risk == "HighRisk"),
                   evidence = ev_list, method = "lw", n = 50000)
}

# 典型反事实情景推理表（直接展示于原型系统和报告）
cf_scenarios <- list(
  list(
    scenario = "低基础学生 + 弱学习习惯：无AI对照组 (Control)",
    evidence = list(GPA_Level = "Low", Study_Habit = "Weak", AI_Arm = "Control"),
    high_risk_prob = safe_num(run_cpq(bn_fit_cf, list(GPA_Level = "Low", Study_Habit = "Weak", AI_Arm = "Control")), 4)
  ),
  list(
    scenario = "低基础学生 + 弱学习习惯：无护栏 GPT Base",
    evidence = list(GPA_Level = "Low", Study_Habit = "Weak", AI_Arm = "GPT_Base"),
    high_risk_prob = safe_num(run_cpq(bn_fit_cf, list(GPA_Level = "Low", Study_Habit = "Weak", AI_Arm = "GPT_Base")), 4)
  ),
  list(
    scenario = "低基础学生 + 弱学习习惯：带护栏 GPT Tutor",
    evidence = list(GPA_Level = "Low", Study_Habit = "Weak", AI_Arm = "GPT_Tutor"),
    high_risk_prob = safe_num(run_cpq(bn_fit_cf, list(GPA_Level = "Low", Study_Habit = "Weak", AI_Arm = "GPT_Tutor")), 4)
  ),
  list(
    scenario = "中基础学生 + 练习拿高分：无护栏 GPT Base (隐性依赖预警)",
    evidence = list(GPA_Level = "Mid", AI_Arm = "GPT_Base", Practice_Perf = "High"),
    high_risk_prob = safe_num(run_cpq(bn_fit_cf, list(GPA_Level = "Mid", AI_Arm = "GPT_Base", Practice_Perf = "High")), 4)
  ),
  list(
    scenario = "中基础学生 + 练习拿高分：带护栏 GPT Tutor",
    evidence = list(GPA_Level = "Mid", AI_Arm = "GPT_Tutor", Practice_Perf = "High"),
    high_risk_prob = safe_num(run_cpq(bn_fit_cf, list(GPA_Level = "Mid", AI_Arm = "GPT_Tutor", Practice_Perf = "High")), 4)
  ),
  list(
    scenario = "中基础学生 + 练习拿高分：无AI对照组 (Control)",
    evidence = list(GPA_Level = "Mid", AI_Arm = "Control", Practice_Perf = "High"),
    high_risk_prob = safe_num(run_cpq(bn_fit_cf, list(GPA_Level = "Mid", AI_Arm = "Control", Practice_Perf = "High")), 4)
  ),
  list(
    scenario = "高基础学生 + 强学习习惯：无护栏 GPT Base",
    evidence = list(GPA_Level = "High", Study_Habit = "Strong", AI_Arm = "GPT_Base"),
    high_risk_prob = safe_num(run_cpq(bn_fit_cf, list(GPA_Level = "High", Study_Habit = "Strong", AI_Arm = "GPT_Base")), 4)
  ),
  list(
    scenario = "高基础学生 + 强学习习惯：带护栏 GPT Tutor",
    evidence = list(GPA_Level = "High", Study_Habit = "Strong", AI_Arm = "GPT_Tutor"),
    high_risk_prob = safe_num(run_cpq(bn_fit_cf, list(GPA_Level = "High", Study_Habit = "Strong", AI_Arm = "GPT_Tutor")), 4)
  )
)

# 预计算完整交互式贝叶斯网络查询查找表（3 GPA × 2 Study × 3 AI_Arm × 4 Practice(含Any) = 72 组合）
bn_lookup <- list()
idx <- 1
for (g in c("Low", "Mid", "High")) {
  for (sh in c("Weak", "Strong")) {
    for (arm in c("Control", "GPT_Base", "GPT_Tutor")) {
      for (pp in c("Any", "Low", "Mid", "High")) {
        ev <- list(GPA_Level = g, Study_Habit = sh, AI_Arm = arm)
        if (pp != "Any") ev$Practice_Perf <- pp
        p_hr <- run_cpq(bn_fit_cf, ev)
        bn_lookup[[idx]] <- list(
          GPA_Level = g,
          Study_Habit = sh,
          AI_Arm = arm,
          Practice_Perf = pp,
          high_risk_prob = safe_num(p_hr, 4)
        )
        idx <- idx + 1
      }
    }
  }
}

# 导出分类与贝叶斯网络总结果 JSON
clf_bn_payload <- list(
  split_info = list(
    train_obs = nrow(df_train),
    test_obs = nrow(df_test),
    train_students = length(unique(df_train$student_id)),
    test_students = length(unique(df_test$student_id)),
    test_high_risk_rate = round(100 * mean(df_test$high_risk), 2),
    youden_opt_threshold = safe_num(opt_threshold, 4)
  ),
  model_comparison = clf_comparison,
  glm_lrt_vs_null = list(
    chi2 = safe_num(lrt_glm$Chisq[2], 3),
    df = as.integer(lrt_glm$Df[2]),
    p_value = safe_num(lrt_glm$`Pr(>Chisq)`[2], 8),
    null_deviance = safe_num(m_glm_step$null.deviance, 2),
    resid_deviance = safe_num(m_glm_step$deviance, 2),
    mcfadden_r2 = safe_num(1 - m_glm_step$deviance / m_glm_step$null.deviance, 4)
  ),
  glm_or_table_fullsample = extract_glm_or(m_glm_step_fullsample),
  glm_or_table_inclass = extract_glm_or(m_glm_inclass),
  confounding_demo = confounding_demo,
  nb_laplace_tuning = nb_tuning,
  rf_importance = rf_imp_df,
  roc_curves = list(
    glm_full = extract_roc_curve(roc_glm_full),
    glm_step = extract_roc_curve(roc_glm_step),
    naive_bayes = extract_roc_curve(roc_nb),
    random_forest = extract_roc_curve(roc_rf),
    glm_inclass = extract_roc_curve(roc_glm_inclass)
  ),
  threshold_grid_glm_step = build_threshold_grid(df_test$high_risk, prob_glm_step),
  simulator_clf_model = export_sim_clf(m_sim_clf, df_main, opt_threshold),
  bayesian_network = list(
    n_obs = nrow(bn_data),
    nodes = names(bn_data),
    bic_score_hc = safe_num(bnlearn::score(bn_dag, data = bn_data, type = "bic"), 2),
    bic_score_cf = safe_num(bnlearn::score(bn_dag_cf, data = bn_data, type = "bic"), 2),
    hc_edges = dag_edges_list,
    hybrid_edges = cf_edges_list,
    counterfactual_scenarios = cf_scenarios,
    interactive_lookup = bn_lookup
  )
)

write_artifact_json(clf_bn_payload, file.path(paths$art_dir, "04_classification_bn.json"))
cat("=== [Step 04] Completed successfully ===\n")
