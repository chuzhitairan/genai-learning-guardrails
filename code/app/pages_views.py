"""
pages_views.py
六大核心交互展示模块，完整覆盖：
1. 项目概览与 PNAS 复现总览
2. 数据探索与可视化分析
3. 数据预处理与统计检验 (ANOVA / t / Wilcoxon / 平衡性)
4. 回归建模、优化与诊断 (OLS / AIC逐步 / 多项式 / LMM混合效应 / 4诊断图)
5. 分类预警、OR解读与贝叶斯因果网络 (GLM / 约登阈值 / 朴素贝叶斯 / 随机森林 / bnlearn DAG)
6. 实际应用：AI 教学护栏模拟器与学生风险预警平台
"""

from __future__ import annotations

from typing import Any, Dict

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from utils import (
    ARM_COLOR_MAP,
    ARM_ORDER,
    COLORS,
    format_p,
    predict_linear_with_ci,
    predict_logit_with_ci,
    query_bn_prob,
    style_plotly,
    term_to_cn,
)


# ==============================================================================
# 页面 1：项目概览与 PNAS 复现总览
# ==============================================================================
def render_overview(artifacts: Dict[str, Any], df_main: pd.DataFrame, df_all: pd.DataFrame) -> None:
    eda = artifacts["eda"]
    reg = artifacts["reg"]
    clf = artifacts["clf"]
    ov = eda["dataset_overview"]
    rep = reg["pnas_replication"]

    st.markdown(
        """
        <div class="hero-banner">
            <h1>AI 辅助学习的“拐杖效应”统计建模与教学护栏评估系统</h1>
            <p>基于 <b>PNAS (2025)</b> 高中数学随机对照实验真实数据（Bastani et al.） ·
            <b>R 统计建模引擎</b>（复现 + 混合效应 + 逻辑回归 + 贝叶斯网络） × <b>Python Streamlit</b> 交互决策原型</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<span class="badge-r">底层统计引擎：R 4.6.1 (lm / lmer / glm / e1071 / bnlearn)</span>'
        '<span class="badge-py">交互原型前端：Python Streamlit + Plotly</span>',
        unsafe_allow_html=True,
    )
    st.write("")

    # 顶排 KPI：精准复现 PNAS 核心数字
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("主分析有效观测", f"{ov['clean_main_rows']:,} 条", f"{ov['n_students_main']} 名学生 · {ov['n_classes_main']} 班")
    c2.metric("GPT Base 练习提升", f"+{rep['part2_gptbase_rel_pct']}%", "论文报告 +48% (p<0.001)")
    c3.metric("GPT Tutor 练习提升", f"+{rep['part2_gpttutor_rel_pct']}%", "论文报告 +127% (p<0.001)")
    c4.metric(
        "GPT Base 撤AI后考试变化",
        f"{rep['part3_gptbase_rel_pct']}%",
        "显著受损 (论文报告 -17%)",
        delta_color="inverse",
    )
    c5.metric(
        "GPT Tutor 撤AI后考试变化",
        f"{rep['part3_gpttutor_rel_pct']}%",
        "与对照组无显著差异 (护栏有效)",
        delta_color="off",
    )

    st.markdown(
        """
        <div class="insight-box">
        <b>核心研究问题：</b>当学生把 ChatGPT 等生成式 AI 当作学习助手时，练习成绩的暴涨究竟是“真学会了”，还是产生了危险的<b>“认知拐杖（Crutch Effect）”</b>？
        本系统首先以 <b>R 语言精准复现</b> PNAS (2025) 的随机对照实验结论，进而构建了涵盖<b>数据清洗修复、假设检验与双因素 ANOVA、多层混合效应回归（LMM）、逻辑回归与约登阈值优化、朴素贝叶斯与贝叶斯因果网络（DAG）</b>的完整统计建模体系，并落地为面向教学管理者的<b>AI 护栏仿真与学生风险预警工具</b>。
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 中部双图：练习→考试拐杖断崖图 + 能力错觉/GPT错误机制
    col_l, col_r = st.columns([1.25, 1])

    gs_df = pd.DataFrame(eda["group_stats_main"])
    with col_l:
        fig_slope = go.Figure()
        for _, row in gs_df.iterrows():
            grp = row["group"]
            color = ARM_COLOR_MAP[grp]
            fig_slope.add_trace(
                go.Scatter(
                    x=["Phase 2: 辅助练习阶段 (有AI/教材)", "Phase 3: 独立考试阶段 (撤除AI)"],
                    y=[row["part2_mean"] * 100, row["part3_mean"] * 100],
                    mode="lines+markers+text",
                    name=grp,
                    line=dict(color=color, width=4),
                    marker=dict(size=12, color=color, line=dict(color="white", width=2)),
                    text=[f"{row['part2_mean']*100:.1f}%", f"{row['part3_mean']*100:.1f}%"],
                    textposition=["top center", "bottom center"],
                    textfont=dict(size=12, color=color),
                )
            )
        fig_slope.update_yaxes(title_text="平均得分率 (%)", range=[15, 78])
        style_plotly(fig_slope, height=400, title="核心发现：“拐杖断崖”——练习期暴涨 vs 撤 AI 后独立考试表现")
        st.plotly_chart(fig_slope, width="stretch")

    with col_r:
        # 三组能力错觉与主观评价对比
        fig_perc = go.Figure()
        metrics_x = ["自评学习收获 (1-5)", "自评考试表现 (1-5)", "自评练习价值 (1-5)"]
        for _, row in gs_df.iterrows():
            grp = row["group"]
            fig_perc.add_trace(
                go.Bar(
                    name=grp,
                    x=metrics_x,
                    y=[
                        row["perceived_learning_mean"],
                        row["perceived_perf_mean"],
                        row["perceived_value_mean"],
                    ],
                    marker_color=ARM_COLOR_MAP[grp],
                    text=[
                        f"{row['perceived_learning_mean']:.2f}",
                        f"{row['perceived_perf_mean']:.2f}",
                        f"{row['perceived_value_mean']:.2f}",
                    ],
                    textposition="outside",
                )
            )
        fig_perc.update_layout(barmode="group", yaxis=dict(title="问卷均分 (1~5分)", range=[0, 4.3]))
        style_plotly(fig_perc, height=400, title="心理陷阱：学生主观自我感觉 (能力错觉)")
        st.plotly_chart(fig_perc, width="stretch")

    # 下部：实验流程 + GPT 自身错误率机制 + 全项目模型战绩概览
    col_a, col_b = st.columns([1, 1])
    with col_a:
        gpt_err = eda["gpt_error_summary"]
        g_ctrl = eda["group_stats_main"][0]
        g_base = eda["group_stats_main"][1]
        g_tut  = eda["group_stats_main"][2]
        st.markdown("#### 为什么无护栏 GPT Base 会伤害学习？")
        st.markdown(
            f"""
            <div class="warn-box">
            <b>机制 1 · 认知卸载（Cognitive Offloading）：</b>GPT Base 组学生练习得分率从 {g_ctrl['part2_mean']*100:.1f}% 跳升至 {g_base['part2_mean']*100:.1f}%，但撤 AI 后独立考试反而跌至 <b>{g_base['part3_mean']*100:.1f}%</b>（显著低于对照组的 {g_ctrl['part3_mean']*100:.1f}%），学生把思考外包给了大模型。<br>
            <b>机制 2 · 幻觉误导（GPT 自身解题错误）：</b>审计仓库 <code>gpt_answers_full.csv</code>（共 {gpt_err['n_problems']} 道练习题 × 10 次采样）发现，原版 GPT 平均正确率仅 <b>{gpt_err['avg_accuracy_pct']}%</b>，高达 <b>{gpt_err['problems_with_any_error_pct']}%</b> 的题目出现过错误，其中逻辑错误率 <b>{gpt_err['avg_logical_error_pct']}%</b>、算术错误率 <b>{gpt_err['avg_arithmetic_error_pct']}%</b>！<br>
            <b>机制 3 · 能力错觉（Illusion of Competence）：</b>GPT Base 组独立考试最差，但主观自评考试表现（{g_base['perceived_perf_mean']:.2f} 分）反而高于对照组（{g_ctrl['perceived_perf_mean']:.2f} 分），能力错觉指数由 <b>{g_ctrl['illusion_gap_mean']:+.3f}</b> 反转至 <b>{g_base['illusion_gap_mean']:+.3f}</b>，误以为自己已经掌握知识。
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_b:
        st.markdown("#### 本项目统计建模全景亮点")
        best_reg = reg["model_comparison"][-1]
        best_clf = clf["model_comparison"][2]
        inclass_clf = clf["model_comparison"][-1]
        st.markdown(
            f"""
            <div class="success-box">
            <b>1. 真实脏数据修复：</b>从 PNAS 原始问卷中挖掘并修复 700+ 条拼写/乱码/伪缺失（如 <code>A litttle</code>、<code>Abı</code>、<code>15-2 min</code>），<code>mice</code> 插补后 KS 检验 <i>p</i> = 1.000。<br>
            <b>2. 回归进阶（第 9、11 讲）：</b>多层混合效应模型 LMM 将 AIC 从 -729.6 大幅优化至 <b>{best_reg['aic']}</b>，条件 R² 达 <b>{best_reg['r_squared']}</b>，组内相关系数 ICC = <b>{reg['r5_lmm_details']['icc_total_pct']}%</b>。<br>
            <b>3. 分类突破（第 10、12 讲）：</b>控制分层随机化后的课内逻辑回归测试集 AUC 达 <b>{best_clf['auc']}</b>（超越随机森林 0.8098！），约登阈值优化后召回率达 <b>{best_clf['recall']*100:.1f}%</b>；课中实时预警 AUC 达 <b>{inclass_clf['auc']}</b>。<br>
            <b>4. 贝叶斯因果网（第 12 讲）：</b>用 <code>bnlearn::hc()</code> + <code>cpquery()</code> 揭示：练习拿高分时，对照组考砸概率仅 <b>9.5%</b>，而无护栏 GPT 组竟高达 <b>52.0%</b>！
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==============================================================================
# 页面 2：数据探索与可视化分析
# ==============================================================================
def render_eda(artifacts: Dict[str, Any], df_main: pd.DataFrame, df_all: pd.DataFrame) -> None:
    st.header("📊 数据探索与可视化分析（EDA）")
    eda = artifacts["eda"]
    inf = artifacts["inf"]

    # 交互式筛选器
    with st.container():
        f1, f2, f3 = st.columns([1.2, 1.2, 1.2])
        sample_scope = f1.radio(
            "分析样本范围",
            ["主样本：普通班 (Honors=0, n=2898)", "全样本：含重点班 (Honors=0+1, n=3254)"],
            horizontal=True,
        )
        base_df = df_main.copy() if "主样本" in sample_scope else df_all.copy()
        years_sel = f2.multiselect("筛选年级 (Year)", sorted(base_df["Year"].unique().tolist()), default=sorted(base_df["Year"].unique().tolist()))
        sess_sel = f3.multiselect("筛选实验场次 (Session)", sorted(base_df["Session"].unique().tolist()), default=sorted(base_df["Session"].unique().tolist()))

    dff = base_df[base_df["Year"].isin(years_sel) & base_df["Session"].isin(sess_sel)].copy()
    if dff.empty:
        st.warning("当前筛选条件下无数据，请至少选择一个年级和场次。")
        return

    st.caption(f"当前视图包含 **{len(dff):,}** 条记录，涉及 **{dff['student_id'].nunique()}** 名独立学生，**{dff['Class'].nunique()}** 个班级。")

    tab1, tab2, tab3 = st.tabs(["1. 分组分布与箱线图探索", "2. 异质性分析：AI 伤害谁最深？", "3. 变量相关性热力图与排行"])

    with tab1:
        metric_map = {
            "Part 3 独立考试得分率 (Part3Tot)": "Part3Tot",
            "Part 2 辅助练习得分率 (Part2Tot)": "Part2Tot",
            "AI 拐杖落差 (Part2 - Part3)": "crutch_gap",
            "能力错觉指数 (Z_自评 - Z_实考)": "illusion_gap",
        }
        sel_label = st.selectbox("选择要探索的核心指标", list(metric_map.keys()))
        sel_col = metric_map[sel_label]

        c1, c2 = st.columns([1.15, 1])
        with c1:
            fig_vio = px.violin(
                dff.dropna(subset=[sel_col]),
                x="arm_label",
                y=sel_col,
                color="arm_label",
                box=True,
                points=False,
                category_orders={"arm_label": ARM_ORDER},
                color_discrete_map=ARM_COLOR_MAP,
                labels={"arm_label": "实验分组", sel_col: sel_label},
            )
            style_plotly(fig_vio, height=430, title=f"{sel_label} —— 三组分布小提琴图与箱线图")
            fig_vio.update_layout(showlegend=False)
            st.plotly_chart(fig_vio, width="stretch")

        with c2:
            fig_hist = px.histogram(
                dff.dropna(subset=[sel_col]),
                x=sel_col,
                color="arm_label",
                barmode="overlay",
                histnorm="probability density",
                opacity=0.45,
                nbins=22,
                category_orders={"arm_label": ARM_ORDER},
                color_discrete_map=ARM_COLOR_MAP,
                labels={"arm_label": "实验分组", sel_col: sel_label},
            )
            style_plotly(fig_hist, height=430, title=f"{sel_label} —— 密度直方图叠加对比")
            st.plotly_chart(fig_hist, width="stretch")

        # 动态分组描述统计表
        summary_tbl = (
            dff.groupby("arm_label", observed=False)[sel_col]
            .agg(["count", "mean", "std", "median", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75)])
            .reindex(ARM_ORDER)
            .reset_index()
        )
        summary_tbl.columns = ["实验分组", "样本量", "均值", "标准差", "中位数", "Q1 (25%)", "Q3 (75%)"]
        st.dataframe(summary_tbl.style.format({c: "{:.4f}" for c in ["均值", "标准差", "中位数", "Q1 (25%)", "Q3 (75%)"]}), width="stretch", hide_index=True)

        st.markdown(
            """
            <div class="insight-box">
            <b>可视化明确结论：</b><br>
            ① <b>Part 2（练习）</b>呈强烈分化：GPT Tutor 中位数高居 0.80，GPT Base 居中，Control 组右偏集中在低分段；<br>
            ② <b>Part 3（独立考试）</b>发生剧烈反转：GPT Base 组分布整体左移、均值跌至三组最低（0.287），且高分段尾部明显变薄；<br>
            ③ <b>AI 拐杖落差（Part2 − Part3）</b>显示：仅 Control 组中位数与均值均为负（-0.038，练习→考试实现真实成长），而 GPT Base 与 GPT Tutor 组均存在大幅正落差，但 GPT Tutor 守住了独立考试底线（0.316 ≈ Control 0.321）。
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab2:
        tier_df = pd.DataFrame(eda["tier_arm_stats"])
        c1, c2 = st.columns(2)
        with c1:
            fig_het = go.Figure()
            for arm in ARM_ORDER:
                sub = tier_df[tier_df["arm_label"] == arm]
                fig_het.add_trace(
                    go.Bar(
                        name=arm,
                        x=sub["gpa_tier"],
                        y=sub["part3_mean"] * 100,
                        error_y=dict(type="data", array=(sub["part3_se"] * 1.96 * 100).tolist()),
                        marker_color=ARM_COLOR_MAP[arm],
                        text=[f"{v*100:.1f}%" for v in sub["part3_mean"]],
                        textposition="outside",
                    )
                )
            fig_het.update_layout(barmode="group", yaxis=dict(title="Part 3 独立考试平均得分率 (%)", range=[0, 62]))
            style_plotly(fig_het, height=420, title="不同既往 GPA 基础层次下的独立考试表现（含 95% CI）")
            st.plotly_chart(fig_het, width="stretch")

        with c2:
            # 普通班 vs 重点班对比
            hon_rows = []
            for r in eda["group_stats_main"]:
                hon_rows.append({"班级类型": "普通班 (Honors=0)", "实验分组": r["group"], "独立考试得分(%)": r["part3_mean"] * 100, "未达标高危率(%)": r["high_risk_rate"]})
            for r in eda["group_stats_honors"]:
                hon_rows.append({"班级类型": "重点班 (Honors=1)", "实验分组": r["group"], "独立考试得分(%)": r["part3_mean"] * 100, "未达标高危率(%)": r["high_risk_rate"]})
            hon_df = pd.DataFrame(hon_rows)
            fig_hon = px.bar(
                hon_df,
                x="班级类型",
                y="独立考试得分(%)",
                color="实验分组",
                barmode="group",
                text_auto=".1f",
                category_orders={"实验分组": ARM_ORDER},
                color_discrete_map=ARM_COLOR_MAP,
            )
            fig_hon.update_yaxes(range=[0, 80])
            style_plotly(fig_hon, height=420, title="普通班 vs 重点班（Honors）异质性对比")
            st.plotly_chart(fig_hon, width="stretch")

        # GPA 与 Part3 散点 + 二次多项式平滑曲线（呼应第 11 讲多项式回归）
        sub_sc = dff.sample(min(1200, len(dff)), random_state=42)
        fig_sc = go.Figure()
        for arm in ARM_ORDER:
            s_arm = sub_sc[sub_sc["arm_label"] == arm].dropna(subset=["gpa_prev_imp", "Part3Tot"])
            fig_sc.add_trace(
                go.Scatter(
                    x=s_arm["gpa_prev_imp"],
                    y=s_arm["Part3Tot"],
                    mode="markers",
                    name=f"{arm} (散点)",
                    marker=dict(size=5, opacity=0.22, color=ARM_COLOR_MAP[arm]),
                    showlegend=False,
                )
            )
            full_arm = dff[dff["arm_label"] == arm].dropna(subset=["gpa_prev_imp", "Part3Tot"])
            if len(full_arm) >= 10:
                coef2 = np.polyfit(full_arm["gpa_prev_imp"], full_arm["Part3Tot"], deg=2)
                xs = np.linspace(full_arm["gpa_prev_imp"].quantile(0.02), full_arm["gpa_prev_imp"].quantile(0.99), 60)
                ys = np.clip(np.polyval(coef2, xs), 0, 1)
                fig_sc.add_trace(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="lines",
                        name=arm,
                        line=dict(width=3.2, color=ARM_COLOR_MAP[arm]),
                    )
                )
        fig_sc.update_xaxes(title_text="既往 GPA")
        fig_sc.update_yaxes(title_text="Part 3 独立考试得分率", range=[-0.02, 1.02])
        style_plotly(fig_sc, height=390, title="既往 GPA 与独立考试成绩的非线性关系（二次多项式拟合曲线）")
        st.plotly_chart(fig_sc, width="stretch")

        st.markdown(
            """
            <div class="insight-box">
            <b>异质性发现：</b><br>
            ① <b>并非只有差生受影响，中高基础学生掉分绝对值更大！</b>低基础组存在明显的 0 分地板效应，而中、高基础学生使用无护栏 GPT Base 后，独立考试得分率相对于对照组下滑最明显；<br>
            ② <b>非线性加速效应显著</b>：LOWESS 平滑曲线清晰呈现出上凹（Convex）特征——GPA > 0.85 后独立考试得分率加速攀升，这直接启发了我们在第 4 模块回归建模中引入 <b>二次多项式项 I(GPA²)</b>；<br>
            ③ 在重点班（Honors=1）中，GPT Base 同样表现最差（62.6%），而带护栏 GPT Tutor 甚至略高于对照组（66.3% vs 65.3%）。
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab3:
        corr_info = inf["correlation"]
        corr_method = st.radio("选择相关系数类型（第 8 讲）", ["Pearson 线性相关系数 (r)", "Spearman 等级相关系数 (ρ)"], horizontal=True)
        r_mat = np.array(corr_info["pearson_r"] if "Pearson" in corr_method else corr_info["spearman_r"])
        p_mat = np.array(corr_info["pearson_p"] if "Pearson" in corr_method else corr_info["spearman_p"])
        labels = corr_info["labels"]

        text_mat = []
        for i in range(len(labels)):
            row_t = []
            for j in range(len(labels)):
                star = "***" if p_mat[i, j] < 0.001 else ("**" if p_mat[i, j] < 0.01 else ("*" if p_mat[i, j] < 0.05 else ""))
                row_t.append(f"{r_mat[i, j]:.2f}{star}" if i != j else "1.00")
            text_mat.append(row_t)

        c1, c2 = st.columns([1.45, 1])
        with c1:
            fig_hm = go.Figure(
                data=go.Heatmap(
                    z=r_mat,
                    x=labels,
                    y=labels,
                    text=text_mat,
                    texttemplate="%{text}",
                    textfont=dict(size=10),
                    colorscale="RdBu_r",
                    zmid=0,
                    zmin=-1,
                    zmax=1,
                    colorbar=dict(title="相关系数"),
                )
            )
            style_plotly(fig_hm, height=560, title=f"{corr_method}矩阵（* p<0.05, ** p<0.01, *** p<0.001）")
            fig_hm.update_xaxes(tickangle=35)
            st.plotly_chart(fig_hm, width="stretch")

        with c2:
            rank_df = pd.DataFrame(corr_info["target_part3_ranking"])
            col_use = "pearson_r" if "Pearson" in corr_method else "spearman_rho"
            rank_df = rank_df.sort_values(col_use, ascending=True)
            fig_rk = go.Figure(
                go.Bar(
                    x=rank_df[col_use],
                    y=rank_df["label"],
                    orientation="h",
                    marker_color=[COLORS["augmented"] if v >= 0 else COLORS["vanilla"] for v in rank_df[col_use]],
                    text=[f"{v:+.3f}" for v in rank_df[col_use]],
                    textposition="outside",
                )
            )
            fig_rk.update_xaxes(title_text="与 Part 3 独立考试分的相关系数", range=[-0.65, 0.72])
            style_plotly(fig_rk, height=560, title="各特征与独立考试成绩的相关性强弱排序")
            st.plotly_chart(fig_rk, width="stretch")

        st.markdown(
            """
            <div class="insight-box">
            <b>相关性分析结论：</b>既往 GPA 与独立考试成绩呈现最强正相关（Pearson <i>r</i> ≈ +0.55, <i>p</i> &lt; 0.001），其次为练习得分、自评考试表现和数学作业完成度；值得注意的是，<b>“拐杖落差”与独立考试分呈显著强负相关</b>，而“工作日自报学习时长”与成绩的相关性极弱甚至略呈负向（反映基础偏弱学生倾向花更多时间补课的逆向选择，在后续多元回归中也得到了印证）。
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==============================================================================
# 页面 3：数据预处理与统计检验
# ==============================================================================
def render_preprocess_inference(artifacts: Dict[str, Any], df_main: pd.DataFrame, df_all: pd.DataFrame) -> None:
    st.header("🧹 数据预处理成果与统计假设检验")
    eda = artifacts["eda"]
    inf = artifacts["inf"]

    tab1, tab2, tab3 = st.tabs(["1. 脏数据清洗、缺失插补与异常值处理", "2. 随机平衡检验与两两假设检验", "3. 单/双因素 ANOVA 与交互作用"])

    with tab1:
        st.subheader("1.1 真实脏数据审计与修复清单（PNAS 原始数据质检）")
        audit_df = pd.DataFrame(eda["dirty_data_audit"])
        audit_df.columns = ["涉及字段", "问题类型", "原始脏值示例", "影响行数", "预处理修复方案"]
        st.dataframe(audit_df, width="stretch", hide_index=True)

        st.markdown(
            """
            <div class="success-box">
            <b>预处理亮点：</b>我们在顶刊原始表 <code>final_data.csv</code> 中直接排查出 <b>749+ 条真实录入脏值</b>（如 Survey Q1 中 528 条 <code>A litttle</code> 拼写错误、Survey Q2 土耳其语乱码 <code>Abı</code>、Survey Q3 <code>15-2 min</code> 漏零及 <code>-</code> 伪缺失）。通过规范化清洗与有序 Likert 映射，成功“救活”了原本无法直接数值建模的 5 个学生认知问卷指标！
            </div>
            """,
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("1.2 缺失值诊断与 mice PMM 插补验证")
            miss_df = pd.DataFrame(eda["missing_summary"])
            fig_m = px.bar(
                miss_df,
                x="variable",
                y="missing_pct",
                text=[f"{r['missing_count']}条 ({r['missing_pct']}%)" for _, r in miss_df.iterrows()],
                color_discrete_sequence=[COLORS["primary"]],
                labels={"variable": "变量名", "missing_pct": "缺失比例 (%)"},
            )
            fig_m.update_traces(textposition="outside")
            fig_m.update_yaxes(range=[0, 22])
            style_plotly(fig_m, height=350, title="清洗伪缺失符号后的各变量缺失比例")
            st.plotly_chart(fig_m, width="stretch")

            imp = eda["imputation_check"]
            st.markdown(
                f"""
                <div class="insight-box">
                <b>gpa_prev 插补一致性验证（第 4、5 讲）：</b>针对主样本中 {imp['n_imputed_main']} 条 <code>gpa_prev</code> 缺失，采用 <code>mice</code> 预测均值匹配（PMM）多重插补。<br>
                插补前均值 <b>{imp['raw_mean']}</b> (SD={imp['raw_sd']}) vs 插补后均值 <b>{imp['imp_mean']}</b> (SD={imp['imp_sd']})；
                <b>Kolmogorov-Smirnov 检验 D = {imp['ks_statistic']}，<i>p</i> = {imp['ks_pvalue']}</b> —— 证明插补完全保持原始分布形态，无分布扭曲！
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col2:
            st.subheader("1.3 异常值检测（1.5 IQR 法）与缩尾前后对比")
            out_df = pd.DataFrame(eda["outlier_report"])[
                ["label", "q1", "median", "q3", "upper_bound", "max_val", "n_outliers_total", "outlier_pct"]
            ]
            out_df.columns = ["变量", "Q1", "中位数", "Q3", "1.5IQR上界", "最大值", "异常点数", "异常占比(%)"]
            st.dataframe(out_df, width="stretch", hide_index=True)

            # 学习时长缩尾前后对比箱线图
            comp_win = pd.DataFrame({
                "处理状态": ["原始工作日学习时长"] * len(df_main) + ["缩尾处理后 (上限6h)"] * len(df_main),
                "小时数": pd.concat([df_main["n_weekday_study_hours"], df_main["weekday_study_win"]], ignore_index=True),
            })
            fig_out = px.box(
                comp_win,
                x="处理状态",
                y="小时数",
                color="处理状态",
                color_discrete_sequence=[COLORS["vanilla"], COLORS["augmented"]],
            )
            style_plotly(fig_out, height=300, title="工作日学习时长异常极值 (最大13h) 缩尾处理对比")
            fig_out.update_layout(showlegend=False)
            st.plotly_chart(fig_out, width="stretch")

    with tab2:
        st.subheader("2.1 实验前协变量随机化平衡性检验（第 6、7 讲）")
        bal_df = pd.DataFrame(inf["balance_tests"])
        bal_disp = bal_df[["label", "test_type", "control_mean", "gptbase_mean", "gpttutor_mean", "statistic", "p_value", "balanced"]].copy()
        bal_disp.columns = ["基线协变量", "检验方法", "Control均值/比例", "GPT Base均值/比例", "GPT Tutor均值/比例", "统计量", "p值", "平衡性判断"]
        bal_disp["p值"] = bal_disp["p值"].apply(format_p)
        st.dataframe(bal_disp, width="stretch", hide_index=True)

        st.markdown(
            """
            <div class="insight-box">
            <b>平衡性结论：</b>最核心的能力基线 <b>既往 GPA (<i>p</i> = 0.0986)</b>、性别 (<i>p</i> = 0.823)、课堂喜爱度 (<i>p</i> = 0.867) 与周末学习时长在三组间均统计平衡；但因整群随机化，家长学历、私教比例与作业完成度存在轻微组间差异，因此我们在后续回归与分类模型中<b>将其作为协变量加以控制</b>，确保因果估计无偏。
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("2.2 三组两两参数 & 非参数假设检验（Welch t + Wilcoxon + Cohen's d）")
        pw_df = pd.DataFrame(inf["pairwise_tests"])
        m_opts = pw_df["metric_label"].unique().tolist()
        sel_m = st.multiselect("筛选检验指标", m_opts, default=m_opts[:4])
        pw_sub = pw_df[pw_df["metric_label"].isin(sel_m)].copy()
        pw_show = pw_sub[["metric_label", "comparison", "mean_a", "mean_b", "diff", "t_stat", "t_p", "wilcox_p", "cohens_d", "significant"]].copy()
        pw_show.columns = ["指标", "组间对比 (A vs B)", "均值 A", "均值 B", "差值 (A-B)", "t 统计量", "t检验 p值", "Wilcoxon p值", "效应量 d", "显著性"]
        pw_show["t检验 p值"] = pw_show["t检验 p值"].apply(format_p)
        pw_show["Wilcoxon p值"] = pw_show["Wilcoxon p值"].apply(format_p)
        st.dataframe(pw_show, width="stretch", hide_index=True)

        with st.expander("查看正态性检验（Shapiro-Wilk & KS 检验，第 5 讲）与三组高危率卡方比例检验"):
            st.markdown("**核心变量分布形态与正态性检验**")
            st.dataframe(pd.DataFrame(inf["distribution_tests"]), width="stretch", hide_index=True)
            st.markdown("**三组独立考试未达标高危率 (`Part3Tot < 0.30`) 两两比例检验**")
            st.dataframe(pd.DataFrame(inf["high_risk_prop_tests"]), width="stretch", hide_index=True)

    with tab3:
        st.subheader("3.1 单因素与双因素方差分析表（第 7 讲 ANOVA）")
        aov_dict = inf["anova_results"]
        aov_keys = [
            "oneway_part3",
            "oneway_part2",
            "oneway_crutch_gap",
            "twoway_arm_gpa_part3",
            "twoway_arm_gpa_crutch",
            "twoway_arm_honors",
            "twoway_arm_gender",
        ]
        aov_key = st.selectbox(
            "选择要查看的方差分析模型",
            aov_keys,
            format_func=lambda k: aov_dict[k]["title"],
        )
        aov_obj = aov_dict[aov_key]
        aov_tbl = pd.DataFrame(aov_obj["table"])
        aov_tbl.columns = ["方差来源 (Term)", "自由度 (Df)", "离差平方和 (Sum Sq)", "均方 (Mean Sq)", "F 值", "Pr(>F)"]
        aov_tbl["Pr(>F)"] = aov_tbl["Pr(>F)"].apply(format_p)
        st.dataframe(aov_tbl, width="stretch", hide_index=True)

        if "levene_F" in aov_obj:
            st.caption(
                f"前提检验补充：Levene 方差齐性检验 F = {aov_obj['levene_F']} (p = {format_p(aov_obj['levene_p'])})；"
                f"非参数 Kruskal-Wallis 检验 χ² = {aov_obj['kruskal_chi2']} (p = {format_p(aov_obj['kruskal_p'])})。"
            )

        c1, c2 = st.columns(2)
        with c1:
            # Tukey HSD 95% 置信区间森林图（针对 Part3Tot）
            tuk_df = pd.DataFrame(aov_dict["oneway_part3"]["tukey"])
            fig_tuk = go.Figure()
            fig_tuk.add_vline(x=0, line_dash="dash", line_color="#94A3B8")
            for _, r in tuk_df.iterrows():
                sig_c = COLORS["vanilla"] if r["p_adj"] < 0.05 else COLORS["muted"]
                fig_tuk.add_trace(
                    go.Scatter(
                        x=[r["diff"]],
                        y=[r["pair"]],
                        error_x=dict(type="data", symmetric=False, array=[r["upr"] - r["diff"]], arrayminus=[r["diff"] - r["lwr"]]),
                        mode="markers+text",
                        marker=dict(size=10, color=sig_c),
                        text=[f"{r['diff']:+.4f} (p={r['p_adj']:.3f})"],
                        textposition="top center",
                        showlegend=False,
                    )
                )
            fig_tuk.update_xaxes(title_text="Part 3 组间均值差及 Tukey 95% 置信区间")
            style_plotly(fig_tuk, height=360, title="Part 3 独立考试：Tukey HSD 事后多重比较")
            st.plotly_chart(fig_tuk, width="stretch")

        with c2:
            # 双因素交互作用折线图：AI 分组 × GPA层次
            tier_df = pd.DataFrame(eda["tier_arm_stats"])
            fig_int = go.Figure()
            for arm in ARM_ORDER:
                sub = tier_df[tier_df["arm_label"] == arm]
                fig_int.add_trace(
                    go.Scatter(
                        x=sub["gpa_tier"],
                        y=sub["part3_mean"] * 100,
                        mode="lines+markers",
                        name=arm,
                        line=dict(width=3, color=ARM_COLOR_MAP[arm]),
                        marker=dict(size=9),
                    )
                )
            fig_int.update_yaxes(title_text="Part 3 独立考试平均得分率 (%)")
            style_plotly(fig_int, height=360, title="双因素交互作用折线图：AI 分组 × 既往 GPA 层次")
            st.plotly_chart(fig_int, width="stretch")


# ==============================================================================
# 页面 4：回归建模、优化与诊断
# ==============================================================================
def render_regression(artifacts: Dict[str, Any], df_main: pd.DataFrame) -> None:
    st.header("📈 回归建模、优化与诊断（第 9、11 讲 · R 语言引擎）")
    reg = artifacts["reg"]
    mc_df = pd.DataFrame(reg["model_comparison"])

    tab1, tab2, tab3 = st.tabs(["1. 五阶回归模型优化对比", "2. 核心参数解读、LMM 方差分解与稳健性", "3. 回归诊断 4 合 1 图与 VIF 共线性"])

    with tab1:
        st.markdown(
            """
            <div class="insight-box">
            <b>防泄露严谨评估设计：</b>由于同一学生最多参加 4 次实验场次，所有交叉验证均严格采用<b>按学生 ID 分组 5 折交叉验证（Group 5-Fold CV）</b>，杜绝同一学生同时落入训练集与验证集的信息泄露。<br>
            从 <b>R1（PNAS 基准 OLS）→ R5（多层混合效应模型 LMM）</b>，AIC 从 <b>-729.6</b> 逐级狂降至 <b>-922.9</b>，5 折 CV RMSE 持续改善至 <b>0.2101</b>，条件 R² 达 <b>0.4994</b>！
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 指标对比表
        disp_mc = mc_df[["model_id", "description", "n_params", "r_squared", "adj_r_squared", "aic", "bic", "cv_rmse", "cv_r2"]].copy()
        disp_mc.columns = ["模型编号", "建模策略说明", "参数量", "R² / 条件R²", "调整R² / 边际R²", "AIC (越小越好)", "BIC", "5折CV RMSE", "5折CV R²"]
        st.dataframe(disp_mc, width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            fig_aic = go.Figure(
                go.Bar(
                    x=mc_df["model_id"],
                    y=mc_df["aic"],
                    marker_color=[COLORS["muted"], COLORS["secondary"], COLORS["primary"], COLORS["purple"], COLORS["augmented"]],
                    text=[f"{v:.1f}" for v in mc_df["aic"]],
                    textposition="outside",
                )
            )
            fig_aic.update_yaxes(title_text="AIC 信息准则（越低越优）")
            style_plotly(fig_aic, height=370, title="模型逐级优化轨迹：AIC 信息准则持续下降")
            st.plotly_chart(fig_aic, width="stretch")

        with c2:
            fig_cv = make_subplots(specs=[[{"secondary_y": True}]])
            fig_cv.add_trace(
                go.Scatter(
                    x=mc_df["model_id"], y=mc_df["cv_rmse"], mode="lines+markers+text",
                    name="5折 CV RMSE (左轴↓)", line=dict(color=COLORS["vanilla"], width=3),
                    marker=dict(size=10), text=[f"{v:.4f}" for v in mc_df["cv_rmse"]], textposition="top center",
                ),
                secondary_y=False,
            )
            fig_cv.add_trace(
                go.Scatter(
                    x=mc_df["model_id"], y=mc_df["cv_r2"], mode="lines+markers+text",
                    name="5折 CV R² (右轴↑)", line=dict(color=COLORS["augmented"], width=3, dash="dot"),
                    marker=dict(size=10), text=[f"{v:.4f}" for v in mc_df["cv_r2"]], textposition="bottom center",
                ),
                secondary_y=True,
            )
            fig_cv.update_yaxes(title_text="CV RMSE (越小越好)", secondary_y=False)
            fig_cv.update_yaxes(title_text="CV R² (越大越好)", secondary_y=True)
            style_plotly(fig_cv, height=370, title="泛化能力提升：按学生分组 5 折交叉验证对比")
            st.plotly_chart(fig_cv, width="stretch")

    with tab2:
        sub_choice = st.radio(
            "选择要深度解读的回归模型系数表",
            [
                "R1: PNAS 基准复现 (含普通SE vs 班级聚类SE)",
                "R3: AIC 双向逐步回归优化系数",
                "R4: 多项式非线性 (GPA²) 与交互项模型",
                "R5: 多层混合效应模型 LMM (固定效应 + ICC 方差分解)",
                "辅助模型: AI 拐杖落差 (Part2 - Part3) 回归",
            ],
            horizontal=False,
        )

        if sub_choice.startswith("R1"):
            rep = reg["pnas_replication"]
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Part 2 辅助练习分基准复现 (`n = 2848`)**")
                t2 = pd.DataFrame(rep["part2_coefs"])
                t2["term"] = t2["term"].apply(term_to_cn)
                t2["p_value"] = t2["p_value"].apply(format_p)
                t2["cluster_p"] = t2["cluster_p"].apply(format_p)
                t2.columns = ["变量", "估计值 β", "普通SE", "t值", "普通p值", "聚类SE", "聚类t值", "聚类p值"]
                st.dataframe(t2, width="stretch", hide_index=True)
            with c2:
                st.markdown("**Part 3 独立考试分基准复现 (`n = 2848`)**")
                t3 = pd.DataFrame(rep["part3_coefs"])
                t3["term"] = t3["term"].apply(term_to_cn)
                t3["p_value"] = t3["p_value"].apply(format_p)
                t3["cluster_p"] = t3["cluster_p"].apply(format_p)
                t3.columns = ["变量", "估计值 β", "普通SE", "t值", "普通p值", "聚类SE", "聚类t值", "聚类p值"]
                st.dataframe(t3, width="stretch", hide_index=True)
            st.markdown(
                """
                <div class="insight-box">
                <b>定量参数解读：</b>在控制教师、场次、阅卷员、年级和既往 GPA 后，<b>GPT Base</b> 使学生练习分显著提升 <b>+0.137</b>（相对对照组 0.2847 提升 <b>+48.1%</b>），但在撤掉 AI 后的独立考试中显著拉低成绩 <b>-0.05435</b>（相对对照组 0.3238 暴跌 <b>-16.8%</b>，班级聚类稳健 <i>p</i> = 0.0155）；而带教学护栏的 <b>GPT Tutor</b> 练习分提升高达 <b>+0.361</b>（<b>+126.9%</b>），独立考试系数仅 <b>-0.0043</b>（<i>p</i> = 0.747），完美消除拐杖伤害！
                </div>
                """,
                unsafe_allow_html=True,
            )

        elif sub_choice.startswith("R3"):
            df_c = pd.DataFrame(reg["r3_stepwise_coefs"])
            df_c["term"] = df_c["term"].apply(term_to_cn)
            df_c["p_value"] = df_c["p_value"].apply(format_p)
            df_c["cluster_p"] = df_c["cluster_p"].apply(format_p)
            df_c.columns = ["变量", "估计值 β", "普通SE", "t值", "普通p值", "聚类SE", "聚类t值", "聚类p值"]
            st.dataframe(df_c, width="stretch", hide_index=True)
            st.markdown(
                """
                <div class="insight-box">
                <b>AIC 逐步筛选亮点：</b>双向 AIC 自动剔除了无显著影响的 <code>GPTTutor</code>（侧面印证带护栏组与对照组独立考试无差异），同时保留了显著负向的 <code>GPTBase</code>（β = -0.0375, <i>p</i> = 0.004）以及强正向保护因子<b>数学作业完成度（每高 1 档 +3.50 百分点，<i>p</i> &lt; 0.0001）</b>、<b>课堂互动参与意愿（+1.22 百分点/档）</b>与<b>课外培训参与（+4.27 百分点）</b>。
                </div>
                """,
                unsafe_allow_html=True,
            )

        elif sub_choice.startswith("R4"):
            df_c = pd.DataFrame(reg["r4_poly_inter_coefs"])
            df_c["term"] = df_c["term"].apply(term_to_cn)
            df_c["p_value"] = df_c["p_value"].apply(format_p)
            df_c["cluster_p"] = df_c["cluster_p"].apply(format_p)
            df_c.columns = ["变量", "估计值 β", "普通SE", "t值", "普通p值", "聚类SE", "聚类t值", "聚类p值"]
            st.dataframe(df_c, width="stretch", hide_index=True)
            nf = reg["r4_nested_f_test"]
            st.markdown(
                f"""
                <div class="insight-box">
                <b>多项式与交互项统计检验（第 11 讲）：</b>嵌套模型 F 检验 <b>F(Δdf={nf['df_diff']}) = {nf['f_stat']}, <i>p</i> {format_p(nf['p_value'])}</b>，极显著拒绝线性假设！<br>
                ① 二次项 <b>I(GPA²) = +2.107 (<i>t</i> = 7.29, <i>p</i> &lt; 0.0001)</b> 表明学生基础越高，独立解题的边际增益呈非线性加速；<br>
                ② 交互项 <b>GPTBase × GPA = -0.197 (普通 <i>p</i> = 0.049)</b> 提示：既往基础越好的学生，若使用无护栏 AI，其绝对分值损失往往越大（高分同学原本有更大发挥空间，却因依赖 AI 错失训练）。
                </div>
                """,
                unsafe_allow_html=True,
            )

        elif sub_choice.startswith("R5"):
            lmm = reg["r5_lmm_details"]
            c1, c2 = st.columns([1.35, 1])
            with c1:
                fe_df = pd.DataFrame(lmm["fixed_effects"])
                fe_df["term"] = fe_df["term"].apply(term_to_cn)
                fe_df["p_value"] = fe_df["p_value"].apply(format_p)
                fe_df.columns = ["固定效应项", "估计值 β", "标准误 SE", "Satterthwaite df", "t值", "p值"]
                st.dataframe(fe_df, width="stretch", hide_index=True)
            with c2:
                fig_icc = go.Figure(
                    go.Pie(
                        labels=[
                            f"学生个体随机效应 ({lmm['icc_student_pct']}%)",
                            f"班级整群随机效应 ({lmm['icc_class_pct']}%)",
                            f"场次内残差 ({100 - lmm['icc_total_pct']:.2f}%)",
                        ],
                        values=[lmm["var_student"], lmm["var_class"], lmm["var_resid"]],
                        hole=0.48,
                        marker_colors=[COLORS["primary"], COLORS["accent"], "#CBD5E1"],
                    )
                )
                style_plotly(fig_icc, height=360, title=f"LMM 随机效应方差分解（总 ICC = {lmm['icc_total_pct']}%）")
                st.plotly_chart(fig_icc, width="stretch")

            st.markdown(
                f"""
                <div class="success-box">
                <b>为什么混合效应模型（第 11 讲）比原论文普通 OLS 更具统计深度？</b><br>
                ① 似然比检验（LMM vs 无随机效应 OLS）：<b>χ² = {lmm['lrt_vs_ols_chi2']}，<i>p</i> &lt; 10⁻¹⁶</b>，证明多层嵌套相关性极显著；<br>
                ② 在控制全部固定效应后，仍有 <b>{lmm['icc_total_pct']}%</b> 的残差变异来自<b>学生个体特质 ({lmm['icc_student_pct']}%)</b> 与<b>班级聚类环境 ({lmm['icc_class_pct']}%)</b>，从而将模型解释力（条件 R²）推升至 <b>{lmm['r2_conditional']}</b>；<br>
                ③ 同时可见：计入班级随机效应后，<code>GPTBase</code> 系数仍稳定在 <b>-0.041</b>，但 Satterthwaite 有效自由度收敛到班级层级，提醒研究者忽略整群结构容易导致常规 OLS 标准误过于乐观。
                </div>
                """,
                unsafe_allow_html=True,
            )

        else:
            cg = reg["crutch_gap_model"]
            st.caption(f"AI 拐杖落差回归模型 R² = {cg['r_squared']}，调整 R² = {cg['adj_r_squared']}")
            cg_df = pd.DataFrame(cg["coefs"])
            cg_df["term"] = cg_df["term"].apply(term_to_cn)
            cg_df["p_value"] = cg_df["p_value"].apply(format_p)
            cg_df["cluster_p"] = cg_df["cluster_p"].apply(format_p)
            cg_df.columns = ["变量", "估计值 β", "普通SE", "t值", "普通p值", "聚类SE", "聚类t值", "聚类p值"]
            st.dataframe(cg_df, width="stretch", hide_index=True)

        st.subheader("2.2 稳健性敏感性分析（复现原论文稳健检验 + 扩展验证）")
        rob_df = pd.DataFrame(reg["robustness_checks"])
        rob_df["gptbase_cl_p"] = rob_df["gptbase_cl_p"].apply(format_p)
        rob_df["gpttutor_cl_p"] = rob_df["gpttutor_cl_p"].apply(format_p)
        rob_df.columns = ["稳健性验证场景", "样本量 n", "GPT Base 系数 β", "GPT Base 稳健p值", "GPT Tutor 系数 β", "GPT Tutor 稳健p值"]
        st.dataframe(rob_df, width="stretch", hide_index=True)

    with tab3:
        diag = reg["diagnostics"]
        pts = diag["points"]

        fig_d = make_subplots(
            rows=2,
            cols=2,
            subplot_titles=(
                "1. Residuals vs Fitted (线性与零均值检验)",
                "2. Normal Q-Q Plot (残差正态性检验)",
                "3. Scale-Location (同方差性检验)",
                "4. Residuals vs Leverage (强影响点与 Cook's D)",
            ),
            horizontal_spacing=0.1,
            vertical_spacing=0.14,
        )
        # 1. Residuals vs Fitted
        fig_d.add_trace(
            go.Scatter(x=pts["fitted"], y=pts["residuals"], mode="markers", marker=dict(size=4.5, opacity=0.45, color=COLORS["primary"]), showlegend=False),
            row=1, col=1,
        )
        fig_d.add_hline(y=0, line_dash="dash", line_color=COLORS["vanilla"], row=1, col=1)

        # 2. Normal Q-Q
        fig_d.add_trace(
            go.Scatter(x=pts["qq_theoretical"], y=pts["qq_sample"], mode="markers", marker=dict(size=4.5, opacity=0.5, color=COLORS["secondary"]), showlegend=False),
            row=1, col=2,
        )
        q_min, q_max = min(pts["qq_theoretical"]), max(pts["qq_theoretical"])
        fig_d.add_trace(
            go.Scatter(x=[q_min, q_max], y=[q_min, q_max], mode="lines", line=dict(color=COLORS["vanilla"], dash="dash"), showlegend=False),
            row=1, col=2,
        )

        # 3. Scale-Location
        fig_d.add_trace(
            go.Scatter(x=pts["fitted"], y=pts["sqrt_abs_std_res"], mode="markers", marker=dict(size=4.5, opacity=0.45, color=COLORS["augmented"]), showlegend=False),
            row=2, col=1,
        )

        # 4. Residuals vs Leverage (highlight high Cook's D)
        cooks = np.array(pts["cooks_d"])
        colors_lev = [COLORS["vanilla"] if c > 0.005 else COLORS["primary"] for c in cooks]
        sizes_lev = [7.5 if c > 0.005 else 4.5 for c in cooks]
        fig_d.add_trace(
            go.Scatter(
                x=pts["leverage"],
                y=pts["std_residuals"],
                mode="markers",
                marker=dict(size=sizes_lev, opacity=0.55, color=colors_lev),
                text=[f"Cook's D = {c:.4f}" for c in cooks],
                showlegend=False,
            ),
            row=2, col=2,
        )
        fig_d.add_hline(y=0, line_dash="dash", line_color="#94A3B8", row=2, col=2)

        style_plotly(fig_d, height=620, title="R3 优化模型：回归诊断 4 合 1 视图（对应第 9 讲 plot(fit)）")
        st.plotly_chart(fig_d, width="stretch")

        c1, c2 = st.columns([1.2, 1])
        with c1:
            vif_df = pd.DataFrame(diag["vif_table"]).sort_values("vif", ascending=True)
            vif_df["label"] = vif_df["variable"].apply(term_to_cn)
            fig_vif = go.Figure(
                go.Bar(
                    x=vif_df["vif"],
                    y=vif_df["label"],
                    orientation="h",
                    marker_color=[COLORS["augmented"] if v < 5 else COLORS["vanilla"] for v in vif_df["vif"]],
                    text=[f"{v:.2f}" for v in vif_df["vif"]],
                    textposition="outside",
                )
            )
            fig_vif.add_vline(x=5, line_dash="dash", line_color=COLORS["vanilla"], annotation_text="警戒线 VIF=5")
            fig_vif.update_xaxes(title_text="方差膨胀因子 (VIF)", range=[0, max(5.8, vif_df["vif"].max() + 0.8)])
            style_plotly(fig_vif, height=400, title="自变量多重共线性检验（car::vif）")
            st.plotly_chart(fig_vif, width="stretch")

        with c2:
            st.markdown("#### 回归诊断核心统计结论")
            st.markdown(
                f"""
                <div class="insight-box">
                <b>1. 多重共线性（VIF）：</b>所有解释变量 VIF 均低于 <b>2.0</b>（远低于警戒值 5），模型完全不存在多重共线性问题，系数估计稳定。<br><br>
                <b>2. 异方差检测（Breusch-Pagan 检验）：</b>BP = <b>{diag['bptest_stat']}</b> (<i>p</i> {format_p(diag['bptest_p'])})，存在因得分率 [0, 1] 边界效应导致的轻微异方差——这正好解释了为何我们在主模型中采用 <b><code>sandwich::vcovCL</code> 班级聚类稳健标准误</b> 与 <b>LMM 混合效应模型</b>！<br><br>
                <b>3. 强影响点（Cook's Distance）：</b>全样本最大 Cook's D 仅为 <b>{diag['max_cook']}</b>（远低于警戒阈值 0.5 / 1.0），无单个异常观测绑架回归超平面。
                </div>
                """,
                unsafe_allow_html=True,
            )


# ==============================================================================
# 页面 5：分类预警、OR 解读与贝叶斯因果网络
# ==============================================================================
def render_classification_bn(artifacts: Dict[str, Any]) -> None:
    st.header("🎯 分类预警模型、优势比 OR 与贝叶斯因果网络（第 10、12 讲）")
    clf = artifacts["clf"]
    sp = clf["split_info"]
    lrt = clf["glm_lrt_vs_null"]

    st.caption(
        f"分类目标：预测学生撤 AI 后独立考试是否未达标高危（`Part3Tot < 0.30`，低于均值线）｜"
        f"按学生 ID 分组 80/20 切分：训练集 **{sp['train_obs']}** 条（{sp['train_students']}人），独立测试集 **{sp['test_obs']}** 条（{sp['test_students']}人，高危率 {sp['test_high_risk_rate']}%）。"
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "1. 多模型对比与 ROC/AUC",
        "2. 交互式阈值调优与混淆矩阵",
        "3. 优势比 (OR) 森林图与辛普森悖论",
        "4. 贝叶斯网络 DAG 与反事实推断",
    ])

    with tab1:
        mc = pd.DataFrame(clf["model_comparison"])
        mc_show = mc[["model_id", "category", "auc", "accuracy", "precision", "recall", "specificity", "f1", "threshold"]].copy()
        mc_show.columns = ["模型", "类别", "测试集 AUC", "准确率 Acc", "精确率 Prec", "召回率 Recall", "特异度 Spec", "F1 分数", "决策阈值"]
        st.dataframe(mc_show, width="stretch", hide_index=True)

        c1, c2 = st.columns([1.3, 1])
        with c1:
            rocs = clf["roc_curves"]
            roc_specs = [
                ("glm_inclass", "C5: 课中实时预警 GLM (+练习/自评)", COLORS["purple"], "solid"),
                ("glm_step", "C2: 课前 AIC 优化逻辑回归 (课程核心)", COLORS["augmented"], "solid"),
                ("random_forest", "C4: 随机森林 (扩展黑箱对比基准)", COLORS["accent"], "dash"),
                ("naive_bayes", "C3: 朴素贝叶斯 (Laplace=1)", COLORS["secondary"], "dot"),
            ]
            fig_roc = go.Figure()
            fig_roc.add_trace(
                go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="随机猜测 (AUC=0.50)", line=dict(color="#94A3B8", dash="dash"))
            )
            for key, label, col, dash_style in roc_specs:
                rc = rocs[key]
                fig_roc.add_trace(
                    go.Scatter(
                        x=rc["fpr"],
                        y=rc["tpr"],
                        mode="lines",
                        name=f"{label} (AUC={rc['auc']:.4f})",
                        line=dict(color=col, width=2.8, dash=dash_style),
                    )
                )
            fig_roc.update_xaxes(title_text="假正例率 FPR (1 - 特异度)")
            fig_roc.update_yaxes(title_text="真正例率 TPR (召回率 / 灵敏度)")
            style_plotly(fig_roc, height=430, title="多模型独立测试集 ROC 曲线对比")
            fig_roc.update_layout(legend=dict(orientation="v", yanchor="bottom", y=0.02, xanchor="right", x=0.98, bgcolor="rgba(255,255,255,0.85)"))
            st.plotly_chart(fig_roc, width="stretch")

        with c2:
            st.markdown("#### 课内统计模型 vs 扩展黑箱模型：深度思辨")
            st.markdown(
                f"""
                <div class="success-box">
                <b>亮点 1 · 可解释逻辑回归超越随机森林！</b><br>
                在同等课前特征下，正确控制实验分层结构的<b>课内 AIC 逻辑回归（AUC = 0.8197）</b>反超 300 棵树的<b>扩展基准随机森林（AUC = 0.8098）</b>！说明在样本量 ~2,900 的结构化教育数据上，强参数化统计模型泛化更稳、不易过拟合，且可提供精准优势比 OR。<br><br>
                <b>亮点 2 · 似然比检验显著（第 10 讲）：</b><br>
                GLM 相对空模型的似然比 <b>χ² = {lrt['chi2']} (df={lrt['df']}, <i>p</i> &lt; 10⁻¹⁶)</b>，McFadden 伪 R² = <b>{lrt['mcfadden_r2']}</b>。<br><br>
                <b>亮点 3 · 课中实时预警跃升：</b><br>
                一旦在课堂练习结束时拿到 <code>Part2Tot</code> 与主观自评，逻辑回归 AUC 立即跃升至 <b>0.8529</b>，F1 达 <b>0.7885</b>，可在正式测验前精准锁定高危学生！
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab2:
        grid_df = pd.DataFrame(clf["threshold_grid_glm_step"])
        opt_th = sp["youden_opt_threshold"]

        col_sl, col_btn = st.columns([3, 1])
        user_th = col_sl.slider(
            "拖动分类截断阈值（基于 C2 优化逻辑回归测试集，实时观察混淆矩阵与评估指标权衡）",
            min_value=0.10,
            max_value=0.90,
            value=round(opt_th / 0.02) * 0.02,
            step=0.02,
            help=f"训练集约登指数（Youden Index = Sensitivity + Specificity - 1）最优阈值为 {opt_th:.3f}",
        )
        col_btn.info(f"训练集约登最优阈值：**{opt_th:.3f}**\n\n教学预警更重视避免漏掉高危学生（提高 Recall）！")

        # 找最近网格行
        row_idx = (grid_df["threshold"] - user_th).abs().idxmin()
        cur = grid_df.loc[row_idx]

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("准确率 Accuracy", f"{cur['accuracy']*100:.1f}%")
        k2.metric("召回率 Recall (查全)", f"{cur['recall']*100:.1f}%")
        k3.metric("精确率 Precision (查准)", f"{cur['precision']*100:.1f}%")
        k4.metric("F1 Score", f"{cur['f1']:.4f}")
        k5.metric("约登指数 Youden", f"{cur['youden']:.4f}")

        c1, c2 = st.columns([1, 1.35])
        with c1:
            cm_z = [[int(cur["tn"]), int(cur["fp"])], [int(cur["fn"]), int(cur["tp"])]]
            cm_txt = [
                [f"TN = {int(cur['tn'])}<br>(正确识别达标)", f"FP = {int(cur['fp'])}<br>(误报预警)"],
                [f"FN = {int(cur['fn'])}<br>(漏报高危!)", f"TP = {int(cur['tp'])}<br>(成功捕获高危)"],
            ]
            fig_cm = go.Figure(
                go.Heatmap(
                    z=cm_z,
                    x=["预测：低危达标 (0)", "预测：高危未达标 (1)"],
                    y=["真实：低危达标 (0)", "真实：高危未达标 (1)"],
                    text=cm_txt,
                    texttemplate="%{text}",
                    textfont=dict(size=13),
                    colorscale="Blues",
                    showscale=False,
                )
            )
            fig_cm.update_yaxes(autorange="reversed")
            style_plotly(fig_cm, height=370, title=f"阈值 = {cur['threshold']:.2f} 下的测试集混淆矩阵")
            st.plotly_chart(fig_cm, width="stretch")

        with c2:
            fig_th = go.Figure()
            for col_m, name_m, c_m in [
                ("recall", "召回率 Recall", COLORS["vanilla"]),
                ("specificity", "特异度 Specificity", COLORS["primary"]),
                ("f1", "F1 Score", COLORS["augmented"]),
                ("youden", "约登指数 Youden", COLORS["accent"]),
            ]:
                fig_th.add_trace(go.Scatter(x=grid_df["threshold"], y=grid_df[col_m], mode="lines", name=name_m, line=dict(color=c_m, width=2.6)))
            fig_th.add_vline(x=cur["threshold"], line_color="#1E293B", line_width=2, annotation_text=f"当前阈值 {cur['threshold']:.2f}")
            fig_th.add_vline(x=opt_th, line_dash="dot", line_color=COLORS["accent"], annotation_text="约登最优", annotation_position="bottom right")
            fig_th.update_xaxes(title_text="分类概率截断阈值")
            fig_th.update_yaxes(title_text="评估指标值", range=[0, 1.05])
            style_plotly(fig_th, height=370, title="截断阈值对查全/查准与约登指数的动态影响")
            st.plotly_chart(fig_th, width="stretch")

    with tab3:
        conf = clf["confounding_demo"]
        st.markdown(
            f"""
            <div class="warn-box">
            <b>高级统计思辨 · 识别并修正“教师整群混杂（辛普森悖论）”：</b><br>
            由于原实验是在教师内部按班级分层随机分配 AI 组别，若建模时忽略教师固定效应，朴素逻辑回归给出的 <code>GPTBase</code> 高危优势比 <b>OR = {conf['unadjusted_gptbase_or']} (<i>p</i> = {conf['unadjusted_gptbase_p']})</b>，完全掩盖了无护栏 AI 的伤害！<br>
            一旦正确控制教师、场次与阅卷分层结构（标准实验控制下 <code>GPTBase</code> <b>OR = 1.403, <i>p</i> = 0.0435</b>；进一步控制全学生协变量后 <b>OR = {conf['adjusted_gptbase_or']}</b>），无护栏 AI 增加未达标风险的真实方向得以恢复，而带护栏 <code>GPTTutor</code> 始终保持 <b>OR = {conf['adjusted_gpttutor_or']} (<i>p</i> = {conf['adjusted_gpttutor_p']})</b>，与对照组无异。
            </div>
            """,
            unsafe_allow_html=True,
        )

        or_source = st.radio(
            "选择优势比 OR 模型视图",
            ["课前策略规划逻辑回归 (C2 完整样本参数)", "课中实时预警逻辑回归 (C5 含练习分与自评)"],
            horizontal=True,
        )
        or_raw = clf["glm_or_table_fullsample"] if "课前" in or_source else clf["glm_or_table_inclass"]
        or_df = pd.DataFrame([r for r in or_raw if r["term"] != "(Intercept)"])
        or_df["label"] = or_df["term"].apply(term_to_cn)
        or_df = or_df.sort_values("odds_ratio", ascending=True)

        c1, c2 = st.columns([1.2, 1])
        with c1:
            fig_or = go.Figure()
            fig_or.add_vline(x=1.0, line_dash="dash", line_color="#64748B", annotation_text="无影响基准 OR=1")
            for _, r in or_df.iterrows():
                col_pt = COLORS["vanilla"] if (r["odds_ratio"] > 1 and r["p_value"] < 0.05) else (
                    COLORS["augmented"] if (r["odds_ratio"] < 1 and r["p_value"] < 0.05) else COLORS["muted"]
                )
                fig_or.add_trace(
                    go.Scatter(
                        x=[r["odds_ratio"]],
                        y=[r["label"]],
                        error_x=dict(
                            type="data",
                            symmetric=False,
                            array=[r["or_ci_high"] - r["odds_ratio"]],
                            arrayminus=[r["odds_ratio"] - r["or_ci_low"]],
                        ),
                        mode="markers",
                        marker=dict(size=9, color=col_pt),
                        hovertemplate=f"{r['label']}<br>OR = {r['odds_ratio']:.3f} (95% CI: {r['or_ci_low']:.3f}~{r['or_ci_high']:.3f})<br>p = {r['p_value']:.4f}<extra></extra>",
                        showlegend=False,
                    )
                )
            fig_or.update_xaxes(type="log", title_text="优势比 OR = exp(β)（对数坐标，含 95% CI）")
            style_plotly(fig_or, height=470, title="核心预测因子的优势比 (OR) 森林图（红=促风险，绿=保护因子）")
            st.plotly_chart(fig_or, width="stretch")

        with c2:
            or_disp = or_df[["label", "estimate", "odds_ratio", "or_ci_low", "or_ci_high", "p_value"]].iloc[::-1].copy()
            or_disp["p_value"] = or_disp["p_value"].apply(format_p)
            or_disp.columns = ["预测变量", "回归系数 β", "优势比 OR", "95%CI下界", "95%CI上界", "p值"]
            st.dataframe(or_disp, width="stretch", hide_index=True, height=460)

    with tab4:
        bn = clf["bayesian_network"]
        st.markdown(
            f"""
            <div class="insight-box">
            <b>贝叶斯网络因果结构学习（第 12 讲 <code>bnlearn::hc()</code> + 200 次 Bootstrap）：</b>
            基于 <b>n = {bn['n_obs']}</b> 条完整认知记录，结合时间因果黑名单与 BIC 评分爬山法学习得到学生学习依赖因果网络（DAG），
            并叠加实验因果先验边 <code>AI_Arm → Exam_Risk</code> 用于精准反事实条件概率推断（<code>cpquery</code>，每次逻辑采样 50,000 次）。
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 用 networkx + plotly 绘制分层因果有向无环图 (DAG)
        node_labels = {
            "GPA_Level": "既往 GPA 层次\n(GPA_Level)",
            "Study_Habit": "学习习惯强度\n(Study_Habit)",
            "Parent_Edu": "家长学历\n(Parent_Edu)",
            "AI_Arm": "随机 AI 策略\n(AI_Arm)",
            "Practice_Perf": "Part 2 练习表现\n(Practice_Perf)",
            "Self_Confidence": "主观自信水平\n(Self_Confidence)",
            "Exam_Risk": "Part 3 独立考试高危\n(Exam_Risk)",
        }
        pos = {
            "Parent_Edu": (0.0, 1.8),
            "GPA_Level": (0.0, 0.9),
            "Study_Habit": (0.0, 0.0),
            "AI_Arm": (1.1, 1.85),
            "Self_Confidence": (1.1, 0.1),
            "Practice_Perf": (2.0, 1.0),
            "Exam_Risk": (3.1, 0.95),
        }
        node_colors = {
            "GPA_Level": "#1B365D",
            "Study_Habit": "#3B82F6",
            "Parent_Edu": "#64748B",
            "AI_Arm": "#F39C12",
            "Practice_Perf": "#16A085",
            "Self_Confidence": "#7C3AED",
            "Exam_Risk": "#E0565B",
        }

        fig_dag = go.Figure()
        edges = bn["hybrid_edges"]
        for e in edges:
            x0, y0 = pos[e["from"]]
            x1, y1 = pos[e["to"]]
            is_prior = e["source"] != "BIC爬山法学习边"
            edge_col = "#E0565B" if is_prior else "#334155"
            dash_st = "dot" if is_prior else "solid"
            # 稍微缩短终点以免箭头被节点遮挡
            dx, dy = x1 - x0, y1 - y0
            dist = (dx**2 + dy**2) ** 0.5
            x1_s = x1 - 0.18 * dx / dist
            y1_s = y1 - 0.14 * dy / dist
            fig_dag.add_trace(
                go.Scatter(
                    x=[x0, x1_s],
                    y=[y0, y1_s],
                    mode="lines",
                    line=dict(width=1.8 + 2.5 * e["strength"], color=edge_col, dash=dash_st),
                    hoverinfo="text",
                    text=f"{e['from']} → {e['to']}<br>来源: {e['source']}<br>Bootstrap强度: {e['strength']:.2f}",
                    showlegend=False,
                )
            )
            fig_dag.add_annotation(
                x=x1_s, y=y1_s, ax=x0, ay=y0,
                xref="x", yref="y", axref="x", ayref="y",
                showarrow=True, arrowhead=3, arrowsize=1.3, arrowwidth=1.8, arrowcolor=edge_col,
            )
            # 在边中点标出 Bootstrap 强度
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2 + (0.08 if dy >= 0 else -0.08)
            lbl_e = "先验因果边" if is_prior else f"强度 {e['strength']:.2f}"
            fig_dag.add_annotation(x=mx, y=my, text=lbl_e, showarrow=False, font=dict(size=10, color=edge_col), bgcolor="rgba(255,255,255,0.8)")

        for nd, (nx_p, ny_p) in pos.items():
            fig_dag.add_trace(
                go.Scatter(
                    x=[nx_p],
                    y=[ny_p],
                    mode="markers+text",
                    marker=dict(size=44, color=node_colors[nd], line=dict(color="white", width=2.5)),
                    text=[node_labels[nd]],
                    textposition="bottom center",
                    textfont=dict(size=11, color="#1E293B"),
                    hoverinfo="text",
                    showlegend=False,
                )
            )
        fig_dag.update_xaxes(visible=False, range=[-0.5, 3.6])
        fig_dag.update_yaxes(visible=False, range=[-0.45, 2.25])
        style_plotly(fig_dag, height=430, title="贝叶斯因果网络（DAG）：实线=BIC爬山法学习边（标Bootstrap强度），虚线=实验因果先验边")
        st.plotly_chart(fig_dag, width="stretch")

        # 实时交互式反事实推断查询器
        st.subheader("🔮 实时贝叶斯网络条件概率查询器（基于 R bnlearn::cpquery）")
        q1, q2, q3 = st.columns(3)
        q_gpa = q1.selectbox("给定学生 GPA 水平", ["Low", "Mid", "High"], index=1, format_func=lambda s: {"Low": "低基础 (<0.78)", "Mid": "中基础 (0.78~0.89)", "High": "高基础 (>0.89)"}[s])
        q_hab = q2.selectbox("给定学习习惯", ["Weak", "Strong"], format_func=lambda s: {"Weak": "一般/偏弱", "Strong": "良好 (高作业+规律学习)"}[s])
        q_prac = q3.selectbox("给定 Part 2 练习表现（可选观测证据）", ["Any", "Low", "Mid", "High"], index=3, format_func=lambda s: {"Any": "不限定 (课前先验推断)", "Low": "练习低分 (<35%)", "Mid": "练习中等 (35%~70%)", "High": "练习高分 (≥70%)"}[s])

        p_ctrl = query_bn_prob(bn["interactive_lookup"], q_gpa, q_hab, "Control", q_prac)
        p_base = query_bn_prob(bn["interactive_lookup"], q_gpa, q_hab, "GPT_Base", q_prac)
        p_tut  = query_bn_prob(bn["interactive_lookup"], q_gpa, q_hab, "GPT_Tutor", q_prac)

        m1, m2, m3 = st.columns(3)
        m1.metric("Control (无AI) 独立考试高危概率", f"{p_ctrl*100:.1f}%")
        m2.metric("GPT Base (无护栏) 独立考试高危概率", f"{p_base*100:.1f}%", f"{(p_base - p_ctrl)*100:+.1f} 个百分点", delta_color="inverse")
        m3.metric("GPT Tutor (带护栏) 独立考试高危概率", f"{p_tut*100:.1f}%", f"相对无护栏 {(p_tut - p_base)*100:+.1f} 个百分点", delta_color="inverse")

        st.markdown(
            """
            <div class="warn-box">
            <b>贝叶斯网络最震撼的“隐性高危”洞察：</b>请尝试将上方设置为<b>“中基础 + 练习高分 (≥70%)”</b>——
            同样是练习拿了高分，<b>无 AI 对照组</b>在独立考试中未达标的概率仅有 <b>9.5%</b>（因为真学会了），而<b>无护栏 GPT Base 组</b>的高危概率竟高达 <b>52.0%</b>（超过对照组的 <b>5 倍</b>）！这以概率图模型铁证揭示了：<b>在无护栏 AI 环境中，传统“看平时练习分”的评估机制已经完全失灵！</b>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==============================================================================
# 页面 6：实际应用——AI 教学护栏模拟器与学生风险预警平台
# ==============================================================================
def render_simulator(artifacts: Dict[str, Any]) -> None:
    st.header("🚀 实际应用：AI 教学护栏模拟器与学生风险预警平台")
    reg = artifacts["reg"]
    clf = artifacts["clf"]

    sim_p2 = reg["simulator_models"]["part2_model"]
    sim_p3 = reg["simulator_models"]["part3_model"]
    sim_clf = clf["simulator_clf_model"]
    bn_lookup = clf["bayesian_network"]["interactive_lookup"]

    st.markdown(
        """
        <div class="insight-box">
        <b>应用场景落地：</b>教师或教育管理者在课堂引入大模型前，只需输入目标学生的学业基础与学习习惯画像，系统即可基于 <b>R 拟合的精确回归模型（含二次非线性与交互项）、逻辑回归预警模型及贝叶斯网络</b>，实时仿真该学生在三种 AI 配置策略下的表现，给出<b>量化风险预警与定制化教学护栏干预方案</b>。
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 左侧参数输入，右侧实时仿真输出
    col_in, col_out = st.columns([1, 1.85], gap="large")

    with col_in:
        st.subheader("1. 输入学生画像参数")
        gpa = st.slider("既往 GPA（百分制折算 0.40 ~ 0.99）", 0.45, 0.98, 0.82, 0.01)
        year_num = st.selectbox("所在年级", [9, 10, 11], index=1, format_func=lambda y: f"高{['一','二','三'][y-9]} / {y} 年级")
        math_hw = st.slider("数学作业完成度（1=极少完成 ~ 4=全部完成）", 1, 4, 3)
        wk_study = st.slider("工作日日均自主学习时长（小时）", 0.0, 6.0, 2.0, 0.5)
        enjoy = st.slider("对数学课的喜爱度（0=很讨厌 ~ 4=非常喜欢）", 0, 4, 2)
        edu_parent = st.slider("家长最高学历等级（0 ~ 8，7=大学本科）", 0, 8, 7)
        c_sex, c_tut = st.columns(2)
        female = 1 if c_sex.selectbox("性别", ["男", "女"]) == "女" else 0
        priv_tut = 1 if c_tut.selectbox("是否有校外私教", ["否", "是"]) == "是" else 0

    # 构建三种策略的精确预测结果
    arm_cfgs = [
        ("Control (无AI对照组)", "Control", 0.0, 0.0),
        ("GPT Base (无护栏AI)", "GPT_Base", 1.0, 0.0),
        ("GPT Tutor (带护栏AI)", "GPT_Tutor", 0.0, 1.0),
    ]

    gpa_lvl = "Low" if gpa < 0.7828 else ("Mid" if gpa < 0.8886 else "High")
    study_hab = "Strong" if (math_hw >= 3 and wk_study >= 2) else "Weak"

    sim_rows = []
    for arm_cn, arm_bn, is_base, is_tut in arm_cfgs:
        feat = {
            "GPTBase": is_base,
            "GPTTutor": is_tut,
            "gpa_prev_imp": gpa,
            "weekday_study_win": wk_study,
            "math_hw_completion": math_hw,
            "class_enjoyment": enjoy,
            "female": female,
            "education_parent": edu_parent,
            "private_tutorship": priv_tut,
            "Year_num": year_num,
        }
        p2_res = predict_linear_with_ci(sim_p2, feat)
        p3_res = predict_linear_with_ci(sim_p3, feat)
        clf_res = predict_logit_with_ci(sim_clf, feat)
        bn_p = query_bn_prob(bn_lookup, gpa_lvl, study_hab, arm_bn, "Any")
        sim_rows.append({
            "arm_cn": arm_cn,
            "p2": p2_res["pred"],
            "p2_lo": p2_res["ci_low"],
            "p2_hi": p2_res["ci_high"],
            "p3": p3_res["pred"],
            "p3_lo": p3_res["ci_low"],
            "p3_hi": p3_res["ci_high"],
            "gap": p2_res["pred"] - p3_res["pred"],
            "risk_glm": clf_res["prob"],
            "risk_glm_lo": clf_res["ci_low"],
            "risk_glm_hi": clf_res["ci_high"],
            "risk_bn": bn_p,
        })

    res_ctrl, res_base, res_tut = sim_rows[0], sim_rows[1], sim_rows[2]
    opt_th = sim_clf["opt_threshold"]

    with col_out:
        st.subheader("2. 三种 AI 教学策略实时仿真对比")
        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Control (无AI) 预测独立考试分",
            f"{res_ctrl['p3']*100:.1f}%",
            f"GLM高危概率 {res_ctrl['risk_glm']*100:.1f}%",
            delta_color="off",
        )
        m2.metric(
            "GPT Base (无护栏) 预测独立考试分",
            f"{res_base['p3']*100:.1f}%",
            f"相对无AI {(res_base['p3']-res_ctrl['p3'])*100:+.1f}pp · 高危 {res_base['risk_glm']*100:.1f}%",
            delta_color="normal" if res_base["p3"] >= res_ctrl["p3"] else "inverse",
        )
        m3.metric(
            "GPT Tutor (带护栏) 预测独立考试分",
            f"{res_tut['p3']*100:.1f}%",
            f"相对无护栏 {(res_tut['p3']-res_base['p3'])*100:+.1f}pp · 练习 {res_tut['p2']*100:.1f}%",
            delta_color="normal",
        )

        # 双联对比图：练习分 vs 考试分（含 95% CI） + 高危概率对比
        fig_sim = make_subplots(
            rows=1, cols=2,
            subplot_titles=("预测得分对比：练习分 vs 独立考试分 (含95% CI)", "未达标高危概率：逻辑回归 vs 贝叶斯网络"),
            horizontal_spacing=0.12,
        )
        arms_x = [r["arm_cn"] for r in sim_rows]
        fig_sim.add_trace(
            go.Bar(
                name="Part 2 辅助练习分",
                x=arms_x,
                y=[r["p2"] * 100 for r in sim_rows],
                marker_color="#93C5FD",
                text=[f"{r['p2']*100:.1f}%" for r in sim_rows],
                textposition="outside",
            ),
            row=1, col=1,
        )
        fig_sim.add_trace(
            go.Bar(
                name="Part 3 独立考试分",
                x=arms_x,
                y=[r["p3"] * 100 for r in sim_rows],
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=[(r["p3_hi"] - r["p3"]) * 100 for r in sim_rows],
                    arrayminus=[(r["p3"] - r["p3_lo"]) * 100 for r in sim_rows],
                ),
                marker_color=[ARM_COLOR_MAP[a] for a in arms_x],
                text=[f"{r['p3']*100:.1f}%" for r in sim_rows],
                textposition="outside",
            ),
            row=1, col=1,
        )

        fig_sim.add_trace(
            go.Bar(
                name="逻辑回归 GLM 高危概率",
                x=arms_x,
                y=[r["risk_glm"] * 100 for r in sim_rows],
                marker_color=COLORS["vanilla"],
                text=[f"{r['risk_glm']*100:.1f}%" for r in sim_rows],
                textposition="outside",
            ),
            row=1, col=2,
        )
        fig_sim.add_trace(
            go.Bar(
                name="贝叶斯网络先验高危概率",
                x=arms_x,
                y=[r["risk_bn"] * 100 for r in sim_rows],
                marker_color=COLORS["purple"],
                text=[f"{r['risk_bn']*100:.1f}%" for r in sim_rows],
                textposition="outside",
            ),
            row=1, col=2,
        )
        fig_sim.add_hline(y=opt_th * 100, line_dash="dash", line_color="#1E293B", annotation_text=f"预警线 {opt_th*100:.0f}%", row=1, col=2)
        fig_sim.update_yaxes(range=[0, 105], title_text="百分比 (%)", row=1, col=1)
        fig_sim.update_yaxes(range=[0, 105], title_text="高危概率 (%)", row=1, col=2)
        fig_sim.update_layout(barmode="group")
        style_plotly(fig_sim, height=390)
        st.plotly_chart(fig_sim, width="stretch")

        # 个性化决策建议卡片
        risk_pct = res_base["risk_glm"] * 100
        score_loss = (res_ctrl["p3"] - res_base["p3"]) * 100
        crutch_gap_base = res_base["gap"] * 100

        if res_base["risk_glm"] >= opt_th + 0.15:
            box_cls = "warn-box"
            level_tag = "🔴 极高依赖风险（建议强制启用教学护栏 + 作业过程督导）"
        elif res_base["risk_glm"] >= opt_th:
            box_cls = "warn-box"
            level_tag = "🟠 中高风险预警（禁用直接给答案的通用 AI）"
        else:
            box_cls = "success-box"
            level_tag = "🟢 相对稳健画像（但仍需警惕无护栏 AI 带来的绝对掉分）"

        st.markdown(
            f"""
            <div class="{box_cls}">
            <b>决策建议 · {level_tag}</b><br>
            • 若向该学生开放<b>无护栏 GPT Base</b>，其练习期得分预计虚高至 <b>{res_base['p2']*100:.1f}%</b>，但撤 AI 后独立考试得分将跌落至 <b>{res_base['p3']*100:.1f}%</b>（拐杖落差 <b>{crutch_gap_base:+.1f} 个百分点</b>，相较无 AI 损失 <b>{score_loss:.1f} 个百分点</b>），未达标高危概率为 <b>{risk_pct:.1f}%</b>。<br>
            • 切换为<b>带护栏 GPT Tutor（仅提供分步提示与错因引导、禁止直接给出答案）</b>后，既能保持 <b>{res_tut['p2']*100:.1f}%</b> 的高效练习体验，又能将独立考试得分拉回 <b>{res_tut['p3']*100:.1f}%</b>，避免学习能力受损。<br>
            • <b>配套教学抓手：</b>回归与逻辑回归均证实<b>“数学作业完成度”</b>是最强可干预保护因子（每提升 1 档可降低约 30% 未达标几率，OR=0.70），建议对高危学生配合<b>无 AI 随堂小测 + 分步解题检查</b>，打破“能力错觉”。
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 底部全景：GPA 敏感度扫描曲线
    st.subheader("3. GPA 敏感度仿真曲线：不同学业基础学生在三种 AI 策略下的预期独立考试表现")
    gpa_grid = np.linspace(0.50, 0.98, 49)
    fig_sens = go.Figure()
    for arm_cn, _, is_base, is_tut in arm_cfgs:
        ys = []
        for g in gpa_grid:
            f_tmp = {
                "GPTBase": is_base, "GPTTutor": is_tut, "gpa_prev_imp": float(g),
                "weekday_study_win": wk_study, "math_hw_completion": math_hw,
                "class_enjoyment": enjoy, "female": female, "education_parent": edu_parent,
                "private_tutorship": priv_tut, "Year_num": year_num,
            }
            ys.append(predict_linear_with_ci(sim_p3, f_tmp)["pred"] * 100)
        fig_sens.add_trace(
            go.Scatter(x=gpa_grid, y=ys, mode="lines", name=arm_cn, line=dict(width=3, color=ARM_COLOR_MAP[arm_cn]))
        )
    fig_sens.add_vline(x=gpa, line_dash="dash", line_color="#1E293B", annotation_text=f"当前画像 GPA={gpa:.2f}")
    fig_sens.add_hline(y=30.0, line_dash="dot", line_color="#94A3B8", annotation_text="达标基准线 30%")
    fig_sens.update_xaxes(title_text="学生既往 GPA")
    fig_sens.update_yaxes(title_text="预测 Part 3 独立考试得分率 (%)", range=[0, 85])
    style_plotly(fig_sens, height=380, title="保持其他习惯不变，既往 GPA 从 0.50 到 0.98 变化时的预测考试表现（二次非线性 + 交互效应）")
    st.plotly_chart(fig_sens, width="stretch")
