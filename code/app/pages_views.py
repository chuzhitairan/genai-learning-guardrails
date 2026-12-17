"""
pages_views.py
六大核心交互展示模块（产品级大屏视觉与防重叠排版版本）：
1. 项目概览与核心发现
2. 数据探索与可视化分析
3. 数据预处理与统计检验
4. 回归建模、优化与诊断
5. 分类预警、OR 解读与贝叶斯因果网络
6. 实际应用：AI 教学护栏模拟器与学生风险预警平台
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from utils import (
    ARM_COLOR_MAP,
    ARM_ORDER,
    ARM_SHORT_MAP,
    COLORS,
    format_p,
    predict_linear_with_ci,
    predict_logit_with_ci,
    query_bn_prob,
    render_kpi_card,
    style_plotly,
    term_to_cn,
)


# ==============================================================================
# 页面 1：项目概览与核心发现
# ==============================================================================
def render_overview(artifacts: Dict[str, Any], df_main: pd.DataFrame, df_all: pd.DataFrame) -> None:
    eda = artifacts["eda"]
    reg = artifacts["reg"]
    clf = artifacts["clf"]
    ov = eda["dataset_overview"]
    rep = reg["baseline_fe_ols"]

    st.markdown(
        """
        <div class="hero-banner">
            <h1>AI 辅助学习的“拐杖效应”统计建模与教学护栏评估系统</h1>
            <p>基于大规模高中数学随机对照实验真实数据（n = 3,255） · 探究生成式 AI 在辅助练习与独立考试中的双面效应，并构建可落地的学生依赖风险预警与教学护栏决策平台。</p>
            <div class="hero-badges">
                <span class="hero-badge">📊 底层统计引擎：R 4.6.1 (lm / lmer / glm / e1071 / bnlearn)</span>
                <span class="hero-badge">💻 交互原型前端：Python Streamlit + Plotly</span>
                <span class="hero-badge">🎯 双任务覆盖：五阶回归 + 多模型分类预警 + 贝叶斯因果网络</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 顶排 5 张大号彩色 KPI 卡片
    c1, c2, c3, c4, c5 = st.columns(5, gap="medium")
    with c1:
        render_kpi_card(
            "主分析有效样本",
            f"{ov['clean_main_rows']:,} 条",
            f"{ov['n_students_main']} 名学生 · {ov['n_classes_main']} 个普通班",
            accent=COLORS["primary"],
        )
    with c2:
        render_kpi_card(
            "GPT Base 练习提升",
            f"+{rep['part2_gptbase_rel_pct']}%",
            "相对对照组基准 (p < 0.001)",
            accent=COLORS["secondary"],
            subcolor="#1D4ED8",
        )
    with c3:
        render_kpi_card(
            "GPT Tutor 练习提升",
            f"+{rep['part2_gpttutor_rel_pct']}%",
            "相对对照组基准 (p < 0.001)",
            accent=COLORS["augmented"],
            subcolor="#0F766E",
        )
    with c4:
        render_kpi_card(
            "无护栏组撤AI考试变化",
            f"{rep['part3_gptbase_rel_pct']}%",
            "显著受损 (聚类稳健 p = 0.0155)",
            accent=COLORS["vanilla"],
            subcolor="#B91C1C",
        )
    with c5:
        render_kpi_card(
            "带护栏组撤AI考试变化",
            f"{rep['part3_gpttutor_rel_pct']}%",
            "护栏有效，与对照无显著差异",
            accent=COLORS["augmented"],
            subcolor="#0F766E",
        )

    st.markdown(
        """
        <div class="insight-box">
        <b>核心研究问题：</b>当学生使用 ChatGPT 等生成式 AI 辅助练习时，短期正确率的大幅跃升究竟源自<b>真实知识内化</b>，还是依赖外部答案产生的<b>“认知拐杖（Crutch Effect）”</b>？
        本项目依托大规模随机对照实验数据，以 <b>R 语言</b>构建从真实脏数据清洗、假设检验与双因素 ANOVA、多层混合效应回归（LMM）、逻辑回归与约登阈值优化到贝叶斯因果网络（DAG）的完整统计分析链路，并落地为交互式教学护栏评估系统。
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 中部双图：防重叠“拐杖断崖”斜率图 + 主观自我感知图
    col_l, col_r = st.columns([1.22, 1], gap="large")
    gs_df = pd.DataFrame(eda["group_stats_main"])

    with col_l:
        fig_slope = go.Figure()
        # 右侧三个终点（32.1%, 31.6%, 28.7%）非常接近，采用精确错位注释彻底避免文字重叠
        right_label_y = {
            "Control (无AI对照组)": 36.5,
            "GPT Tutor (带护栏AI)": 31.4,
            "GPT Base (无护栏AI)": 25.0,
        }
        left_label_shift = {
            "Control (无AI对照组)": -20,
            "GPT Base (无护栏AI)": 18,
            "GPT Tutor (带护栏AI)": 18,
        }

        for _, row in gs_df.iterrows():
            grp = row["group"]
            short_name = ARM_SHORT_MAP[grp]
            color = ARM_COLOR_MAP[grp]
            y_p2 = row["part2_mean"] * 100
            y_p3 = row["part3_mean"] * 100

            fig_slope.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[y_p2, y_p3],
                    mode="lines+markers",
                    name=grp,
                    line=dict(color=color, width=4.2),
                    marker=dict(size=13, color=color, line=dict(color="white", width=2.5)),
                    hovertemplate=f"<b>{grp}</b><br>阶段: %{{x}}<br>平均得分率: %{{y:.1f}}%<extra></extra>",
                )
            )
            # 左侧标注
            fig_slope.add_annotation(
                x=0,
                y=y_p2,
                text=f"<b>{y_p2:.1f}%</b>",
                showarrow=False,
                xshift=-12,
                yshift=left_label_shift[grp],
                xanchor="right",
                font=dict(size=13.5, color=color),
            )
            # 右侧防重叠引导注释
            fig_slope.add_annotation(
                x=1,
                y=y_p3,
                ax=1.12,
                ay=right_label_y[grp],
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                text=f"<b>{short_name}: {y_p3:.1f}%</b>",
                xanchor="left",
                showarrow=True,
                arrowhead=0,
                arrowwidth=1.4,
                arrowcolor=color,
                font=dict(size=13, color=color),
            )

        fig_slope.update_xaxes(
            tickmode="array",
            tickvals=[0, 1],
            ticktext=["Phase 2：辅助练习阶段", "Phase 3：撤AI独立考试"],
            range=[-0.22, 1.60],
            showgrid=False,
        )
        fig_slope.update_yaxes(title_text="平均得分率 (%)", range=[16, 78])
        style_plotly(fig_slope, height=460, title="核心发现：“拐杖断崖”——练习期暴涨 vs 独立考试表现")
        st.plotly_chart(fig_slope, width="stretch")

    with col_r:
        fig_perc = go.Figure()
        metrics_x = ["自评学习收获", "自评考试表现", "自评练习价值"]
        for _, row in gs_df.iterrows():
            grp = row["group"]
            fig_perc.add_trace(
                go.Bar(
                    name=ARM_SHORT_MAP[grp],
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
                    textfont=dict(size=12.5),
                )
            )
        fig_perc.update_layout(barmode="group", bargap=0.26, bargroupgap=0.08)
        fig_perc.update_yaxes(title_text="问卷均分（1~5 分）", range=[0, 4.1])
        style_plotly(fig_perc, height=460, title="心理陷阱：学生主观自我感知（能力错觉）")
        st.plotly_chart(fig_perc, width="stretch")

    # 下部双卡片：三机制剖析 + 本项目核心亮点
    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        gpt_err = eda["gpt_error_summary"]
        g_ctrl, g_base = eda["group_stats_main"][0], eda["group_stats_main"][1]
        st.markdown("### 为什么无护栏 GPT Base 会伤害学习？")
        st.markdown(
            f"""
            <div class="warn-box">
            <ul>
                <li><b>认知卸载（Cognitive Offloading）：</b>无护栏组练习分从 {g_ctrl['part2_mean']*100:.1f}% 跃升至 {g_base['part2_mean']*100:.1f}%，但撤 AI 后独立考试反而跌至 <b>{g_base['part3_mean']*100:.1f}%</b>（显著低于对照组 {g_ctrl['part3_mean']*100:.1f}%），思考过程被外包。</li>
                <li><b>幻觉误导（GPT 自身解题错误）：</b>审计 <code>gpt_answers_full.csv</code>（{gpt_err['n_problems']} 题 × 10 次采样）发现，原版 GPT 平均正确率仅 <b>{gpt_err['avg_accuracy_pct']}%</b>，高达 <b>{gpt_err['problems_with_any_error_pct']}%</b> 的题目出现过逻辑或算术错误。</li>
                <li><b>能力错觉（Illusion of Competence）：</b>无护栏组实考最差，主观自评表现（{g_base['perceived_perf_mean']:.2f}）却高于对照组（{g_ctrl['perceived_perf_mean']:.2f}），能力错觉指数由 <b>{g_ctrl['illusion_gap_mean']:+.3f}</b> 反转为 <b>{g_base['illusion_gap_mean']:+.3f}</b>。</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_b:
        best_reg = reg["model_comparison"][-1]
        best_clf = clf["model_comparison"][2]
        inclass_clf = clf["model_comparison"][-1]
        st.markdown("### 本项目统计建模全景亮点")
        st.markdown(
            f"""
            <div class="success-box">
            <ul>
                <li><b>真实脏数据治理：</b>排查修复原始实验问卷 749+ 条拼写/乱码/伪缺失（如 <code>A litttle</code>、<code>Abı</code>、<code>15-2 min</code>），<code>mice</code> 插补后 KS 检验 <i>p</i> = 1.000。</li>
                <li><b>五阶回归进阶（第 9、11 讲）：</b>双层混合效应模型 LMM 将 AIC 从 -729.6 大幅优化至 <b>{best_reg['aic']}</b>，条件 R² 达 <b>{best_reg['r_squared']}</b>，总组内相关系数 ICC = <b>{reg['r5_lmm_details']['icc_total_pct']}%</b>。</li>
                <li><b>可解释分类反超黑箱（第 10 讲）：</b>课内逻辑回归测试集 AUC 达 <b>{best_clf['auc']}</b>（超越随机森林 0.8098），约登阈值优化后召回率 <b>{best_clf['recall']*100:.1f}%</b>；课中实时预警达 <b>{inclass_clf['auc']}</b>。</li>
                <li><b>贝叶斯因果网（第 12 讲）：</b>揭示“练习虚假高分陷阱”——中基础且练习拿高分时，对照组考砸仅 <b>9.5%</b>，而无护栏 GPT 组高达 <b>52.0%</b>！</li>
            </ul>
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

    # 顶部筛选面板
    f1, f2, f3 = st.columns([1.4, 1, 1], gap="medium")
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

    dff["arm_short"] = dff["arm_label"].map(ARM_SHORT_MAP)
    short_order = ["无AI对照", "无护栏 GPT", "带护栏 Tutor"]
    st.caption(f"当前视图样本：**{len(dff):,}** 条观测 ｜ **{dff['student_id'].nunique()}** 名独立学生 ｜ **{dff['Class'].nunique()}** 个班级")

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

        c1, c2 = st.columns(2, gap="large")
        with c1:
            fig_vio = px.violin(
                dff.dropna(subset=[sel_col]),
                x="arm_short",
                y=sel_col,
                color="arm_short",
                box=True,
                points=False,
                category_orders={"arm_short": short_order},
                color_discrete_map=ARM_COLOR_MAP,
                labels={"arm_short": "实验分组", sel_col: sel_label},
            )
            style_plotly(fig_vio, height=460, title=f"{sel_label} · 小提琴与箱线图", show_legend=False)
            st.plotly_chart(fig_vio, width="stretch")

        with c2:
            fig_hist = px.histogram(
                dff.dropna(subset=[sel_col]),
                x=sel_col,
                color="arm_short",
                barmode="overlay",
                histnorm="probability density",
                opacity=0.45,
                nbins=20,
                category_orders={"arm_short": short_order},
                color_discrete_map=ARM_COLOR_MAP,
                labels={"arm_short": "实验分组", sel_col: sel_label},
            )
            fig_hist.update_yaxes(title_text="概率密度")
            style_plotly(fig_hist, height=460, title=f"{sel_label} · 密度分布叠加对比")
            st.plotly_chart(fig_hist, width="stretch")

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
            <b>可视化核心结论：</b>
            <ul>
                <li><b>练习阶段（Part 2）强烈分化：</b>带护栏 Tutor 中位数达 0.80，无护栏 GPT 居中，对照组集中在低分段；</li>
                <li><b>独立考试（Part 3）发生反转：</b>无护栏 GPT 组整体分布左移、均分跌至三组最低（0.287），高分段尾部明显变薄；</li>
                <li><b>AI 拐杖落差（Part2 − Part3）：</b>仅无 AI 对照组均值为负（-0.038，实现练习→考试正增长）；带护栏 Tutor 虽有练习助推，但守住了独立考试底线（0.316 ≈ 对照组 0.321）。</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab2:
        tier_df = pd.DataFrame(eda["tier_arm_stats"])
        c1, c2 = st.columns(2, gap="large")
        with c1:
            fig_het = go.Figure()
            for arm in ARM_ORDER:
                sub = tier_df[tier_df["arm_label"] == arm]
                fig_het.add_trace(
                    go.Bar(
                        name=ARM_SHORT_MAP[arm],
                        x=sub["gpa_tier"],
                        y=sub["part3_mean"] * 100,
                        error_y=dict(type="data", array=(sub["part3_se"] * 1.96 * 100).tolist(), thickness=1.8),
                        marker_color=ARM_COLOR_MAP[arm],
                        text=[f"<b>{v*100:.1f}%</b>" for v in sub["part3_mean"]],
                        textposition="inside",
                        insidetextanchor="middle",
                        textfont=dict(size=12, color="#FFFFFF"),
                    )
                )
            fig_het.update_layout(barmode="group", bargap=0.22, bargroupgap=0.08)
            fig_het.update_yaxes(title_text="独立考试平均得分率 (%)", range=[0, 68])
            style_plotly(fig_het, height=470, title="不同既往 GPA 基础层次下的独立考试表现（含 95% CI）")
            st.plotly_chart(fig_het, width="stretch")

        with c2:
            hon_rows = []
            for r in eda["group_stats_main"]:
                hon_rows.append({"班级类型": "普通班 (Honors=0)", "实验分组": ARM_SHORT_MAP[r["group"]], "独立考试得分(%)": r["part3_mean"] * 100})
            for r in eda["group_stats_honors"]:
                hon_rows.append({"班级类型": "重点班 (Honors=1)", "实验分组": ARM_SHORT_MAP[r["group"]], "独立考试得分(%)": r["part3_mean"] * 100})
            hon_df = pd.DataFrame(hon_rows)
            fig_hon = px.bar(
                hon_df,
                x="班级类型",
                y="独立考试得分(%)",
                color="实验分组",
                barmode="group",
                text_auto=".1f",
                category_orders={"实验分组": short_order},
                color_discrete_map=ARM_COLOR_MAP,
            )
            fig_hon.update_traces(textposition="outside", textfont=dict(size=13))
            fig_hon.update_layout(bargap=0.3, bargroupgap=0.08)
            fig_hon.update_yaxes(range=[0, 82])
            style_plotly(fig_hon, height=470, title="普通班 vs 重点班（Honors）异质性对比")
            st.plotly_chart(fig_hon, width="stretch")

        sub_sc = dff.sample(min(1200, len(dff)), random_state=42)
        fig_sc = go.Figure()
        for arm in ARM_ORDER:
            s_arm = sub_sc[sub_sc["arm_label"] == arm].dropna(subset=["gpa_prev_imp", "Part3Tot"])
            fig_sc.add_trace(
                go.Scatter(
                    x=s_arm["gpa_prev_imp"],
                    y=s_arm["Part3Tot"],
                    mode="markers",
                    marker=dict(size=5.5, opacity=0.22, color=ARM_COLOR_MAP[arm]),
                    showlegend=False,
                    hoverinfo="skip",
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
                        line=dict(width=3.6, color=ARM_COLOR_MAP[arm]),
                    )
                )
        fig_sc.update_xaxes(title_text="既往 GPA")
        fig_sc.update_yaxes(title_text="Part 3 独立考试得分率", range=[-0.02, 1.05])
        style_plotly(fig_sc, height=450, title="既往 GPA 与独立考试成绩的非线性关系（二次多项式拟合曲线）")
        st.plotly_chart(fig_sc, width="stretch")

        st.markdown(
            """
            <div class="insight-box">
            <b>异质性洞察：</b>
            <ul>
                <li><b>中高基础学生绝对掉分更明显：</b>低基础组存在 0 分地板效应，而中、高基础学生使用无护栏 GPT 后相对对照组下滑幅度更大；</li>
                <li><b>凸曲线非线性加速：</b>GPA &gt; 0.85 后独立考试得分率呈加速上升趋势，直接支持后续回归中引入<b>二次多项式项 I(GPA²)</b>；</li>
                <li><b>重点班稳健一致：</b>在重点班（Honors=1）中，无护栏 GPT 同样表现最差（62.6%），而带护栏 Tutor 反而最高（66.3%）。</li>
            </ul>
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

        # 上下宽屏排版，确保 13x13 热力图与横向排行图都宽敞清透、绝不挤压
        fig_hm = go.Figure(
            data=go.Heatmap(
                z=r_mat,
                x=labels,
                y=labels,
                text=text_mat,
                texttemplate="%{text}",
                textfont=dict(size=11.5),
                colorscale="RdBu_r",
                zmid=0,
                zmin=-1,
                zmax=1,
                colorbar=dict(title="相关系数", thickness=16),
            )
        )
        style_plotly(fig_hm, height=640, title=f"{corr_method}矩阵（* p<0.05, ** p<0.01, *** p<0.001）", show_legend=False)
        fig_hm.update_xaxes(tickangle=35)
        st.plotly_chart(fig_hm, width="stretch")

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
                textfont=dict(size=13),
            )
        )
        fig_rk.add_vline(x=0, line_color="#94A3B8", line_width=1.2)
        fig_rk.update_xaxes(title_text="与 Part 3 独立考试得分率的相关系数", range=[-0.65, 0.72])
        style_plotly(fig_rk, height=480, title="各特征与独立考试成绩的相关性强弱排序", show_legend=False)
        st.plotly_chart(fig_rk, width="stretch")

        st.markdown(
            """
            <div class="insight-box">
            <b>相关性结论：</b>既往 GPA 与独立考试成绩正相关最强（<i>r</i> ≈ +0.55, <i>p</i> &lt; 0.001），其次为练习得分、自评考试表现和数学作业完成度；<b>AI 拐杖落差</b>与独立考试分呈显著强负相关，而自报工作日学习时长略呈负向相关（反映基础偏弱学生花更多时间补课的逆向选择）。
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
        st.subheader("1.1 真实脏数据审计与修复清单（原始实验数据质检）")
        audit_df = pd.DataFrame(eda["dirty_data_audit"])
        audit_df.columns = ["涉及字段", "问题类型", "原始脏值示例", "影响行数", "预处理修复方案"]
        st.dataframe(audit_df, width="stretch", hide_index=True)

        st.markdown(
            """
            <div class="success-box">
            <b>数据质量治理成果：</b>在原始实验表 <code>final_data.csv</code> 中排查出 <b>749+ 条真实录入脏值</b>（包括 Survey Q1 528 条 <code>A litttle</code> 拼写错误、Survey Q2 土耳其语乱码 <code>Abı</code>、Survey Q3 <code>15-2 min</code> 漏零及 <code>-</code> 伪缺失）。通过规范化清洗与有序 Likert 数值映射，成功将原本无法直接建模的 5 项认知问卷转化为结构化分析特征。
            </div>
            """,
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns(2, gap="large")
        with col1:
            st.subheader("1.2 缺失值诊断与 mice PMM 插补验证")
            miss_df = pd.DataFrame(eda["missing_summary"])
            miss_label_map = {
                "gpa_prev": "既往GPA",
                "perceived_learning": "自评收获",
                "perceived_performance": "自评表现",
                "exam_duration_min": "考试用时",
                "perceived_value": "练习价值",
                "time_tradeoff_min": "时间权衡",
            }
            miss_df["cn"] = miss_df["variable"].map(miss_label_map).fillna(miss_df["variable"])
            fig_m = px.bar(
                miss_df,
                x="cn",
                y="missing_pct",
                text=[f"{r['missing_pct']}%" for _, r in miss_df.iterrows()],
                color_discrete_sequence=[COLORS["primary"]],
                labels={"cn": "变量", "missing_pct": "缺失比例 (%)"},
            )
            fig_m.update_traces(textposition="outside", textfont=dict(size=13))
            fig_m.update_yaxes(range=[0, 23])
            style_plotly(fig_m, height=400, title="清洗伪缺失符号后的各变量缺失比例", show_legend=False)
            st.plotly_chart(fig_m, width="stretch")

            imp = eda["imputation_check"]
            st.markdown(
                f"""
                <div class="insight-box">
                <b>gpa_prev 插补分布一致性检验（第 4、5 讲）：</b><br>
                对主样本 {imp['n_imputed_main']} 条 <code>gpa_prev</code> 缺失实施 <code>mice</code> 预测均值匹配（PMM）插补。<br>
                插补前均值 <b>{imp['raw_mean']}</b> (SD={imp['raw_sd']}) vs 插补后 <b>{imp['imp_mean']}</b> (SD={imp['imp_sd']})；<br>
                <b>KS 检验 D = {imp['ks_statistic']}，<i>p</i> = {imp['ks_pvalue']}</b> —— 完全保持原始分布形态！
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col2:
            st.subheader("1.3 异常值检测（1.5 IQR）与缩尾对比")
            out_df = pd.DataFrame(eda["outlier_report"])[
                ["label", "median", "upper_bound", "max_val", "n_outliers_total", "outlier_pct"]
            ]
            out_df.columns = ["变量", "中位数", "IQR上界", "最大值", "异常数", "占比%"]
            st.dataframe(out_df, width="stretch", hide_index=True)

            comp_win = pd.DataFrame({
                "处理状态": ["原始工作日学习时长"] * len(df_main) + ["缩尾后 (上限 6h)"] * len(df_main),
                "小时数": pd.concat([df_main["n_weekday_study_hours"], df_main["weekday_study_win"]], ignore_index=True),
            })
            fig_out = px.box(
                comp_win,
                x="处理状态",
                y="小时数",
                color="处理状态",
                color_discrete_sequence=[COLORS["vanilla"], COLORS["augmented"]],
            )
            style_plotly(fig_out, height=380, title="工作日学习时长极值 (最大13h) 缩尾处理对比", show_legend=False)
            st.plotly_chart(fig_out, width="stretch")

    with tab2:
        st.subheader("2.1 实验前协变量随机化平衡性检验（第 6、7 讲）")
        bal_df = pd.DataFrame(inf["balance_tests"])
        bal_disp = bal_df[["label", "control_mean", "gptbase_mean", "gpttutor_mean", "statistic", "p_value", "balanced"]].copy()
        bal_disp.columns = ["基线协变量", "无AI对照", "无护栏GPT", "带护栏Tutor", "检验统计量", "p值", "平衡性结论"]
        bal_disp["p值"] = bal_disp["p值"].apply(format_p)
        st.dataframe(bal_disp, width="stretch", hide_index=True)

        st.markdown(
            """
            <div class="insight-box">
            <b>平衡性结论：</b>最核心能力基线<b>既往 GPA (<i>p</i> = 0.0986)</b>、性别 (<i>p</i> = 0.823)、课堂喜爱度 (<i>p</i> = 0.867) 与周末学习时长在三组间统计平衡；因整群随机化导致的家长学历、私教比例与作业完成度轻微差异，已在后续多元回归与逻辑回归中作为协变量严格控制。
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
        pw_show.columns = ["指标", "组间对比 (A vs B)", "均值 A", "均值 B", "差值", "t 统计量", "t检验 p值", "Wilcoxon p值", "效应量 d", "显著性"]
        pw_show["t检验 p值"] = pw_show["t检验 p值"].apply(format_p)
        pw_show["Wilcoxon p值"] = pw_show["Wilcoxon p值"].apply(format_p)
        st.dataframe(pw_show, width="stretch", hide_index=True)

        with st.expander("展开查看：正态性检验（Shapiro-Wilk & KS 检验，第 5 讲）与三组高危率比例检验"):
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
        aov_key = st.selectbox("选择要查看的方差分析模型", aov_keys, format_func=lambda k: aov_dict[k]["title"])
        aov_obj = aov_dict[aov_key]
        aov_tbl = pd.DataFrame(aov_obj["table"])
        aov_tbl.columns = ["方差来源 (Term)", "自由度 (Df)", "离差平方和 (Sum Sq)", "均方 (Mean Sq)", "F 值", "Pr(>F)"]
        aov_tbl["Pr(>F)"] = aov_tbl["Pr(>F)"].apply(format_p)
        st.dataframe(aov_tbl, width="stretch", hide_index=True)

        if "levene_F" in aov_obj:
            st.caption(
                f"前提检验补充：Levene 方差齐性检验 F = {aov_obj['levene_F']} (p = {format_p(aov_obj['levene_p'])}) ｜ "
                f"非参数 Kruskal-Wallis 检验 χ² = {aov_obj['kruskal_chi2']} (p = {format_p(aov_obj['kruskal_p'])})"
            )

        c1, c2 = st.columns(2, gap="large")
        with c1:
            tuk_df = pd.DataFrame(aov_dict["oneway_part3"]["tukey"])
            pair_cn = {
                "vanilla-control": "无护栏 GPT vs 无AI对照",
                "augmented-control": "带护栏 Tutor vs 无AI对照",
                "augmented-vanilla": "带护栏 Tutor vs 无护栏 GPT",
            }
            fig_tuk = go.Figure()
            fig_tuk.add_vline(x=0, line_dash="dash", line_color="#94A3B8", line_width=1.5)
            for _, r in tuk_df.iterrows():
                sig_c = COLORS["vanilla"] if r["p_adj"] < 0.05 else COLORS["muted"]
                lbl = pair_cn.get(r["pair"], r["pair"])
                fig_tuk.add_trace(
                    go.Scatter(
                        x=[r["diff"]],
                        y=[lbl],
                        error_x=dict(type="data", symmetric=False, array=[r["upr"] - r["diff"]], arrayminus=[r["diff"] - r["lwr"]], thickness=2.2),
                        mode="markers+text",
                        marker=dict(size=12, color=sig_c),
                        text=[f"  {r['diff']:+.4f} (p={r['p_adj']:.3f})"],
                        textposition="top center",
                        textfont=dict(size=13, color=sig_c),
                        showlegend=False,
                    )
                )
            fig_tuk.update_xaxes(title_text="Part 3 组间均值差及 Tukey 95% 置信区间", range=[-0.085, 0.085])
            style_plotly(fig_tuk, height=430, title="Part 3 独立考试 · Tukey HSD 事后多重比较", show_legend=False)
            st.plotly_chart(fig_tuk, width="stretch")

        with c2:
            tier_df = pd.DataFrame(eda["tier_arm_stats"])
            fig_int = go.Figure()
            for arm in ARM_ORDER:
                sub = tier_df[tier_df["arm_label"] == arm]
                fig_int.add_trace(
                    go.Scatter(
                        x=sub["gpa_tier"],
                        y=sub["part3_mean"] * 100,
                        mode="lines+markers",
                        name=ARM_SHORT_MAP[arm],
                        line=dict(width=3.5, color=ARM_COLOR_MAP[arm]),
                        marker=dict(size=10, line=dict(color="white", width=1.8)),
                    )
                )
            fig_int.update_yaxes(title_text="独立考试平均得分率 (%)", range=[8, 60])
            style_plotly(fig_int, height=430, title="双因素交互作用折线图：AI 分组 × 既往 GPA 层次")
            st.plotly_chart(fig_int, width="stretch")


# ==============================================================================
# 页面 4：回归建模、优化与诊断
# ==============================================================================
def render_regression(artifacts: Dict[str, Any], df_main: pd.DataFrame) -> None:
    st.header("📈 回归建模、优化与诊断（第 9、11 讲 · R 语言引擎）")
    reg = artifacts["reg"]
    mc_df = pd.DataFrame(reg["model_comparison"])
    short_model_names = ["R1 基准OLS", "R2 全协变量", "R3 AIC优化", "R4 多项式交互", "R5 混合LMM"]
    mc_df["short_id"] = short_model_names[: len(mc_df)]

    tab1, tab2, tab3 = st.tabs(["1. 五阶回归模型优化对比", "2. 核心参数解读、LMM 方差分解与稳健性", "3. 回归诊断 4 合 1 图与 VIF 共线性"])

    with tab1:
        st.markdown(
            """
            <div class="insight-box">
            <b>防泄露严谨评估设计：</b>所有交叉验证严格采用<b>按学生 ID 分组 5 折交叉验证（Group 5-Fold CV）</b>，杜绝同一学生跨折泄露。<br>
            从 <b>R1（固定效应基准 OLS）→ R5（双层混合效应模型 LMM）</b>，AIC 从 <b>-729.6</b> 逐级优化至 <b>-922.9</b>，5 折 CV RMSE 持续降至 <b>0.2101</b>，条件 R² 跃升至 <b>0.4994</b>！
            </div>
            """,
            unsafe_allow_html=True,
        )

        disp_mc = mc_df[["model_id", "description", "n_params", "r_squared", "adj_r_squared", "aic", "bic", "cv_rmse", "cv_r2"]].copy()
        disp_mc.columns = ["模型编号", "建模策略说明", "参数量", "R² / 条件R²", "调整R² / 边际R²", "AIC ↓", "BIC ↓", "5折CV RMSE ↓", "5折CV R² ↑"]
        st.dataframe(disp_mc, width="stretch", hide_index=True)

        c1, c2 = st.columns(2, gap="large")
        with c1:
            fig_aic = go.Figure(
                go.Bar(
                    x=mc_df["short_id"],
                    y=mc_df["aic"],
                    marker_color=[COLORS["muted"], COLORS["secondary"], COLORS["primary"], COLORS["purple"], COLORS["augmented"]],
                    text=[f"{v:.1f}" for v in mc_df["aic"]],
                    textposition="outside",
                    textfont=dict(size=13),
                )
            )
            fig_aic.update_yaxes(title_text="AIC 信息准则（越负越优）", range=[-1050, 40])
            style_plotly(fig_aic, height=440, title="模型逐级优化轨迹 · AIC 信息准则持续下降", show_legend=False)
            st.plotly_chart(fig_aic, width="stretch")

        with c2:
            fig_cv = make_subplots(specs=[[{"secondary_y": True}]])
            fig_cv.add_trace(
                go.Scatter(
                    x=mc_df["short_id"],
                    y=mc_df["cv_rmse"],
                    mode="lines+markers+text",
                    name="5折 CV RMSE (左轴↓)",
                    line=dict(color=COLORS["vanilla"], width=3.2),
                    marker=dict(size=10),
                    text=[f"{v:.4f}" for v in mc_df["cv_rmse"]],
                    textposition="top center",
                    textfont=dict(size=12, color=COLORS["vanilla"]),
                ),
                secondary_y=False,
            )
            fig_cv.add_trace(
                go.Scatter(
                    x=mc_df["short_id"],
                    y=mc_df["cv_r2"],
                    mode="lines+markers+text",
                    name="5折 CV R² (右轴↑)",
                    line=dict(color=COLORS["augmented"], width=3.2, dash="dot"),
                    marker=dict(size=10),
                    text=[f"{v:.4f}" for v in mc_df["cv_r2"]],
                    textposition="bottom center",
                    textfont=dict(size=12, color=COLORS["augmented"]),
                ),
                secondary_y=True,
            )
            fig_cv.update_yaxes(title_text="CV RMSE (越小越好)", range=[0.2030, 0.2165], secondary_y=False)
            fig_cv.update_yaxes(title_text="CV R² (越大越好)", range=[0.348, 0.425], secondary_y=True)
            style_plotly(fig_cv, height=460, title="泛化能力对比 · 按学生分组 5 折交叉验证")
            st.plotly_chart(fig_cv, width="stretch")

    with tab2:
        sub_choice = st.radio(
            "选择要深度解读的回归模型系数表",
            [
                "R1: 固定效应基准 OLS (含普通SE vs 班级聚类SE)",
                "R3: AIC 双向逐步回归优化系数",
                "R4: 多项式非线性 (GPA²) 与交互项模型",
                "R5: 多层混合效应模型 LMM (固定效应 + ICC 方差分解)",
                "辅助模型: AI 拐杖落差 (Part2 - Part3) 回归",
            ],
            horizontal=False,
        )

        if sub_choice.startswith("R1"):
            rep = reg["baseline_fe_ols"]
            st.markdown("**Part 2 辅助练习分基准 OLS (`n = 2848`)**")
            t2 = pd.DataFrame(rep["part2_coefs"])
            t2["term"] = t2["term"].apply(term_to_cn)
            t2["p_value"] = t2["p_value"].apply(format_p)
            t2["cluster_p"] = t2["cluster_p"].apply(format_p)
            t2.columns = ["变量", "估计值 β", "普通SE", "t值", "普通p值", "聚类SE", "聚类t值", "聚类p值"]
            st.dataframe(t2, width="stretch", hide_index=True)

            st.markdown("**Part 3 独立考试分基准 OLS (`n = 2848`)**")
            t3 = pd.DataFrame(rep["part3_coefs"])
            t3["term"] = t3["term"].apply(term_to_cn)
            t3["p_value"] = t3["p_value"].apply(format_p)
            t3["cluster_p"] = t3["cluster_p"].apply(format_p)
            t3.columns = ["变量", "估计值 β", "普通SE", "t值", "普通p值", "聚类SE", "聚类t值", "聚类p值"]
            st.dataframe(t3, width="stretch", hide_index=True)

            st.markdown(
                """
                <div class="insight-box">
                <b>定量参数解读：</b>在控制教师、场次、阅卷员、年级和既往 GPA 后，<b>无护栏 GPT Base</b> 使练习分显著提高 <b>+0.137</b>（相对对照组 0.2847 提升 <b>+48.1%</b>），但在撤 AI 独立考试中显著拉低成绩 <b>-0.05435</b>（相对对照组 0.3238 下降 <b>-16.8%</b>，班级聚类稳健 <i>p</i> = 0.0155）；而带护栏 <b>GPT Tutor</b> 练习提升 <b>+126.9%</b>，独立考试系数仅 <b>-0.0043</b>（<i>p</i> = 0.747），成功化解拐杖伤害。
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
                <b>AIC 逐步筛选亮点：</b>双向 AIC 自动剔除了无显著差异的 <code>GPTTutor</code>（印证带护栏组与对照组独立考试无差异），同时保留了显著负向的 <code>GPTBase</code>（β = -0.0375, <i>p</i> = 0.004）及强正向保护因子<b>数学作业完成度（每高 1 档 +3.50 百分点，<i>p</i> &lt; 0.0001）</b>与<b>课堂参与意愿（+1.22 百分点/档）</b>。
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
                <b>多项式与交互项检验（第 11 讲）：</b>嵌套模型 F 检验 <b>F(Δdf={nf['df_diff']}) = {nf['f_stat']}, <i>p</i> {format_p(nf['p_value'])}</b>，极显著拒绝线性假设！
                <ul>
                    <li>二次项 <b>I(GPA²) = +2.107 (<i>t</i> = 7.29, <i>p</i> &lt; 0.0001)</b> 表明学业基础越高，独立解题的边际增益呈凸曲线加速；</li>
                    <li>交互项 <b>GPTBase × GPA = -0.197 (普通 <i>p</i> = 0.049)</b> 提示中高基础学生使用无护栏 AI 时绝对掉分幅度更大。</li>
                </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        elif sub_choice.startswith("R5"):
            lmm = reg["r5_lmm_details"]
            c1, c2 = st.columns([1.3, 1], gap="large")
            with c1:
                fe_df = pd.DataFrame(lmm["fixed_effects"])
                fe_df["term"] = fe_df["term"].apply(term_to_cn)
                fe_df["p_value"] = fe_df["p_value"].apply(format_p)
                fe_df.columns = ["固定效应项", "估计值 β", "标准误 SE", "自由度 df", "t值", "p值"]
                st.dataframe(fe_df, width="stretch", hide_index=True)
            with c2:
                fig_icc = go.Figure(
                    go.Pie(
                        labels=[
                            f"学生个体 ({lmm['icc_student_pct']}%)",
                            f"班级整群 ({lmm['icc_class_pct']}%)",
                            f"场次内残差 ({100 - lmm['icc_total_pct']:.2f}%)",
                        ],
                        values=[lmm["var_student"], lmm["var_class"], lmm["var_resid"]],
                        hole=0.46,
                        textinfo="percent",
                        textfont=dict(size=13.5),
                        marker_colors=[COLORS["primary"], COLORS["accent"], "#CBD5E1"],
                    )
                )
                style_plotly(fig_icc, height=430, title=f"LMM 随机效应方差分解（总 ICC = {lmm['icc_total_pct']}%）")
                st.plotly_chart(fig_icc, width="stretch")

            st.markdown(
                f"""
                <div class="success-box">
                <b>为什么混合效应模型（第 11 讲）比传统普通 OLS 更具统计深度？</b>
                <ul>
                    <li>似然比检验（LMM vs 无随机效应 OLS）：<b>χ² = {lmm['lrt_vs_ols_chi2']}，<i>p</i> &lt; 10⁻¹⁶</b>，多层嵌套相关性极显著；</li>
                    <li>在控制全部固定效应后，仍有 <b>{lmm['icc_total_pct']}%</b> 的残差变异来自<b>学生个体 ({lmm['icc_student_pct']}%)</b> 与<b>班级聚类 ({lmm['icc_class_pct']}%)</b>，将总条件解释力 R² 推升至 <b>{lmm['r2_conditional']}</b>；</li>
                    <li>计入班级随机效应后，<code>GPTBase</code> 系数保持负向 <b>-0.041</b>，Satterthwaite 自由度收敛至班级层级，客观避免普通 OLS 标准误过度乐观。</li>
                </ul>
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

        st.subheader("2.2 稳健性敏感性分析（规程合规性、样本范围与模型设定验证）")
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
                "1. Residuals vs Fitted（线性与零均值）",
                "2. Normal Q-Q Plot（残差正态性）",
                "3. Scale-Location（同方差性检验）",
                "4. Residuals vs Leverage（强影响点 Cook's D）",
            ),
            horizontal_spacing=0.11,
            vertical_spacing=0.17,
        )
        fig_d.add_trace(
            go.Scatter(x=pts["fitted"], y=pts["residuals"], mode="markers", marker=dict(size=5, opacity=0.45, color=COLORS["primary"]), showlegend=False),
            row=1, col=1,
        )
        fig_d.add_hline(y=0, line_dash="dash", line_color=COLORS["vanilla"], row=1, col=1)

        fig_d.add_trace(
            go.Scatter(x=pts["qq_theoretical"], y=pts["qq_sample"], mode="markers", marker=dict(size=5, opacity=0.5, color=COLORS["secondary"]), showlegend=False),
            row=1, col=2,
        )
        q_min, q_max = min(pts["qq_theoretical"]), max(pts["qq_theoretical"])
        fig_d.add_trace(
            go.Scatter(x=[q_min, q_max], y=[q_min, q_max], mode="lines", line=dict(color=COLORS["vanilla"], dash="dash", width=2), showlegend=False),
            row=1, col=2,
        )

        fig_d.add_trace(
            go.Scatter(x=pts["fitted"], y=pts["sqrt_abs_std_res"], mode="markers", marker=dict(size=5, opacity=0.45, color=COLORS["augmented"]), showlegend=False),
            row=2, col=1,
        )

        cooks = np.array(pts["cooks_d"])
        colors_lev = [COLORS["vanilla"] if c > 0.005 else COLORS["primary"] for c in cooks]
        sizes_lev = [8 if c > 0.005 else 5 for c in cooks]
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

        fig_d.update_xaxes(title_text="拟合值 Fitted", row=1, col=1)
        fig_d.update_yaxes(title_text="残差 Residuals", row=1, col=1)
        fig_d.update_xaxes(title_text="理论分位数", row=1, col=2)
        fig_d.update_yaxes(title_text="标准化残差", row=1, col=2)
        fig_d.update_xaxes(title_text="拟合值 Fitted", row=2, col=1)
        fig_d.update_yaxes(title_text="√|标准化残差|", row=2, col=1)
        fig_d.update_xaxes(title_text="杠杆值 Leverage", row=2, col=2)
        fig_d.update_yaxes(title_text="标准化残差", row=2, col=2)

        style_plotly(fig_d, height=740, title="R3 优化模型 · 回归诊断 4 合 1 视图（对应第 9 讲 plot(fit)）", show_legend=False)
        fig_d.update_annotations(font_size=14)
        st.plotly_chart(fig_d, width="stretch")

        c1, c2 = st.columns([1.25, 1], gap="large")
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
                    textfont=dict(size=12.5),
                )
            )
            fig_vif.add_vline(x=5, line_dash="dash", line_color=COLORS["vanilla"], line_width=2)
            fig_vif.add_annotation(
                x=4.85,
                y=len(vif_df) - 1,
                text="<b>警戒线 VIF = 5</b>",
                showarrow=False,
                xanchor="right",
                font=dict(size=12.5, color=COLORS["vanilla"]),
                bgcolor="rgba(255,255,255,0.92)",
                bordercolor=COLORS["vanilla"],
                borderwidth=1,
                borderpad=3,
            )
            fig_vif.update_xaxes(title_text="方差膨胀因子 (VIF)", range=[0, 5.6])
            style_plotly(fig_vif, height=470, title="自变量多重共线性检验（car::vif）", show_legend=False)
            st.plotly_chart(fig_vif, width="stretch")

        with c2:
            st.markdown("### 回归诊断核心统计结论")
            st.markdown(
                f"""
                <div class="insight-box">
                <ul>
                    <li><b>无多重共线性：</b>所有解释变量 VIF 均低于 <b>2.0</b>（远低于警戒阈值 5），参数估计高度稳定。</li>
                    <li><b>异方差检验（Breusch-Pagan）：</b>BP = <b>{diag['bptest_stat']}</b> (<i>p</i> {format_p(diag['bptest_p'])})，因得分率存在 [0, 1] 边界效应呈现出轻微异方差——这从诊断上证明了采用 <b><code>vcovCL</code> 班级聚类稳健标准误</b> 与 <b>LMM 混合效应模型</b> 的必要性。</li>
                    <li><b>无极端强影响点：</b>最大 Cook's D 仅 <b>{diag['max_cook']}</b>（远低于 0.5 警戒线），无单个异常点主导回归结果。</li>
                </ul>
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
        f"分类目标：预测学生撤 AI 后独立考试是否未达标高危（`Part3Tot < 0.30`，低于均值线）｜ "
        f"按学生 ID 80/20 防泄露切分：训练集 **{sp['train_obs']}** 条（{sp['train_students']}人），独立测试集 **{sp['test_obs']}** 条（{sp['test_students']}人，高危率 {sp['test_high_risk_rate']}%）"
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

        c1, c2 = st.columns([1.32, 1], gap="large")
        with c1:
            rocs = clf["roc_curves"]
            roc_specs = [
                ("glm_inclass", "C5: 课中实时预警 GLM (+练习/自评)", COLORS["purple"], "solid"),
                ("glm_step", "C2: 课前 AIC 逻辑回归 (课程核心)", COLORS["augmented"], "solid"),
                ("random_forest", "C4: 随机森林 (扩展对比基准)", COLORS["accent"], "dash"),
                ("naive_bayes", "C3: 朴素贝叶斯 (Laplace=1)", COLORS["secondary"], "dot"),
            ]
            fig_roc = go.Figure()
            fig_roc.add_trace(
                go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="随机基准 (AUC=0.50)", line=dict(color="#94A3B8", dash="dash"))
            )
            for key, label, col, dash_style in roc_specs:
                rc = rocs[key]
                fig_roc.add_trace(
                    go.Scatter(
                        x=rc["fpr"],
                        y=rc["tpr"],
                        mode="lines",
                        name=f"{label} ({rc['auc']:.4f})",
                        line=dict(color=col, width=3.0, dash=dash_style),
                    )
                )
            fig_roc.update_xaxes(title_text="假正例率 FPR (1 - 特异度)")
            fig_roc.update_yaxes(title_text="真正例率 TPR (召回率 / 灵敏度)")
            style_plotly(fig_roc, height=500, title="多模型独立测试集 ROC 曲线对比", legend_pos="inside_br")
            st.plotly_chart(fig_roc, width="stretch")

        with c2:
            st.markdown("### 课内统计模型 vs 扩展黑箱模型：核心思辨")
            st.markdown(
                f"""
                <div class="success-box">
                <ul>
                    <li><b>可解释逻辑回归反超随机森林：</b>在同等课前输入下，正确控制分层随机化的<b>课内 AIC 逻辑回归（AUC = 0.8197）</b>超越 300 棵树的<b>随机森林（AUC = 0.8098）</b>！说明在中等样本量结构化教育数据上，强参数化统计模型泛化更稳且具备清晰 OR 解释。</li>
                    <li><b>似然比检验极显著（第 10 讲）：</b>GLM 相对空模型似然比 <b>χ² = {lrt['chi2']} (df={lrt['df']}, <i>p</i> &lt; 10⁻¹⁶)</b>，McFadden 伪 R² = <b>{lrt['mcfadden_r2']}</b>。</li>
                    <li><b>课中实时预警能力跃升：</b>在课堂练习结束时纳入 <code>Part2Tot</code> 与主观自评后，逻辑回归 AUC 跃升至 <b>0.8529</b>，F1 达 <b>0.7885</b>。</li>
                </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab2:
        grid_df = pd.DataFrame(clf["threshold_grid_glm_step"])
        opt_th = sp["youden_opt_threshold"]

        col_sl, col_btn = st.columns([2.6, 1], gap="medium")
        user_th = col_sl.slider(
            "拖动分类截断阈值（实时观察 C2 优化逻辑回归在测试集上的混淆矩阵与查全/查准权衡）",
            min_value=0.10,
            max_value=0.90,
            value=round(opt_th / 0.02) * 0.02,
            step=0.02,
        )
        col_btn.info(f"训练集约登最优阈值：**{opt_th:.3f}**\n\n教育预警侧重避免漏掉高危学生（提升 Recall）")

        row_idx = (grid_df["threshold"] - user_th).abs().idxmin()
        cur = grid_df.loc[row_idx]

        k1, k2, k3, k4, k5 = st.columns(5, gap="medium")
        k1.metric("准确率 Accuracy", f"{cur['accuracy']*100:.1f}%")
        k2.metric("召回率 Recall", f"{cur['recall']*100:.1f}%")
        k3.metric("精确率 Precision", f"{cur['precision']*100:.1f}%")
        k4.metric("F1 Score", f"{cur['f1']:.4f}")
        k5.metric("约登指数 Youden", f"{cur['youden']:.4f}")

        st.write("")
        c1, c2 = st.columns([1, 1.35], gap="large")
        with c1:
            cm_z = [[int(cur["tn"]), int(cur["fp"])], [int(cur["fn"]), int(cur["tp"])]]
            cm_txt = [
                [f"<b>TN = {int(cur['tn'])}</b><br>正确识别达标", f"<b>FP = {int(cur['fp'])}</b><br>误报预警"],
                [f"<b>FN = {int(cur['fn'])}</b><br>漏报高危!", f"<b>TP = {int(cur['tp'])}</b><br>成功捕获高危"],
            ]
            fig_cm = go.Figure(
                go.Heatmap(
                    z=cm_z,
                    x=["预测：低危达标 (0)", "预测：高危未达标 (1)"],
                    y=["真实：低危达标 (0)", "真实：高危未达标 (1)"],
                    text=cm_txt,
                    texttemplate="%{text}",
                    textfont=dict(size=14.5),
                    colorscale="Blues",
                    showscale=False,
                )
            )
            fig_cm.update_yaxes(autorange="reversed")
            style_plotly(fig_cm, height=440, title=f"阈值 = {cur['threshold']:.2f} 下的测试集混淆矩阵", show_legend=False)
            st.plotly_chart(fig_cm, width="stretch")

        with c2:
            fig_th = go.Figure()
            for col_m, name_m, c_m in [
                ("recall", "召回率 Recall", COLORS["vanilla"]),
                ("specificity", "特异度 Specificity", COLORS["primary"]),
                ("f1", "F1 Score", COLORS["augmented"]),
                ("youden", "约登指数 Youden", COLORS["accent"]),
            ]:
                fig_th.add_trace(go.Scatter(x=grid_df["threshold"], y=grid_df[col_m], mode="lines", name=name_m, line=dict(color=c_m, width=3)))
            fig_th.add_vline(x=cur["threshold"], line_color="#0F172A", line_width=2.2)
            fig_th.add_vline(x=opt_th, line_dash="dot", line_color=COLORS["accent"], line_width=2.2)
            fig_th.add_annotation(
                x=cur["threshold"], y=1.03, text=f"<b>当前 {cur['threshold']:.2f}</b>",
                showarrow=False, xanchor="right", xshift=-6,
                font=dict(size=12, color="#0F172A"), bgcolor="rgba(255,255,255,0.9)",
            )
            fig_th.add_annotation(
                x=opt_th, y=0.08, text=f"<b>约登最优 {opt_th:.2f}</b>",
                showarrow=False, xanchor="left", xshift=8,
                font=dict(size=12, color=COLORS["accent"]), bgcolor="rgba(255,255,255,0.92)",
                bordercolor=COLORS["accent"], borderwidth=1, borderpad=2,
            )
            fig_th.update_xaxes(title_text="分类概率截断阈值")
            fig_th.update_yaxes(title_text="评估指标值", range=[0, 1.12])
            style_plotly(fig_th, height=460, title="截断阈值对查全/查准与约登指数的动态影响")
            st.plotly_chart(fig_th, width="stretch")

    with tab3:
        conf = clf["confounding_demo"]
        st.markdown(
            f"""
            <div class="warn-box">
            <b>高级统计思辨 · 识别并修正“教师整群混杂（辛普森悖论）”：</b><br>
            因实验在教师内部按班级分层随机分配 AI 组别，若建模时忽略教师固定效应，朴素逻辑回归给出的 <code>GPTBase</code> 高危优势比 <b>OR = {conf['unadjusted_gptbase_or']} (<i>p</i> = {conf['unadjusted_gptbase_p']})</b>，无护栏 AI 的风险被完全掩盖！<br>
            正确控制教师、场次与阅卷分层结构后，标准实验控制下 <code>GPTBase</code> 高危 <b>OR = 1.403 (<i>p</i> = 0.0435)</b>（进一步控制全学生协变量后 OR = {conf['adjusted_gptbase_or']}），而带护栏 <code>GPTTutor</code> 始终保持 <b>OR = {conf['adjusted_gpttutor_or']} (<i>p</i> = {conf['adjusted_gpttutor_p']})</b>，与对照组无异。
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

        c1, c2 = st.columns([1.22, 1], gap="large")
        with c1:
            fig_or = go.Figure()
            fig_or.add_vline(x=1.0, line_dash="dash", line_color="#64748B", line_width=1.6, annotation_text="无影响基准 OR=1", annotation_position="top right")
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
                            thickness=2.0,
                        ),
                        mode="markers",
                        marker=dict(size=10, color=col_pt),
                        hovertemplate=f"<b>{r['label']}</b><br>OR = {r['odds_ratio']:.3f} (95% CI: {r['or_ci_low']:.3f}~{r['or_ci_high']:.3f})<br>p = {r['p_value']:.4f}<extra></extra>",
                        showlegend=False,
                    )
                )
            fig_or.update_xaxes(type="log", title_text="优势比 OR = exp(β)（对数坐标，含 95% CI）")
            style_plotly(fig_or, height=540, title="核心因子优势比 (OR) 森林图", show_legend=False)
            st.plotly_chart(fig_or, width="stretch")

        with c2:
            or_disp = or_df[["label", "estimate", "odds_ratio", "or_ci_low", "or_ci_high", "p_value"]].iloc[::-1].copy()
            or_disp["95% CI"] = or_disp.apply(lambda r: f"[{r['or_ci_low']:.2f}, {r['or_ci_high']:.2f}]", axis=1)
            or_disp["p_value"] = or_disp["p_value"].apply(format_p)
            or_disp = or_disp[["label", "estimate", "odds_ratio", "95% CI", "p_value"]]
            or_disp.columns = ["预测变量", "系数 β", "OR", "95% CI", "p值"]
            st.dataframe(or_disp, width="stretch", hide_index=True, height=535)

    with tab4:
        bn = clf["bayesian_network"]
        st.markdown(
            f"""
            <div class="insight-box">
            <b>贝叶斯因果网络结构学习（第 12 讲 <code>bnlearn::hc()</code> + 200 次 Bootstrap）：</b>
            基于 <b>n = {bn['n_obs']}</b> 条完整认知记录，结合时间因果黑名单与 BIC 评分爬山法学习得到学生学习依赖 DAG，并叠加实验因果先验边 <code>AI_Arm → Exam_Risk</code> 执行反事实推断（<code>cpquery</code>，每次逻辑采样 50,000 次）。
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 解析几何零穿模分层坐标：AI_Arm与Practice_Perf齐平走上路，GPA→Exam_Risk走中路，Self_Confidence走下路
        node_cfg = {
            "Parent_Edu":     {"pos": (0.8, 3.85), "title": "家长学历", "sub": "Parent_Edu", "color": "#475569"},
            "GPA_Level":      {"pos": (0.8, 2.00), "title": "既往 GPA 层次", "sub": "GPA_Level", "color": "#1B365D"},
            "Study_Habit":    {"pos": (0.8, 0.35), "title": "学习习惯强度", "sub": "Study_Habit", "color": "#2563EB"},
            "AI_Arm":         {"pos": (3.2, 3.85), "title": "随机 AI 策略", "sub": "AI_Arm", "color": "#D97706"},
            "Practice_Perf":  {"pos": (5.9, 3.85), "title": "Part 2 练习表现", "sub": "Practice_Perf", "color": "#0D9488"},
            "Self_Confidence":{"pos": (3.8, 0.35), "title": "主观自信水平", "sub": "Self_Confidence", "color": "#7C3AED"},
            "Exam_Risk":      {"pos": (8.4, 2.00), "title": "Part 3 考试高危", "sub": "Exam_Risk", "color": "#DC2626"},
        }
        box_w, box_h = 1.65, 0.72

        fig_dag = go.Figure()

        edge_label_offsets = {
            ("GPA_Level", "Exam_Risk"): (-1.35, -0.22),
            ("AI_Arm", "Exam_Risk"): (0.05, -0.24),
            ("AI_Arm", "Practice_Perf"): (0.0, 0.22),
            ("Self_Confidence", "Practice_Perf"): (-0.38, 0.55),
            ("Practice_Perf", "Exam_Risk"): (0.42, 0.16),
            ("GPA_Level", "Self_Confidence"): (-0.32, -0.22),
            ("GPA_Level", "Study_Habit"): (0.48, 0.0),
            ("GPA_Level", "Parent_Edu"): (0.48, 0.0),
            ("Self_Confidence", "Exam_Risk"): (0.28, -0.24),
        }

        for e in bn["hybrid_edges"]:
            u, v = e["from"], e["to"]
            x0, y0 = node_cfg[u]["pos"]
            x1, y1 = node_cfg[v]["pos"]
            dx, dy = x1 - x0, y1 - y0
            # 计算从矩形中心沿方向向量到边框的缩放比例
            scale_x = (box_w / 2 + 0.08) / abs(dx) if abs(dx) > 1e-6 else 1e9
            scale_y = (box_h / 2 + 0.08) / abs(dy) if abs(dy) > 1e-6 else 1e9
            s = min(scale_x, scale_y)
            sx, sy = x0 + dx * s, y0 + dy * s
            ex, ey = x1 - dx * s, y1 - dy * s

            is_prior = e["source"] != "BIC爬山法学习边"
            edge_col = "#DC2626" if is_prior else "#334155"
            width_e = 2.0 if is_prior else (1.8 + 1.8 * e["strength"])

            fig_dag.add_trace(
                go.Scatter(
                    x=[sx, ex],
                    y=[sy, ey],
                    mode="lines",
                    line=dict(width=width_e, color=edge_col, dash="dot" if is_prior else "solid"),
                    hoverinfo="text",
                    text=f"{u} → {v} | {e['source']} | Bootstrap强度: {e['strength']:.2f}",
                    showlegend=False,
                )
            )
            fig_dag.add_annotation(
                x=ex, y=ey, ax=sx, ay=sy,
                xref="x", yref="y", axref="x", ayref="y",
                showarrow=True, arrowhead=3, arrowsize=1.3, arrowwidth=width_e, arrowcolor=edge_col,
            )
            ox, oy = edge_label_offsets.get((u, v), (0.0, 0.18))
            mx, my = (sx + ex) / 2 + ox, (sy + ey) / 2 + oy
            lbl_txt = "实验先验边" if is_prior else f"{e['strength']:.2f}"
            fig_dag.add_annotation(
                x=mx, y=my,
                text=f"<b>{lbl_txt}</b>",
                showarrow=False,
                font=dict(size=11.5, color=edge_col),
                bgcolor="rgba(255,255,255,0.92)",
                bordercolor=edge_col if is_prior else "#CBD5E1",
                borderwidth=1,
                borderpad=3,
            )

        # 再画卡片式节点（矩形 Shape + 居中清晰白色双行文字）
        for nd, info in node_cfg.items():
            cx, cy = info["pos"]
            fig_dag.add_shape(
                type="rect",
                x0=cx - box_w / 2, y0=cy - box_h / 2,
                x1=cx + box_w / 2, y1=cy + box_h / 2,
                fillcolor=info["color"],
                line=dict(color="#FFFFFF", width=2.5),
                layer="above",
            )
            fig_dag.add_annotation(
                x=cx, y=cy,
                text=f"<b>{info['title']}</b><br><span style='font-size:11px;opacity:0.9'>{info['sub']}</span>",
                showarrow=False,
                font=dict(size=13.5, color="#FFFFFF"),
                align="center",
            )

        fig_dag.update_xaxes(visible=False, range=[-0.3, 9.55])
        fig_dag.update_yaxes(visible=False, range=[-0.35, 4.65])
        style_plotly(
            fig_dag,
            height=540,
            title="贝叶斯因果网络（DAG）：实线=BIC爬山法边（标Bootstrap强度），红虚线=实验先验边",
            show_legend=False,
        )
        st.plotly_chart(fig_dag, width="stretch")

        st.subheader("🔮 实时贝叶斯网络条件概率查询器（R bnlearn::cpquery）")
        q1, q2, q3 = st.columns(3, gap="medium")
        q_gpa = q1.selectbox("给定学生 GPA 水平", ["Low", "Mid", "High"], index=1, format_func=lambda s: {"Low": "低基础 (<0.78)", "Mid": "中基础 (0.78~0.89)", "High": "高基础 (>0.89)"}[s])
        q_hab = q2.selectbox("给定学习习惯", ["Weak", "Strong"], format_func=lambda s: {"Weak": "一般/偏弱", "Strong": "良好 (高作业+规律学习)"}[s])
        q_prac = q3.selectbox("给定 Part 2 练习表现（观测证据）", ["Any", "Low", "Mid", "High"], index=3, format_func=lambda s: {"Any": "不限定 (课前先验推断)", "Low": "练习低分 (<35%)", "Mid": "练习中等 (35%~70%)", "High": "练习高分 (≥70%)"}[s])

        p_ctrl = query_bn_prob(bn["interactive_lookup"], q_gpa, q_hab, "Control", q_prac)
        p_base = query_bn_prob(bn["interactive_lookup"], q_gpa, q_hab, "GPT_Base", q_prac)
        p_tut  = query_bn_prob(bn["interactive_lookup"], q_gpa, q_hab, "GPT_Tutor", q_prac)

        st.write("")
        m1, m2, m3 = st.columns(3, gap="medium")
        with m1:
            render_kpi_card("无AI对照 · 独立考试高危概率", f"{p_ctrl*100:.1f}%", "传统纸笔自主练习基线", accent=COLORS["control"])
        with m2:
            render_kpi_card(
                "无护栏 GPT · 独立考试高危概率",
                f"{p_base*100:.1f}%",
                f"相对无AI {(p_base - p_ctrl)*100:+.1f} 个百分点",
                accent=COLORS["vanilla"],
                subcolor="#B91C1C" if p_base > p_ctrl else "#0F766E",
            )
        with m3:
            render_kpi_card(
                "带护栏 Tutor · 独立考试高危概率",
                f"{p_tut*100:.1f}%",
                f"相对无护栏 {(p_tut - p_base)*100:+.1f} 个百分点",
                accent=COLORS["augmented"],
                subcolor="#0F766E" if p_tut <= p_base else "#B91C1C",
            )

        st.markdown(
            """
            <div class="warn-box">
            <b>贝叶斯网络“隐性高危”核心证据：</b>默认设置为<b>“中基础 + 练习高分 (≥70%)”</b>——同样是练习拿了高分，<b>无 AI 对照组</b>独立考试未达标概率仅 <b>9.5%</b>（真学会了），而<b>无护栏 GPT Base 组</b>竟高达 <b>52.0%</b>（超过对照组的 <b>5 倍</b>）！这以概率图模型铁证说明：<b>在无护栏 AI 环境中，传统“看平时练习分”的评估机制已经失灵。</b>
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
        <b>实战决策场景：</b>教师或学校在课堂引入大模型前，只需在左侧配置学生画像，系统即调用 <b>R 拟合的精确回归模型（含二次项与交互项）、逻辑回归模型及贝叶斯网络</b>，实时仿真该学生在三种 AI 配置策略下的表现，并输出<b>量化风险预警与定制化教学护栏建议</b>。
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_in, col_out = st.columns([1, 2.05], gap="large")

    with col_in:
        st.subheader("1. 配置学生画像参数")
        gpa = st.slider("既往 GPA（百分制折算 0.45 ~ 0.98）", 0.45, 0.98, 0.82, 0.01)
        year_num = st.selectbox("所在年级", [9, 10, 11], index=1, format_func=lambda y: f"高{['一','二','三'][y-9]} / {y} 年级")
        math_hw = st.slider("数学作业完成度（1=极少 ~ 4=全完成）", 1, 4, 3)
        wk_study = st.slider("工作日日均自主学习时长（小时）", 0.0, 6.0, 2.0, 0.5)
        enjoy = st.slider("对数学课的喜爱度（0 ~ 4）", 0, 4, 2)
        edu_parent = st.slider("家长最高学历等级（0 ~ 8，7=本科）", 0, 8, 7)
        c_sex, c_tut = st.columns(2)
        female = 1 if c_sex.selectbox("性别", ["男", "女"]) == "女" else 0
        priv_tut = 1 if c_tut.selectbox("校外私教", ["否", "是"]) == "是" else 0

    arm_cfgs = [
        ("无AI对照", "Control", 0.0, 0.0),
        ("无护栏 GPT", "GPT_Base", 1.0, 0.0),
        ("带护栏 Tutor", "GPT_Tutor", 0.0, 1.0),
    ]

    gpa_lvl = "Low" if gpa < 0.7828 else ("Mid" if gpa < 0.8886 else "High")
    study_hab = "Strong" if (math_hw >= 3 and wk_study >= 2) else "Weak"

    sim_rows = []
    for arm_short, arm_bn, is_base, is_tut in arm_cfgs:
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
            "arm_short": arm_short,
            "p2": p2_res["pred"],
            "p2_lo": p2_res["ci_low"],
            "p2_hi": p2_res["ci_high"],
            "p3": p3_res["pred"],
            "p3_lo": p3_res["ci_low"],
            "p3_hi": p3_res["ci_high"],
            "gap": p2_res["pred"] - p3_res["pred"],
            "risk_glm": clf_res["prob"],
            "risk_bn": bn_p,
        })

    res_ctrl, res_base, res_tut = sim_rows[0], sim_rows[1], sim_rows[2]
    opt_th = sim_clf["opt_threshold"]

    with col_out:
        st.subheader("2. 三种 AI 教学策略实时仿真结果")
        m1, m2, m3 = st.columns(3, gap="medium")
        with m1:
            render_kpi_card(
                "无AI对照 · 独立考试分",
                f"{res_ctrl['p3']*100:.1f}%",
                f"GLM 高危概率 {res_ctrl['risk_glm']*100:.1f}%",
                accent=COLORS["control"],
            )
        with m2:
            diff_bc = (res_base["p3"] - res_ctrl["p3"]) * 100
            render_kpi_card(
                "无护栏 GPT · 独立考试分",
                f"{res_base['p3']*100:.1f}%",
                f"较无AI {diff_bc:+.1f}pp · 高危 {res_base['risk_glm']*100:.1f}%",
                accent=COLORS["vanilla"],
                subcolor="#B91C1C" if diff_bc < 0 else "#0F766E",
            )
        with m3:
            diff_tb = (res_tut["p3"] - res_base["p3"]) * 100
            render_kpi_card(
                "带护栏 Tutor · 独立考试分",
                f"{res_tut['p3']*100:.1f}%",
                f"较无护栏 {diff_tb:+.1f}pp · 练习 {res_tut['p2']*100:.1f}%",
                accent=COLORS["augmented"],
                subcolor="#0F766E",
            )

        st.write("")
        g1, g2 = st.columns(2, gap="medium")
        arms_x = [r["arm_short"] for r in sim_rows]
        arms_x_2line = ["无AI<br>对照", "无护栏<br>GPT", "带护栏<br>Tutor"]

        with g1:
            fig_s1 = go.Figure()
            fig_s1.add_trace(
                go.Bar(
                    name="Part 2 练习分",
                    x=arms_x_2line,
                    y=[r["p2"] * 100 for r in sim_rows],
                    marker_color="#93C5FD",
                    text=[f"{r['p2']*100:.1f}%" for r in sim_rows],
                    textposition="outside",
                    textfont=dict(size=12.5),
                )
            )
            fig_s1.add_trace(
                go.Bar(
                    name="Part 3 独立考 (95% CI)",
                    x=arms_x_2line,
                    y=[r["p3"] * 100 for r in sim_rows],
                    error_y=dict(
                        type="data",
                        symmetric=False,
                        array=[(r["p3_hi"] - r["p3"]) * 100 for r in sim_rows],
                        arrayminus=[(r["p3"] - r["p3_lo"]) * 100 for r in sim_rows],
                        thickness=1.8,
                    ),
                    marker_color=[ARM_COLOR_MAP[a] for a in arms_x],
                    text=[f"<b>{r['p3']*100:.1f}%</b>" for r in sim_rows],
                    textposition="inside",
                    insidetextanchor="start",
                    textangle=0,
                    textfont=dict(size=11.5, color="#FFFFFF"),
                )
            )
            fig_s1.update_layout(barmode="group", bargap=0.28, bargroupgap=0.08)
            fig_s1.update_xaxes(tickangle=0)
            fig_s1.update_yaxes(title_text="预测得分率 (%)", range=[0, 110])
            style_plotly(fig_s1, height=445, title="预测得分：练习 vs 独立考试")
            st.plotly_chart(fig_s1, width="stretch")

        with g2:
            fig_s2 = go.Figure()
            fig_s2.add_trace(
                go.Bar(
                    name="逻辑回归 GLM",
                    x=arms_x_2line,
                    y=[r["risk_glm"] * 100 for r in sim_rows],
                    marker_color=COLORS["vanilla"],
                    text=[f"{r['risk_glm']*100:.1f}%" for r in sim_rows],
                    textposition="outside",
                    textfont=dict(size=12.5),
                )
            )
            fig_s2.add_trace(
                go.Bar(
                    name="贝叶斯网络",
                    x=arms_x_2line,
                    y=[r["risk_bn"] * 100 for r in sim_rows],
                    marker_color=COLORS["purple"],
                    text=[f"{r['risk_bn']*100:.1f}%" for r in sim_rows],
                    textposition="outside",
                    textfont=dict(size=12.5),
                )
            )
            # 用图例项展示约登预警线，彻底消除文字压柱子问题
            fig_s2.add_trace(
                go.Scatter(
                    x=arms_x_2line,
                    y=[opt_th * 100] * len(arms_x_2line),
                    mode="lines",
                    name=f"预警线 ({opt_th*100:.0f}%)",
                    line=dict(color="#0F172A", width=2.2, dash="dash"),
                )
            )
            fig_s2.update_layout(barmode="group", bargap=0.28, bargroupgap=0.08)
            fig_s2.update_xaxes(tickangle=0)
            fig_s2.update_yaxes(title_text="未达标高危概率 (%)", range=[0, 112])
            style_plotly(fig_s2, height=445, title="未达标高危概率对比")
            st.plotly_chart(fig_s2, width="stretch")

        # 个性化教学护栏建议卡片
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
            level_tag = "🟢 相对稳健画像（但仍需警惕无护栏 AI 导致的绝对掉分）"

        st.markdown(
            f"""
            <div class="{box_cls}">
            <b>定制化决策建议 · {level_tag}</b>
            <ul>
                <li>若开放<b>无护栏 GPT Base</b>，练习期得分预计虚高至 <b>{res_base['p2']*100:.1f}%</b>，但撤 AI 后独立考试跌落至 <b>{res_base['p3']*100:.1f}%</b>（拐杖落差 <b>{crutch_gap_base:+.1f}pp</b>，相较无 AI 损失 <b>{score_loss:.1f}pp</b>），未达标高危概率 <b>{risk_pct:.1f}%</b>。</li>
                <li>切换为<b>带护栏 GPT Tutor（仅提供分步提示、禁止直接给答案）</b>后，既可保持 <b>{res_tut['p2']*100:.1f}%</b> 的高效练习体验，又可将独立考试拉回 <b>{res_tut['p3']*100:.1f}%</b>。</li>
                <li><b>配套抓手：</b>“数学作业完成度”是最强可干预保护因子（每提升 1 档降低约 30% 未达标几率，OR=0.70），建议结合<b>无 AI 随堂小测 + 分步检查</b>打破能力错觉。</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("3. GPA 敏感度仿真曲线：不同基础学生在三种 AI 策略下的预期独立考试表现")
    gpa_grid = np.linspace(0.50, 0.98, 49)
    fig_sens = go.Figure()
    for arm_short, _, is_base, is_tut in arm_cfgs:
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
            go.Scatter(x=gpa_grid, y=ys, mode="lines", name=arm_short, line=dict(width=3.6, color=ARM_COLOR_MAP[arm_short]))
        )
    fig_sens.add_vline(x=gpa, line_dash="dash", line_color="#0F172A", line_width=2, annotation_text=f"当前 GPA = {gpa:.2f}", annotation_position="top left")
    fig_sens.add_hline(y=30.0, line_dash="dot", line_color="#64748B", line_width=1.8, annotation_text="达标基准线 30%", annotation_position="bottom right")
    fig_sens.update_xaxes(title_text="学生既往 GPA")
    fig_sens.update_yaxes(title_text="预测 Part 3 独立考试得分率 (%)", range=[0, 86])
    style_plotly(fig_sens, height=440, title="固定其他学习习惯，既往 GPA 从 0.50 到 0.98 变化时的预测考试表现（二次非线性 + 交互效应）")
    st.plotly_chart(fig_sens, width="stretch")
