"""
utils.py
加载 R 统计建模产物与清洗数据，提供产品级学术视觉主题、防重叠 Plotly 排版工具与精确统计预测引擎。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import streamlit as st

# 定位项目根目录
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "code" / "artifacts"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# 统一配色方案（高级学术清爽风）
COLORS = {
    "primary": "#1B365D",       # 深海学术蓝
    "secondary": "#2563EB",     # 明亮蓝
    "control": "#475569",       # 对照组：沉稳岩灰蓝
    "vanilla": "#DC2626",       # GPT Base（无护栏）：警示红
    "augmented": "#0D9488",     # GPT Tutor（带护栏）：护栏青绿
    "accent": "#D97706",        # 强调琥珀橙
    "purple": "#7C3AED",        # 进阶紫
    "muted": "#64748B",         # 辅助灰
    "bg_card": "#FFFFFF",       # 纯白卡片
    "bg_page": "#F8FAFC",       # 柔和浅灰页面背景
    "border": "#E2E8F0",        # 细边框
}

ARM_ORDER = [
    "Control (无AI对照组)",
    "GPT Base (无护栏AI)",
    "GPT Tutor (带护栏AI)",
]

ARM_SHORT_MAP = {
    "Control (无AI对照组)": "无AI对照",
    "GPT Base (无护栏AI)": "无护栏 GPT",
    "GPT Tutor (带护栏AI)": "带护栏 Tutor",
    "control": "无AI对照",
    "vanilla": "无护栏 GPT",
    "augmented": "带护栏 Tutor",
    "Control": "无AI对照",
    "GPT_Base": "无护栏 GPT",
    "GPT_Tutor": "带护栏 Tutor",
}

ARM_COLOR_MAP = {
    "Control (无AI对照组)": COLORS["control"],
    "GPT Base (无护栏AI)": COLORS["vanilla"],
    "GPT Tutor (带护栏AI)": COLORS["augmented"],
    "无AI对照": COLORS["control"],
    "无护栏 GPT": COLORS["vanilla"],
    "带护栏 Tutor": COLORS["augmented"],
    "control": COLORS["control"],
    "vanilla": COLORS["vanilla"],
    "augmented": COLORS["augmented"],
    "Control": COLORS["control"],
    "GPT_Base": COLORS["vanilla"],
    "GPT_Tutor": COLORS["augmented"],
}

TERM_CN_MAP = {
    "(Intercept)": "截距项 (Intercept)",
    "GPTBase": "无护栏 AI (GPT Base)",
    "GPTTutor": "带护栏 AI (GPT Tutor)",
    "gpa_prev_raw": "既往 GPA (原始)",
    "gpa_prev_imp": "既往 GPA (0~1)",
    "gpa_10pct": "既往 GPA (每升 0.1)",
    "gpa_c": "中心化既往 GPA",
    "I(gpa_c^2)": "GPA 二次项 (GPA²)",
    "GPTBase:gpa_c": "交互项: GPT Base × GPA",
    "GPTTutor:gpa_c": "交互项: GPT Tutor × GPA",
    "female": "性别 (女性=1)",
    "education_parent": "家长受教育程度",
    "n_household_members": "家庭总人数",
    "n_household_children": "家庭子女数",
    "class_enjoyment": "数学课堂喜爱度",
    "class_participation_likelihood": "课堂互动参与意愿",
    "weekday_study_win": "工作日学习时长(缩尾)",
    "weekend_study_win": "周末学习时长(缩尾)",
    "math_hw_completion": "数学作业完成度",
    "hw_help": "作业获得他人帮助",
    "private_tutorship": "接受校外私教辅导",
    "visit_training_center": "参加课外培训机构",
    "Part2Tot": "Part 2 辅助练习得分率",
    "perceived_learning": "自评学习收获 (1~5)",
    "perceived_performance": "自评考试表现 (1~5)",
    "Year10": "10年级 (对比9年级)",
    "Year11": "11年级 (对比9年级)",
    "Session2": "实验场次 Session 2",
    "Session3": "实验场次 Session 3",
    "Session4": "实验场次 Session 4",
}


def term_to_cn(term: str) -> str:
    return TERM_CN_MAP.get(term, term)


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* 全局浅色柔和画布与大屏友好字号 */
        .stApp {
            background-color: #F8FAFC;
            font-family: "Microsoft YaHei", "PingFang SC", -apple-system, BlinkMacSystemFont, sans-serif;
            color: #0F172A;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3.5rem;
            padding-left: 2.4rem;
            padding-right: 2.4rem;
            max-width: 1380px;
        }
        /* 提升所有正文、标签、表格可读性 */
        p, li, .stMarkdown, div[data-testid="stCaptionContainer"] {
            font-size: 15.5px !important;
            line-height: 1.75 !important;
        }
        div[data-testid="stCaptionContainer"] p {
            font-size: 14px !important;
            color: #475569 !important;
        }
        h1 {
            font-size: 2.05rem !important;
            font-weight: 800 !important;
            color: #0F172A !important;
            letter-spacing: -0.01em;
            margin-bottom: 0.6rem !important;
        }
        h2 {
            font-size: 1.48rem !important;
            font-weight: 700 !important;
            color: #1B365D !important;
            margin-top: 1.4rem !important;
            margin-bottom: 0.75rem !important;
        }
        h3 {
            font-size: 1.2rem !important;
            font-weight: 700 !important;
            color: #1E293B !important;
            margin-top: 1.1rem !important;
            margin-bottom: 0.6rem !important;
        }
        /* Tabs 更大更清晰 */
        button[data-baseweb="tab"] {
            font-size: 15.5px !important;
            font-weight: 600 !important;
            padding: 0.65rem 1.15rem !important;
        }
        /* 顶部英雄横幅 */
        .hero-banner {
            background: linear-gradient(125deg, #0F294A 0%, #1E4976 58%, #0D9488 100%);
            padding: 2rem 2.4rem;
            border-radius: 16px;
            color: #FFFFFF;
            margin-bottom: 1.6rem;
            box-shadow: 0 10px 28px rgba(15, 41, 74, 0.16);
        }
        .hero-banner h1 {
            margin: 0 0 0.65rem 0 !important;
            font-size: 1.95rem !important;
            font-weight: 800 !important;
            color: #FFFFFF !important;
            line-height: 1.3 !important;
        }
        .hero-banner p {
            margin: 0 !important;
            font-size: 16px !important;
            color: rgba(255, 255, 255, 0.93) !important;
            line-height: 1.65 !important;
        }
        .hero-badges {
            margin-top: 1rem;
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
        }
        .hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.28);
            color: #FFFFFF;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 13.5px;
            font-weight: 600;
            backdrop-filter: blur(4px);
        }
        /* 自定义大号 KPI 卡片 */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid var(--accent, #1B365D);
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            height: 100%;
            min-height: 146px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }
        .kpi-label {
            font-size: 14px;
            font-weight: 600;
            color: #475569;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 2rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.15;
            margin-bottom: 0.4rem;
        }
        .kpi-sub {
            font-size: 13.5px;
            font-weight: 600;
            color: var(--subcolor, #64748B);
            line-height: 1.4;
        }
        /* 图表白底卡片容器 */
        .section-spacer {
            height: 0.9rem;
        }
        /* 结论洞察卡片（宽敞易读，绝不拥挤） */
        .insight-box, .warn-box, .success-box {
            padding: 1.2rem 1.45rem;
            border-radius: 12px;
            margin: 1rem 0 1.4rem 0;
            font-size: 15.5px;
            line-height: 1.8;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        }
        .insight-box {
            background-color: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-left: 5px solid #1B365D;
            color: #1E293B;
        }
        .warn-box {
            background-color: #FEF2F2;
            border: 1px solid #FECACA;
            border-left: 5px solid #DC2626;
            color: #7F1D1D;
        }
        .success-box {
            background-color: #F0FDFA;
            border: 1px solid #99F6E4;
            border-left: 5px solid #0D9488;
            color: #134E4A;
        }
        .insight-box ul, .warn-box ul, .success-box ul {
            margin: 0.45rem 0 0 0;
            padding-left: 1.25rem;
        }
        .insight-box li, .warn-box li, .success-box li {
            margin-bottom: 0.4rem;
        }
        /* 原生 st.metric 也同步放大美观 */
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            padding: 1rem 1.15rem;
            border-radius: 12px;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        }
        div[data-testid="stMetricLabel"] p {
            font-size: 14.5px !important;
            font-weight: 600 !important;
            color: #475569 !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.85rem !important;
            font-weight: 800 !important;
            color: #0F172A !important;
        }
        div[data-testid="stMetricDelta"] {
            font-size: 13.5px !important;
        }
        /* 侧边栏精致化 */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        section[data-testid="stSidebar"] .stRadio label p {
            font-size: 15.5px !important;
            font-weight: 600 !important;
            padding: 4px 0;
        }
        .sidebar-brand {
            background: linear-gradient(135deg, #1B365D, #0D9488);
            color: #FFFFFF;
            padding: 1.1rem 1.15rem;
            border-radius: 12px;
            margin-bottom: 0.9rem;
        }
        .sidebar-brand h3 {
            color: #FFFFFF !important;
            font-size: 1.1rem !important;
            margin: 0 0 0.25rem 0 !important;
        }
        .sidebar-brand p {
            color: rgba(255, 255, 255, 0.88) !important;
            font-size: 13px !important;
            margin: 0 !important;
            line-height: 1.45 !important;
        }
        .sidebar-meta {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            font-size: 13.5px;
            line-height: 1.65;
            color: #334155;
        }
        /* 表格字号与留白 */
        div[data-testid="stDataFrame"] {
            background: #FFFFFF;
            border-radius: 10px;
            padding: 4px;
            border: 1px solid #E2E8F0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str, accent: str = "#1B365D", subcolor: str = "#475569") -> None:
    st.markdown(
        f"""
        <div class="kpi-card" style="--accent: {accent}; --subcolor: {subcolor};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_all_artifacts() -> Dict[str, Any]:
    files = {
        "eda": ARTIFACTS_DIR / "01_eda_preprocess.json",
        "inf": ARTIFACTS_DIR / "02_inference_results.json",
        "reg": ARTIFACTS_DIR / "03_regression_results.json",
        "clf": ARTIFACTS_DIR / "04_classification_bn.json",
    }
    out: Dict[str, Any] = {}
    for k, fp in files.items():
        if not fp.exists():
            raise FileNotFoundError(f"缺少 R 统计产物文件：{fp}，请先运行 code/r_modeling/run_all.R")
        with open(fp, "r", encoding="utf-8") as f:
            out[k] = json.load(f)
    return out


@st.cache_data
def load_clean_datasets() -> Tuple[pd.DataFrame, pd.DataFrame]:
    df_main = pd.read_csv(PROCESSED_DIR / "clean_main.csv")
    df_all = pd.read_csv(PROCESSED_DIR / "clean_all.csv")
    return df_main, df_all


def style_plotly(
    fig,
    height: int = 470,
    title: str | None = None,
    legend_pos: str = "bottom",
    show_legend: bool = True,
):
    """
    统一美化 Plotly 图表并从根本上杜绝标题、图例与坐标轴重叠：
    - 标题严格置顶 (y=0.97)，大号深蓝粗体；
    - 图例默认置于底部安全区 (y=-0.22)，永不与标题或顶部数值标签撞车；
    - 坐标轴开启 automargin=True，避免中文长标签截断。
    """
    if legend_pos == "bottom":
        legend_cfg = dict(
            orientation="h",
            yanchor="top",
            y=-0.28,
            xanchor="center",
            x=0.5,
            font=dict(size=13),
            bgcolor="rgba(255,255,255,0)",
        )
        b_margin = 118 if show_legend else 58
        t_margin = 68 if title else 36
    elif legend_pos == "inside_br":
        legend_cfg = dict(
            orientation="v",
            yanchor="bottom",
            y=0.03,
            xanchor="right",
            x=0.98,
            font=dict(size=13),
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor="#E2E8F0",
            borderwidth=1,
        )
        b_margin = 60
        t_margin = 68 if title else 36
    else:
        legend_cfg = dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            font=dict(size=13),
        )
        b_margin = 58
        t_margin = 96 if title else 48

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        showlegend=show_legend,
        title=dict(
            text=f"<b>{title}</b>",
            x=0.02,
            xanchor="left",
            y=0.965,
            yanchor="top",
            font=dict(size=16.5, color="#1B365D"),
        )
        if title
        else None,
        font=dict(
            family="Microsoft YaHei, PingFang SC, sans-serif",
            size=13.5,
            color="#1E293B",
        ),
        margin=dict(l=58, r=32, t=t_margin, b=b_margin),
        legend=legend_cfg,
        hoverlabel=dict(font_size=13.5, bgcolor="#FFFFFF"),
    )
    fig.update_xaxes(
        automargin=True,
        title_standoff=12,
        title_font=dict(size=14, color="#334155"),
        tickfont=dict(size=13, color="#334155"),
        gridcolor="#F1F5F9",
    )
    fig.update_yaxes(
        automargin=True,
        title_font=dict(size=14, color="#334155"),
        tickfont=dict(size=13, color="#334155"),
        gridcolor="#E2E8F0",
    )
    return fig


def _build_design_vector(terms: list[str], features: Dict[str, float]) -> np.ndarray:
    vec = []
    for t in terms:
        if t == "(Intercept)":
            vec.append(1.0)
        elif t == "I(gpa_prev_imp^2)":
            vec.append(features["gpa_prev_imp"] ** 2)
        elif ":" in t:
            a, b = t.split(":")
            vec.append(features[a] * features[b])
        else:
            vec.append(float(features[t]))
    return np.array(vec, dtype=float)


def predict_linear_with_ci(model_spec: Dict[str, Any], features: Dict[str, float]) -> Dict[str, float]:
    """基于 R 导出的精确回归系数与协方差矩阵，计算预测值与 95% 置信区间。"""
    x = _build_design_vector(model_spec["terms"], features)
    beta = np.array(model_spec["coefs"], dtype=float)
    vcov = np.array(model_spec["vcov"], dtype=float)
    pred = float(np.dot(x, beta))
    se_mean = float(math.sqrt(max(float(x @ vcov @ x), 0.0)))
    ci_low = max(0.0, min(1.0, pred - 1.96 * se_mean))
    ci_high = max(0.0, min(1.0, pred + 1.96 * se_mean))
    pred_clipped = max(0.0, min(1.0, pred))
    return {
        "pred": pred_clipped,
        "raw_pred": pred,
        "se": se_mean,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def predict_logit_with_ci(model_spec: Dict[str, Any], features: Dict[str, float]) -> Dict[str, float]:
    """基于 R 导出的精确逻辑回归系数与协方差矩阵，计算高危概率及 95% CI。"""
    x = _build_design_vector(model_spec["terms"], features)
    beta = np.array(model_spec["coefs"], dtype=float)
    vcov = np.array(model_spec["vcov"], dtype=float)
    eta = float(np.dot(x, beta))
    se_eta = float(math.sqrt(max(float(x @ vcov @ x), 0.0)))
    sigmoid = lambda z: 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
    return {
        "prob": sigmoid(eta),
        "ci_low": sigmoid(eta - 1.96 * se_eta),
        "ci_high": sigmoid(eta + 1.96 * se_eta),
        "logit": eta,
    }


def query_bn_prob(
    bn_lookup: list[Dict[str, Any]],
    gpa_level: str,
    study_habit: str,
    ai_arm: str,
    practice_perf: str = "Any",
) -> float:
    for row in bn_lookup:
        if (
            row["GPA_Level"] == gpa_level
            and row["Study_Habit"] == study_habit
            and row["AI_Arm"] == ai_arm
            and row["Practice_Perf"] == practice_perf
        ):
            return float(row["high_risk_prob"])
    return float("nan")


def format_p(p: Any) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "—"
    p = float(p)
    if p < 0.0001:
        return "< 0.0001 ***"
    if p < 0.001:
        return f"{p:.4f} ***"
    if p < 0.01:
        return f"{p:.4f} **"
    if p < 0.05:
        return f"{p:.4f} *"
    return f"{p:.4f}"
