"""
utils.py
加载 R 统计建模产物与清洗数据，提供统一学术视觉主题与精确统计预测引擎。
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

# 统一配色方案（学术现代风）
COLORS = {
    "primary": "#1B365D",       # 深海学术蓝
    "secondary": "#3B82F6",     # 亮蓝
    "control": "#4B6584",       # 对照组：沉稳灰蓝
    "vanilla": "#E0565B",       # GPT Base（无护栏）：警示珊瑚红
    "augmented": "#16A085",     # GPT Tutor（带护栏）：护栏翠绿
    "accent": "#F39C12",        # 强调琥珀橙
    "purple": "#7C3AED",        # 进阶紫
    "muted": "#64748B",         # 辅助灰
    "bg_card": "#F8FAFC",       # 浅灰卡片底色
}

ARM_ORDER = [
    "Control (无AI对照组)",
    "GPT Base (无护栏AI)",
    "GPT Tutor (带护栏AI)",
]

ARM_COLOR_MAP = {
    "Control (无AI对照组)": COLORS["control"],
    "GPT Base (无护栏AI)": COLORS["vanilla"],
    "GPT Tutor (带护栏AI)": COLORS["augmented"],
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
    "gpa_10pct": "既往 GPA (每提升 0.1 / 10%)",
    "gpa_c": "中心化既往 GPA",
    "I(gpa_c^2)": "GPA 二次非线性项 (GPA²)",
    "GPTBase:gpa_c": "交互项: GPT Base × GPA",
    "GPTTutor:gpa_c": "交互项: GPT Tutor × GPA",
    "female": "性别 (女性=1)",
    "education_parent": "家长受教育程度",
    "n_household_members": "家庭总人数",
    "n_household_children": "家庭子女数",
    "class_enjoyment": "数学课堂喜爱度 (0~4)",
    "class_participation_likelihood": "课堂互动参与意愿 (0~4)",
    "weekday_study_win": "工作日日均学习时长 (缩尾)",
    "weekend_study_win": "周末日均学习时长 (缩尾)",
    "math_hw_completion": "数学作业完成度 (1~4)",
    "hw_help": "作业获得他人帮助 (=1)",
    "private_tutorship": "接受校外私教辅导 (=1)",
    "visit_training_center": "参加课外培训机构 (=1)",
    "Part2Tot": "Part 2 辅助练习得分率",
    "perceived_learning": "主观自评学习收获 (1~5)",
    "perceived_performance": "主观自评考试表现 (1~5)",
    "Year10": "年级: 10年级 (对比9年级)",
    "Year11": "年级: 11年级 (对比9年级)",
    "Session2": "实验场次: Session 2",
    "Session3": "实验场次: Session 3",
    "Session4": "实验场次: Session 4",
}


def term_to_cn(term: str) -> str:
    return TERM_CN_MAP.get(term, term)


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* 全局字体与留白优化 */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }
        /* 顶部英雄横幅 */
        .hero-banner {
            background: linear-gradient(120deg, #1B365D 0%, #2B547E 55%, #16A085 100%);
            padding: 1.6rem 2rem;
            border-radius: 14px;
            color: #FFFFFF;
            margin-bottom: 1.4rem;
            box-shadow: 0 6px 20px rgba(27, 54, 93, 0.16);
        }
        .hero-banner h1 {
            margin: 0 0 0.45rem 0;
            font-size: 1.75rem;
            font-weight: 700;
            color: #FFFFFF;
            letter-spacing: 0.3px;
        }
        .hero-banner p {
            margin: 0;
            font-size: 0.96rem;
            color: rgba(255, 255, 255, 0.92);
            line-height: 1.55;
        }
        /* 结论洞察卡片 */
        .insight-box {
            background-color: #F0F7FF;
            border-left: 4px solid #1B365D;
            padding: 0.95rem 1.15rem;
            border-radius: 0 10px 10px 0;
            margin: 0.75rem 0 1.1rem 0;
            font-size: 0.93rem;
            line-height: 1.6;
            color: #1E293B;
        }
        .warn-box {
            background-color: #FEF2F2;
            border-left: 4px solid #E0565B;
            padding: 0.95rem 1.15rem;
            border-radius: 0 10px 10px 0;
            margin: 0.75rem 0 1.1rem 0;
            font-size: 0.93rem;
            line-height: 1.6;
            color: #7F1D1D;
        }
        .success-box {
            background-color: #ECFDF5;
            border-left: 4px solid #16A085;
            padding: 0.95rem 1.15rem;
            border-radius: 0 10px 10px 0;
            margin: 0.75rem 0 1.1rem 0;
            font-size: 0.93rem;
            line-height: 1.6;
            color: #064E3B;
        }
        /* KPI 卡片微调 */
        div[data-testid="stMetric"] {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            padding: 0.85rem 1rem;
            border-radius: 10px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        div[data-testid="stMetricLabel"] {
            font-weight: 600;
            color: #475569;
        }
        /* 侧边栏样式 */
        section[data-testid="stSidebar"] {
            background-color: #F8FAFC;
            border-right: 1px solid #E2E8F0;
        }
        .badge-r {
            display: inline-block;
            background: #DBEAFE;
            color: #1E40AF;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 6px;
        }
        .badge-py {
            display: inline-block;
            background: #D1FAE5;
            color: #065F46;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        </style>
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


def style_plotly(fig, height: int = 430, title: str | None = None):
    fig.update_layout(
        template="plotly_white",
        height=height,
        title=dict(text=title, font=dict(size=15, color="#1B365D")) if title else None,
        font=dict(family="Microsoft YaHei, PingFang SC, sans-serif", size=12, color="#1E293B"),
        margin=dict(l=45, r=25, t=52 if title else 30, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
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


def query_bn_prob(bn_lookup: list[Dict[str, Any]], gpa_level: str, study_habit: str, ai_arm: str, practice_perf: str = "Any") -> float:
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
