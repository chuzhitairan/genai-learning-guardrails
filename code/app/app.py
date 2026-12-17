"""
app.py
《统计分析与建模》2026 期末项目交互式原型系统主入口
运行方式：
    streamlit run project_genai_learning/code/app/app.py
"""

from __future__ import annotations

import streamlit as st

from pages_views import (
    render_classification_bn,
    render_eda,
    render_overview,
    render_preprocess_inference,
    render_regression,
    render_simulator,
)
from utils import inject_custom_css, load_all_artifacts, load_clean_datasets

st.set_page_config(
    page_title="AI 教学护栏统计建模与风险预警系统",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()

# 加载数据与 R 统计建模产物
try:
    artifacts = load_all_artifacts()
    df_main, df_all = load_clean_datasets()
except Exception as exc:
    st.error(f"加载建模数据失败：{exc}")
    st.stop()

# 侧边栏导航
with st.sidebar:
    st.markdown("### 🎓 AI 教学护栏统计评估系统")
    st.caption("《统计分析与建模》2026 期末项目原型")
    st.divider()

    nav_options = [
        "🏠 项目概览与 PNAS 复现",
        "📊 数据探索与可视化分析",
        "🧹 数据预处理与统计检验",
        "📈 回归建模、优化与诊断",
        "🎯 分类预警与贝叶斯网络",
        "🚀 应用：AI 教学护栏模拟器",
    ]
    selected_page = st.radio("系统功能导航", nav_options, label_visibility="collapsed")

    st.divider()
    ov = artifacts["eda"]["dataset_overview"]
    st.markdown("**数据与架构摘要**")
    st.markdown(
        f"""
        - **数据来源**：PNAS (2025) 公开实验
        - **数据规模**：0.45 MB（≤10 MB 合规）
        - **主分析样本**：{ov['clean_main_rows']:,} 条 / {ov['n_students_main']} 人
        - **统计建模**：R 4.6.1（第 3~12 讲）
        - **原型系统**：Python Streamlit + Plotly
        """
    )
    st.divider()
    st.caption("提示：所有统计参数、p值、AIC、ROC与贝叶斯网络推断均由 R 脚本离线严格拟合导出，前端实时渲染与交互仿真。")

# 页面路由
if selected_page == nav_options[0]:
    render_overview(artifacts, df_main, df_all)
elif selected_page == nav_options[1]:
    render_eda(artifacts, df_main, df_all)
elif selected_page == nav_options[2]:
    render_preprocess_inference(artifacts, df_main, df_all)
elif selected_page == nav_options[3]:
    render_regression(artifacts, df_main)
elif selected_page == nav_options[4]:
    render_classification_bn(artifacts)
else:
    render_simulator(artifacts)
