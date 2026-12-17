<div align="center">

# AI 辅助学习的“拐杖效应”：统计建模、因果推断与教学护栏评估系统

**《统计分析与建模》（2026）期末项目 · R 语言全链路统计建模引擎 × Python 学术出版级交互决策原型**

[![R](https://img.shields.io/badge/R-4.6.1-276DC3?logo=r&logoColor=white)](https://www.r-project.org/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Prototype](https://img.shields.io/badge/Web%20Prototype-Starlette%20%2B%20Plotly-1E3A5F)](#3-原型系统界面预览)
[![Data Size](https://img.shields.io/badge/Data%20Size-2.85%20MB%20(%E2%89%A410MB)-1D7874)](#4-项目目录结构)
[![License: MIT](https://img.shields.io/badge/License-MIT-B45309.svg)](LICENSE)

</div>

---

## 1. 项目背景与研究架构

生成式大语言模型（如 ChatGPT）已迅速进入课堂与日常学习，但一个关键问题亟待定量回答：**学生在 AI 辅助下练习成绩的暴涨，究竟是真正内化了知识，还是形成了危险的“认知拐杖（Crutch Effect）”？**

本项目依托大规模高中数学课堂随机对照实验公开数据集（共 **943 名高中生、50 个班级、3,255 条学生-场次观测**），基于 **R 语言**自主构建涵盖数据治理、统计推断、五阶回归（含多层混合效应 LMM）、多模型分类预警与贝叶斯因果网络的综合分析管道，并采用 **Python（Starlette + Uvicorn）+ 学术出版级 Web 界面（离线 Plotly + 矢量 SVG）** 落地为交互式教学护栏决策原型系统。

```mermaid
flowchart LR
    A["原始实验数据<br/>3,255 条 × 31 列"] --> B["R 数据质量治理<br/>749+ 脏值修复 · mice 插补 · IQR 缩尾"]
    B --> C["R 统计推断<br/>平衡检验 · t/Wilcoxon · 双因素 ANOVA"]
    C --> D["R 五阶回归建模<br/>OLS → AIC → 多项式 → 双层 LMM"]
    C --> E["R 分类与因果网<br/>GLM(OR/约登) · NB · RF · bnlearn DAG"]
    D --> F["Python 学术交互原型系统<br/>6 大模块 · AI 教学护栏实时模拟器"]
    E --> F
```

---

## 2. 核心研究发现速览

| 研究模块 | 关键统计指标与核心发现 |
| :--- | :--- |
| **拐杖效应核心检验** | 辅助练习阶段：`GPT Base` 相对对照组提升 **+48.1%**，`GPT Tutor` 提升 **+126.9%**（均 *p* < 0.001）；撤除 AI 独立考试阶段：无护栏 `GPT Base` 反比对照组显著下降 **−16.8%**（班级聚类稳健 *p* = 0.0155），而带教学护栏 `GPT Tutor` 仅 **−1.3%**（*p* = 0.747），成功消除学习伤害 |
| **真实脏数据治理** | 排查并修复原始问卷 **749+ 条**真实录入脏值（如 `A litttle` 528 条、`Abı` 乱码、`15-2 min` 漏零、`-` 伪缺失）；`mice` PMM 多重插补 `gpa_prev` 后 KS 检验 **D = 0.0063, *p* = 1.000**，分布零扭曲 |
| **五阶回归进化 (R1 → R5)** | 引入学生与班级双层随机截距的混合效应模型 **LMM `(1|Class) + (1|student_id)`** 将 AIC 从 `−729.6` 大幅优化至 **`−922.9`**，条件 **R² = 0.4994**，按学生分组 5 折交叉验证 RMSE 达全场最优 **`0.2101`**；组内相关系数总 **ICC = 18.74%**（似然比检验 χ² = 84.08, *p* < 10⁻¹⁶） |
| **非线性与异质性** | 二次多项式项 `I(GPA²)` 极显著（β = +2.107, *t* = 7.29, 嵌套 *F* = 19.40, *p* < 0.0001）；交互项提示中高基础学生在使用无护栏 AI 时绝对掉分更明显 |
| **分类预警：可解释反超黑箱** | 严格按学生 ID 80/20 防泄露切分：控制分层随机化后的课内 AIC 逻辑回归测试集 **AUC = 0.8197**，**超越 300 棵树随机森林（AUC = 0.8098）**；约登指数阈值（0.47）优化后高危召回率跃升至 **81.37%**；加入课中练习与主观自评后实时预警 **AUC = 0.8529** |
| **辛普森悖论识别与修正** | 忽略教师内整群随机化设计时，朴素逻辑回归中 `GPT Base` 高危 **OR = 1.000**（完全被混杂掩盖）；控制教师与阅卷分层结构后恢复真实风险方向（标准实验控制下 **OR = 1.403, *p* = 0.0435**） |
| **贝叶斯因果网络推断** | 通过 `bnlearn::hc()` + 200 次 Bootstrap + `cpquery()` 揭示**“练习虚假高分陷阱”**：中基础且练习拿高分（≥70%）时，无 AI 对照组独立考砸高危概率仅 **9.5%**，而无护栏 `GPT Base` 组竟高达 **52.0%**（高出 **5 倍以上**） |

---

## 3. 原型系统界面预览

交互原型系统借鉴 *Our World in Data*、*Distill.pub* 与 LaTeX Booktabs 学术出版规范设计（100% 本地离线提供 `plotly.min.js`，无外网 CDN 依赖），所有统计参数、95% 置信区间、ROC 曲线与贝叶斯网络推断均由 R 统计引擎严格拟合导出，共包含 **6 大功能模块**：

| 核心概览与“拐杖断崖”发现 | 五阶回归模型对比与 5 折交叉验证（LaTeX 三线表 + 学术图卡） |
| :---: | :---: |
| ![项目概览](docs/screenshots/01_overview.png) | ![五阶回归与混合效应](docs/screenshots/04_regression.png) |
| **零交叉矢量贝叶斯因果网络（DAG）与反事实推断** | **实际应用：AI 教学护栏实时决策模拟器** |
| ![贝叶斯因果网络](docs/screenshots/05_bn_dag.png) | ![AI教学护栏模拟器](docs/screenshots/06_simulator.png) |

---

## 4. 项目目录结构

```text
genai-learning-guardrails/
├── data/                                   # 数据总计 2.85 MB（≤10 MB 合规）
│   ├── raw/
│   │   ├── final_data.csv                  # 主教学实验数据集（3,255 行 × 31 列）
│   │   └── gpt_answers_full.csv            # GPT 解题正确率与逻辑/算术错误审计表
│   └── processed/
│       ├── clean_main.csv                  # 主分析样本（普通班 Honors=0，2,898 行）
│       └── clean_all.csv                   # 全样本（含重点班 Honors=1，3,254 行）
├── code/
│   ├── r_modeling/                         # R 语言全链路统计建模脚本（对应课程第 3~12 讲）
│   │   ├── install_packages.R              # 一键安装所需 CRAN 扩展包
│   │   ├── _common.R                       # 公共环境与 JSON 导出工具
│   │   ├── 01_preprocess_eda.R             # 脏数据修复、mice 插补、IQR 缩尾与特征工程
│   │   ├── 02_hypothesis_anova_corr.R      # 分布/平衡检验、t/Wilcoxon、单/双因素 ANOVA 与相关性
│   │   ├── 03_regression_models.R          # 五阶回归（OLS/AIC/多项式/LMM）、诊断与稳健性检验
│   │   ├── 04_classification_bn.R          # 逻辑回归(OR/约登)、朴素贝叶斯、随机森林与 bnlearn 因果网
│   │   └── run_all.R                       # 一键顺序运行全套 R 建模管道（约 20 秒）
│   ├── artifacts/                          # R 统计引擎导出的精确 JSON 结果
│   └── app/                                # Python (Starlette + Uvicorn) 学术出版级 Web 原型
│       ├── requirements.txt                # Python 依赖清单
│       ├── model_engine.py                 # R 产物加载、动态 EDA 聚合与精确 95% CI 预测引擎
│       ├── server.py                       # 轻量异步服务端（本地离线提供 plotly.min.js）
│       └── static/
│           ├── index.html                  # 六大交互分析与决策仿真模块结构
│           ├── styles.css                  # OWID / Distill / Booktabs 学术视觉设计系统
│           └── app.js                      # 出版级 Plotly 图表、三线表与矢量 DAG 渲染器
├── docs/
│   ├── screenshots/                        # 原型系统高清学术风界面截图
│   ├── 项目技术报告底稿.md                  # 完整课程项目技术报告
│   └── 答辩PPT大纲与5分钟视频脚本.md         # 10 分钟答辩大纲、Q&A 小抄与 Video Abstract 脚本
├── run_pipeline.ps1                        # Windows PowerShell 一键全流程（先跑 R 再启原型）
├── start_app.bat                           # Windows 双击快速启动原型系统
├── LICENSE                                 # MIT 开源协议
└── README.md                               # 项目说明文档
```

---

## 5. 快速部署与运行指南

### 环境要求
- **R** 4.3+（本项目实测基于 R 4.6.1）
- **Python** 3.10+（本项目实测基于 Python 3.12）

### 命令行一键运行
```bash
# 1. 安装 R 统计扩展包（仅首次运行）
Rscript code/r_modeling/install_packages.R

# 2. 安装 Python 原型系统依赖（仅首次运行）
pip install -r code/app/requirements.txt

# 3. 运行全套 R 统计分析与建模管道（约 20 秒生成 code/artifacts/*.json）
Rscript code/r_modeling/run_all.R

# 4. 启动学术出版级交互原型系统（自动打开 http://127.0.0.1:8501）
python code/app/server.py
```

> Windows 用户在完成首次依赖安装后，也可直接双击根目录下的 `start_app.bat` 启动原型系统。

---

## 6. 数据来源与开源协议

- **开源数据引用**：Bastani, H., Bastani, O., Sungu, A., Ge, H., Kabakcı, Ö., & Mariman, R. (2025). *Generative AI without guardrails can harm learning: Evidence from high school mathematics*. **Proceedings of the National Academy of Sciences (PNAS)**, 122(26). Open Data Repository: https://github.com/obastani/GenAICanHarmLearning
- **开源协议**：本项目分析脚本、交互原型系统与文档采用 [MIT License](LICENSE) 开源；原始实验数据版权与引用归原数据作者所有。
