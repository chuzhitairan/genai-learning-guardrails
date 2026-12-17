<div align="center">

# AI 辅助学习的“拐杖效应”：统计建模、因果推断与教学护栏评估系统

**《统计分析与建模》（2026）期末项目 · R 统计建模分析 × Python 交互式评估原型**

[![R](https://img.shields.io/badge/R-4.6.1-276DC3?logo=r&logoColor=white)](https://www.r-project.org/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Prototype](https://img.shields.io/badge/Web%20Prototype-Starlette%20%2B%20Plotly-1E3A5F)](#3-原型系统界面预览)
[![Data Size](https://img.shields.io/badge/Data%20Size-2.85%20MB%20(%E2%89%A410MB)-1D7874)](#4-项目目录结构)
[![License: MIT](https://img.shields.io/badge/License-MIT-B45309.svg)](LICENSE)

</div>

---

## 1. 研究背景、实验设计与分析架构

在中学与高校数学学习中，学生借助 ChatGPT 等生成式 AI 做练习往往能显著提高当堂正确率；但若直接索要完整答案，一旦撤除 AI 进入独立闭卷考试，成绩反而可能低于从未使用 AI 的同学——这种“辅助阶段提分、脱离工具后独立表现回落”的现象被称为“**拐杖效应（Crutch Effect）**”。相对地，通过提示词限制 AI 不直接给出最终答案、改为分步启发式引导的设计，称为“**教学护栏（Guardrails）**”。

### 课堂随机对照实验设计
本项目数据来源于一项覆盖 **943 名高中生、50 个班级、19 位教师、共 4 轮数学课**的课堂随机对照实验（共 3,255 条学生-场次记录）。每节实验课依次包含三个阶段：
1. **Part 1（统一课堂讲授）**：教师向所有班级讲授相同的数学新知识点；
2. **Part 2（分组练习）**：在每位教师所带班级内部按班随机分为三组完成课堂练习——
   - **Control（无 AI 对照组）**：仅查阅纸质教材与笔记独立练习；
   - **GPT Base（无护栏 AI 组）**：可自由使用原版 ChatGPT 提问，能够直接获取完整解答；
   - **GPT Tutor（带护栏 AI 组）**：设置教学护栏，禁止直接给出答案，仅提供分步引导与提示；
3. **Part 3（撤除 AI 闭卷考试）**：练习结束后收回全部 AI 工具与参考资料，全员独立作答同难度新题以检验真实掌握度，并在考后填写主观自评问卷。

### 样本口径与衍生指标
- **主分析样本（普通班 `Honors = 0`）**：44 个普通班（839 名学生，2,898 条有效记录）作为主分析样本；6 个生源基础显著偏高的重点班（`Honors = 1`，356 条记录）单独用于跨群体对照与稳健性验证。
- **AI 拐杖落差（`Part2Tot − Part3Tot`）**：练习得分率减去撤除 AI 后的独立闭卷得分率；正值越大，说明离开 AI 后成绩回落越明显。
- **未达标高危（`Part3Tot < 0.30`）**：实验数学题难度较高，普通班独立闭卷平均得分率仅 **30.9%**（中位数 25%）；以得分率低于 30% 界定未达标高危，既贴近均值水平，又使正负样本分布均衡（高危占 54.4%）。

基于上述实验数据，本项目使用 **R 语言**完成了数据清洗与多重插补、假设检验与方差分析、五组回归模型递进比较（含多层线性混合效应模型 LMM）、多分类器对比预警与贝叶斯因果网络建模，并以 **Python（Starlette + Uvicorn）+ 离线 Plotly / 矢量 SVG** 构建了交互式评估原型系统。

```mermaid
flowchart LR
    A["原始实验数据<br/>3,255 条 × 31 列"] --> B["R 数据清洗与插补<br/>749+ 脏值修复 · mice 插补 · IQR 缩尾"]
    B --> C["R 统计推断<br/>平衡检验 · t/Wilcoxon · 双因素 ANOVA"]
    C --> D["R 回归与混合效应<br/>OLS → AIC → 多项式 → 双层 LMM"]
    C --> E["R 分类与贝叶斯网<br/>GLM(OR/约登) · NB · RF · bnlearn DAG"]
    D --> F["Python 交互评估原型<br/>6 个分析模块 · AI 教学护栏模拟器"]
    E --> F
```

---

## 2. 主要统计分析结果

| 分析模块 | 关键统计指标与主要发现 |
| :--- | :--- |
| **拐杖效应核心估计** | 辅助练习阶段：`GPT Base` 相对对照组提高 **+48.1%**，`GPT Tutor` 提高 **+126.9%**（均 *p* < 0.001）；撤除 AI 独立考试阶段：无护栏 `GPT Base` 相对对照组显著下降 **−16.8%**（班级聚类稳健 *p* = 0.0155），而带教学护栏 `GPT Tutor` 仅变化 **−1.3%**（*p* = 0.747），未出现显著负向效应 |
| **原始问卷脏值清洗** | 检出并修复原始调查问卷中 **749+ 条**真实录入异常（含 `A litttle` 528 条、`Abı` 编码异常、`15-2 min` 漏零、`-` 伪缺失）；对 `gpa_prev` 采用 `mice` PMM 多重插补后，双样本 KS 检验 **D = 0.0063**（*p* = 1.000），插补前后分布一致 |
| **回归模型递进比较 (R1 → R5)** | 在保留教师固定效应的基础上引入班级与学生双层随机截距 **LMM** `(1\|Class) + (1\|student_id)`，使 AIC 从 `−729.6` 降至 **`−922.9`**，条件 **R² = 0.4994**，按学生分组 5 折交叉验证 RMSE 降至 **`0.2101`**；组内相关系数总 **ICC = 18.74%**（似然比检验 χ² = 84.08, *p* < 10⁻¹⁶） |
| **非线性与异质性效应** | 既往 GPA 二次项 `I(GPA²)` 高度显著（β = +2.107, *t* = 7.29, 嵌套 *F* = 19.40, *p* < 0.0001）；交互分析显示中高基础学生在使用无护栏 AI 后的绝对分差更为明显 |
| **分类预警与模型对比** | 按学生 ID 严格执行 80/20 防泄露划分：控制分层随机化结构的课前 AIC 逻辑回归测试集 **AUC = 0.8197**，高于 300 棵树随机森林（**AUC = 0.8098**）；采用训练集约登最优阈值（0.47）后高危召回率升至 **81.37%**；纳入课中练习分与主观自评后，课中预警模型 **AUC = 0.8529** |
| **混杂偏倚与辛普森悖论修正** | 若忽略教师内部整群随机化设计，未校正逻辑回归中 `GPT Base` 的高危 **OR = 1.000**（*p* = 0.997），风险效应被生源差异掩盖；控制教师、阅卷人、年级与场次固定效应后，标准实验规格下 `GPT Base` 高危 **OR = 1.403**（*p* = 0.0435） |
| **贝叶斯因果网络推断** | 借助 `bnlearn::hc()` + 200 次 Bootstrap 与 `cpquery()` 逻辑采样发现“练习高分假象”：中等基础且练习拿高分（≥70%）时，无 AI 对照组独立考试未达标的条件概率为 **9.5%**，而无护栏 `GPT Base` 组高达 **52.0%**（超过对照组的 **5 倍**） |

---

## 3. 原型系统界面预览

交互原型基于 **Python（Starlette + Uvicorn）** 与本地离线 `plotly.min.js` 构建（不依赖外部 CDN），页面中的回归系数、95% 置信区间、ROC 曲线与贝叶斯网络条件概率均直接读取 R 4.6.1 导出结果，共包含 **6 个交互模块**：

| 概览与核心发现（Part 2 → Part 3 落差） | 回归模型递进比较与 5 折交叉验证（三线表 + 图卡） |
| :---: | :---: |
| ![项目概览](docs/screenshots/01_overview.png) | ![回归与混合效应](docs/screenshots/04_regression.png) |
| **贝叶斯因果网络（矢量 DAG）与条件概率查询** | **实际应用：AI 教学护栏决策模拟器** |
| ![贝叶斯因果网络](docs/screenshots/05_bn_dag.png) | ![AI教学护栏模拟器](docs/screenshots/06_simulator.png) |

---

## 4. 项目目录结构

```text
genai-learning-guardrails/
├── data/                                   # 原始与清洗数据合计 2.85 MB（≤10 MB）
│   ├── raw/
│   │   ├── final_data.csv                  # 主教学实验数据集（3,255 行 × 31 列）
│   │   └── gpt_answers_full.csv            # GPT 解题正确率与逻辑/算术错误统计表
│   └── processed/
│       ├── clean_main.csv                  # 主分析样本（普通班 Honors=0，2,898 行）
│       └── clean_all.csv                   # 全样本（含重点班 Honors=1，3,254 行）
├── code/
│   ├── r_modeling/                         # R 语言统计分析与建模脚本（对应第 3~12 讲）
│   │   ├── install_packages.R              # 安装所需 CRAN 扩展包
│   │   ├── _common.R                       # 公共环境与 JSON 导出工具
│   │   ├── 01_preprocess_eda.R             # 脏数据清洗、mice 插补、IQR 缩尾与特征构建
│   │   ├── 02_hypothesis_anova_corr.R      # 分布/平衡检验、t/Wilcoxon、单/双因素 ANOVA 与相关性
│   │   ├── 03_regression_models.R          # 五组回归模型（OLS/AIC/多项式/LMM）、诊断与稳健性检验
│   │   ├── 04_classification_bn.R          # 逻辑回归(OR/约登)、朴素贝叶斯、随机森林与 bnlearn 因果网
│   │   └── run_all.R                       # 顺序执行全部 R 建模脚本（约 20 秒）
│   ├── artifacts/                          # R 统计计算导出的 JSON 结果文件
│   └── app/                                # Python (Starlette + Uvicorn) Web 交互原型
│       ├── requirements.txt                # Python 依赖清单
│       ├── model_engine.py                 # R 产物加载、动态 EDA 聚合与 95% CI 预测引擎
│       ├── server.py                       # 轻量异步服务端（本地离线提供 plotly.min.js）
│       └── static/
│           ├── index.html                  # 六大分析与仿真模块页面结构
│           ├── styles.css                  # 样式表与三线表排版规范
│           └── app.js                      # Plotly 图表、三线表与矢量 DAG 渲染逻辑
├── docs/
│   ├── screenshots/                        # 原型系统界面截图
│   ├── 项目技术报告底稿.md                  # 课程项目技术报告底稿
│   └── 答辩PPT大纲与5分钟视频脚本.md         # 10 分钟答辩大纲、问答准备与视频脚本
├── run_pipeline.ps1                        # Windows PowerShell 顺序运行脚本（R 建模 + 启动原型）
├── start_app.bat                           # Windows 双击启动原型服务端脚本
├── LICENSE                                 # MIT 开源协议
└── README.md                               # 项目说明文档
```

---

## 5. 本地运行说明

### 环境要求
- **R** 4.3+（实测版本 R 4.6.1）
- **Python** 3.10+（实测版本 Python 3.12）

### 命令行运行步骤
```bash
# 1. 安装 R 扩展包（仅首次运行）
Rscript code/r_modeling/install_packages.R

# 2. 安装 Python 依赖（仅首次运行）
pip install -r code/app/requirements.txt

# 3. 运行全部 R 统计分析与建模脚本（约 20 秒，生成 code/artifacts/*.json）
Rscript code/r_modeling/run_all.R

# 4. 启动交互原型系统（自动打开 http://127.0.0.1:8501）
python code/app/server.py
```

> Windows 环境下完成首次依赖安装后，可直接双击根目录的 `start_app.bat` 启动原型系统。

---

## 6. 数据来源与开源协议

- **实验数据来源**：Bastani, H., Bastani, O., Sungu, A., Ge, H., Kabakcı, Ö., & Mariman, R. (2025). *Generative AI without guardrails can harm learning: Evidence from high school mathematics*. **Proceedings of the National Academy of Sciences (PNAS)**, 122(26). Open Data Repository: https://github.com/obastani/GenAICanHarmLearning
- **开源协议**：本项目分析代码、交互原型与文档基于 [MIT License](LICENSE) 开源；原始实验数据的版权与引用归属原数据作者。
