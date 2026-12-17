# AI 辅助学习的“拐杖效应”：统计建模、因果推断与教学护栏评估系统

> 《统计分析与建模》（2026）课程期末项目  
> 基于 **PNAS (2025)** 真实大规模教育随机对照实验数据（Bastani et al.），构建 **R 语言全链路统计建模引擎** × **Python Streamlit 交互式决策原型系统**。

---

## 1. 项目背景与核心问题

生成式人工智能（如 ChatGPT）已迅速融入日常学习，但其在教育场景中的真实效果存在巨大争议：**学生在 AI 辅助下练习分数暴涨，究竟是真正掌握了知识，还是产生了危险的“认知拐杖（Crutch Effect）”？**

本项目基于沃顿商学院 Bastani 等人发表于 *PNAS* (2025) 的高中数学田野随机对照实验公开数据（*Generative AI without guardrails can harm learning: Evidence from high school mathematics*，约 1,000 名高中生、3,255 条学生-场次观测），围绕以下三大核心问题展开系统的统计分析、双任务建模与工程落地：

1. **复现与验证**：严格复现原论文核心因果发现（无护栏 `GPT Base` vs 带教学护栏 `GPT Tutor` vs 传统对照组 `Control`），并通过真实脏数据修复、平衡性检验与多层混合效应模型验证结论稳健性；
2. **双任务统计建模与优化**：
   - **回归模型族**：预测撤除 AI 后的独立考试成绩（`Part3Tot`）与 AI 拐杖落差（`Part2Tot - Part3Tot`），从基准 OLS 逐步优化至 AIC 逐步回归、二次多项式与交互模型，以及双层随机截距线性混合效应模型（LMM）；
   - **分类模型族与概率图模型**：早期预警撤 AI 后独立考试未达标高危学生（`Part3Tot < 0.30`），涵盖逻辑回归（含优势比 OR 定量解读与约登指数最优阈值）、朴素贝叶斯、扩展对比基准随机森林，以及 `bnlearn` 贝叶斯因果网络（DAG 结构学习与反事实概率推断）；
3. **原型系统落地**：开发交互式 **AI 教学护栏模拟器与风险预警平台**，帮助教师在引入 AI 前定量评估不同学生画像下的依赖风险，并给出可落地的护栏干预方案。

---

## 2. 核心研究发现摘要

| 维度 | 核心统计结果 |
| :--- | :--- |
| **PNAS (2025) 精准复现** | 练习阶段：`GPT Base` 相对提升 **+48.1%**，`GPT Tutor` 提升 **+126.9%**；撤 AI 独立考试阶段：`GPT Base` 相对对照组暴跌 **-16.8%**（班级聚类稳健 $p=0.0155$），而带护栏 `GPT Tutor` 仅 **-1.3%**（$p=0.747$，有效消除伤害） |
| **真实脏数据修复与插补** | 排查并修复 PNAS 原始问卷 749+ 条脏值（如 `A litttle` 528 条、`Abı` 乱码、`15-2 min` 漏零、`-` 伪缺失）；`mice` PMM 插补 `gpa_prev` 后 KS 检验 $D=0.0063, p=1.000$ |
| **回归建模进化（R1→R5）** | 双层混合效应模型 LMM `(1\|Class) + (1\|student_id)` 将 AIC 从 `-729.6` 优化至 **`-922.9`**，条件 $R^2$ 达 **`0.4994`**，按学生分组 5 折交叉验证 RMSE 达全场最优 **`0.2101`**；组内相关系数总 ICC = **`18.74%`**（似然比检验 $p < 10^{-16}$） |
| **非线性与异质性发现** | 二次多项式项 `I(GPA²)` 极显著（$\beta=+2.11, p<0.0001$，嵌套 $F=19.40$）；交互项提示中高基础学生使用无护栏 AI 时绝对掉分更显著 |
| **分类预警与“可解释反超黑箱”** | 严格按学生分组切分防泄露：控制教师分层随机化后的课内 AIC 逻辑回归测试集 **AUC = 0.8197**，**超越 300 棵树随机森林（AUC = 0.8098）**；约登指数阈值（0.47）优化后高危召回率达 **81.37%**；加入课中练习与主观感知后实时预警 **AUC = 0.8529** |
| **辛普森悖论识别与修正** | 揭示教师内整群随机化混杂效应：忽略教师固定效应时 `GPT Base` 高危 OR = `1.000`（被完全掩盖）；正确控制分层设计后恢复真实风险方向（标准实验控制下 **OR = 1.403, $p = 0.0435$**） |
| **贝叶斯因果网络推断** | 揭示“练习虚假高分陷阱”：对于中等基础且练习拿高分（≥70%）的学生，无 AI 对照组独立考砸高危概率仅 **9.5%**，而无护栏 `GPT Base` 组竟高达 **52.0%**（高出 5 倍以上） |

---

## 3. 项目目录结构

```text
project_genai_learning/
├── data/
│   ├── raw/                        # 原始公开 CSV 数据（总计约 1.15 MB，远小于 10 MB 要求）
│   │   ├── final_data.csv          # PNAS 2025 主实验数据（3,255 行 × 31 列）
│   │   └── gpt_answers_full.csv    # GPT 解题正确率与逻辑/算术错误审计表
│   └── processed/                  # R 清洗与特征工程产物
│       ├── clean_main.csv          # 主分析样本（普通班 Honors=0，2,898 行）
│       └── clean_all.csv           # 全样本（含重点班 Honors=1，3,254 行）
├── code/
│   ├── r_modeling/                 # R 语言全链路统计建模脚本（对应课程第 3~12 讲）
│   │   ├── install_packages.R      # 一键安装所需 CRAN 扩展包
│   │   ├── _common.R               # 公共环境与导出工具
│   │   ├── 01_preprocess_eda.R     # 脏数据清洗、mice插补、IQR异常值与特征工程
│   │   ├── 02_hypothesis_anova_corr.R # 分布检验、随机平衡检验、t/Wilcoxon、单/双因素ANOVA与相关性
│   │   ├── 03_regression_models.R  # PNAS复现OLS、AIC逐步回归、多项式交互、LMM混合效应与诊断
│   │   ├── 04_classification_bn.R  # 逻辑回归+OR+约登阈值、朴素贝叶斯、随机森林基准与bnlearn贝叶斯网络
│   │   └── run_all.R               # 一键顺序运行全套 R 建模管道
│   ├── artifacts/                  # R 统计引擎导出的精确 JSON 结果（驱动原型系统）
│   └── app/                        # Python Streamlit 交互式原型系统
│       ├── requirements.txt        # Python 依赖清单
│       ├── utils.py                # 样式、缓存加载与精确 R 模型预测引擎（含 95% CI）
│       ├── pages_views.py          # 六大交互可视化与决策仿真模块
│       └── app.py                  # Streamlit 主程序入口
├── docs/                           # 项目报告底稿、答辩 PPT 大纲、Video Abstract 脚本与协作记录
├── run_pipeline.ps1                # Windows PowerShell 一键全流程脚本（先跑 R 再启原型）
├── start_app.bat                   # Windows 双击启动交互原型系统
└── README.md                       # 本说明文档
```

---

## 4. 快速复现与运行指南

### 环境要求
* **R**（推荐 4.3+，本项目实测基于 R 4.6.1）
* **Python**（推荐 3.10+，本项目实测基于 Python 3.12）

### 方式一：一键运行全流程（Windows）
```powershell
# 1. 安装 R 依赖包（仅首次需要）
Rscript code/r_modeling/install_packages.R

# 2. 创建 Python 环境并安装依赖（仅首次需要）
pip install -r code/app/requirements.txt

# 3. 运行全套 R 统计分析与建模（约 25 秒生成全部 artifacts）
Rscript code/r_modeling/run_all.R

# 4. 启动交互式原型系统
streamlit run code/app/app.py
```

启动后浏览器会自动打开 `http://localhost:8501`，即可体验全部 6 大功能模块：
1. 🏠 项目概览与 PNAS 复现
2. 📊 数据探索与可视化分析
3. 🧹 数据预处理与统计检验
4. 📈 回归建模、优化与诊断
5. 🎯 分类预警与贝叶斯网络
6. 🚀 应用：AI 教学护栏模拟器

---

## 5. 数据来源与参考文献

* **核心数据来源**：Bastani, H., Bastani, O., Sungu, A., Ge, H., Kabakcı, Ö., & Mariman, R. (2025). *Generative AI without guardrails can harm learning: Evidence from high school mathematics*. **Proceedings of the National Academy of Sciences (PNAS)**, 122(26). GitHub Repository: https://github.com/obastani/GenAICanHarmLearning
* **开源协议**：本项目分析代码与原型系统采用 MIT License 开源，原始实验数据版权与引用归原论文作者所有。
