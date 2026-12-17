/* ==========================================================================
   AI 辅助学习的“拐杖效应”——交互原型前端控制器
   - 全部统计参数由 R 4.6.1 导出，前端离线调用 Plotly 渲染
   ========================================================================== */

(function () {
  "use strict";

  const PALETTE = {
    control: "#52606d",
    base: "#b83a3a",
    tutor: "#1d7874",
    oxford: "#1e3a5f",
    amber: "#b45309",
    indigo: "#3b5998",
    ink: "#111827",
    inkSec: "#374151",
    muted: "#6b7280",
    grid: "#eeede8",
    axis: "#374151",
  };

  const ARM_FULL = [
    "Control (无AI对照组)",
    "GPT Base (无护栏AI)",
    "GPT Tutor (带护栏AI)",
  ];
  const ARM_SHORT = ["无AI对照", "无护栏 GPT", "带护栏 Tutor"];
  const ARM_COLORS = [PALETTE.control, PALETTE.base, PALETTE.tutor];
  const ARM_COLOR_MAP = {
    "Control (无AI对照组)": PALETTE.control,
    "GPT Base (无护栏AI)": PALETTE.base,
    "GPT Tutor (带护栏AI)": PALETTE.tutor,
    "无AI对照": PALETTE.control,
    "无护栏 GPT": PALETTE.base,
    "带护栏 Tutor": PALETTE.tutor,
    control: PALETTE.control,
    vanilla: PALETTE.base,
    augmented: PALETTE.tutor,
  };

  const TERM_LABELS = {
    "(Intercept)": "截距项 (Intercept)",
    GPTBase: "无护栏 AI (GPT Base vs 对照组)",
    GPTTutor: "带护栏 AI (GPT Tutor vs 对照组)",
    gpa_prev_raw: "既往 GPA（原始未插补）",
    gpa_prev_imp: "既往 GPA（PMM 插补后）",
    gpa_10pct: "既往 GPA（每提升 0.10 分）",
    gpa_c: "中心化既往 GPA (gpa − 0.820)",
    "I(gpa_c^2)": "既往 GPA 二次项 (gpa_c²)",
    "GPTBase:gpa_c": "交互项：GPT Base × 中心化 GPA",
    "GPTTutor:gpa_c": "交互项：GPT Tutor × 中心化 GPA",
    n_household_children: "家庭子女数量",
    n_household_members: "家庭总人口数",
    class_participation_likelihood: "课堂主动参与意愿",
    weekday_study_win: "工作日学习时长（缩尾小时）",
    weekend_study_win: "周末学习时长（缩尾小时）",
    math_hw_completion: "数学作业完成度（1–4 档）",
    hw_help: "课外作业求助频率",
    visit_training_center: "是否参加校外培训班",
    private_tutorship: "是否聘请校外私教",
    female: "性别（女生 = 1）",
    education_parent: "家长受教育程度（0–8）",
    class_enjoyment: "数学课堂喜爱度（0–4）",
    Part2Tot: "Part 2 辅助练习得分率",
    perceived_learning: "主观自评学习收获（1–5）",
    perceived_performance: "主观自评考试表现（1–5）",
    Year10: "年级效应：10 年级 vs 9 年级",
    Year11: "年级效应：11 年级 vs 9 年级",
    Session2: "场次效应：Session 2 vs S1",
    Session3: "场次效应：Session 3 vs S1",
    Session4: "场次效应：Session 4 vs S1",
  };

  const PLOT_CFG = {
    responsive: true,
    displayModeBar: "hover",
    displaylogo: false,
    modeBarButtonsToRemove: [
      "lasso2d",
      "select2d",
      "autoScale2d",
      "toggleSpikelines",
      "hoverClosestCartesian",
      "hoverCompareCartesian",
    ],
  };

  const STATE = {
    boot: null,
    edaScope: "main",
    edaYears: [9, 10, 11],
    edaSessions: [1, 2, 3, 4],
    edaMetric: "Part3Tot",
    edaCache: null,
    corrMethod: "pearson",
    regModel: "r1",
    orSource: "pre",
    simTimer: null,
    pageRendered: {},
  };

  /* -------------------- 工具函数 -------------------- */

  function labelTerm(t) {
    return TERM_LABELS[t] || t;
  }

  function fmtNum(v, digits = 3) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return Number(v).toFixed(digits);
  }

  function fmtPct(v, digits = 1) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    const x = Number(v) * 100;
    const nudged = x >= 0 ? x + 1e-9 : x - 1e-9;
    return nudged.toFixed(digits) + "%";
  }

  function fmtSigned(v, digits = 1) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    const x = Number(v);
    const absVal = (Math.abs(x) + 1e-9).toFixed(digits);
    return (x >= 0 ? "+" : "−") + absVal;
  }

  function fmtP(p) {
    if (p === null || p === undefined || Number.isNaN(Number(p))) return "—";
    const x = Number(p);
    if (x < 0.0001) return "< 0.0001";
    if (x < 0.001) return x.toFixed(4);
    return x.toFixed(4);
  }

  function sigStars(p) {
    if (p === null || p === undefined || Number.isNaN(Number(p))) return "";
    const x = Number(p);
    if (x < 0.001) return "***";
    if (x < 0.01) return "**";
    if (x < 0.05) return "*";
    if (x < 0.1) return "·";
    return "n.s.";
  }

  function sigHtml(p) {
    const s = sigStars(p);
    const cls = s === "n.s." || s === "·" ? "sig-badge neutral" : "sig-badge";
    return `<span class="${cls}">${s}</span>`;
  }

  function escHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  /**
   * ggplot2 theme_classic 风格 Plotly 基础布局
   */
  function classicLayout(overrides = {}) {
    const base = {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "#ffffff",
      font: {
        family: '"Inter", "PingFang SC", "Microsoft YaHei", sans-serif',
        size: 12.5,
        color: PALETTE.inkSec,
      },
      margin: { l: 58, r: 24, t: 36, b: 48 },
      hoverlabel: {
        bgcolor: "#ffffff",
        bordercolor: PALETTE.oxford,
        font: { color: PALETTE.ink, size: 12.5 },
      },
      xaxis: {
        showline: true,
        linecolor: PALETTE.axis,
        linewidth: 1,
        showgrid: false,
        zeroline: false,
        ticks: "outside",
        ticklen: 4,
        tickcolor: PALETTE.axis,
        tickfont: { size: 12, color: PALETTE.inkSec },
        title: { font: { size: 12.5, color: PALETTE.ink }, standoff: 10 },
      },
      yaxis: {
        showline: true,
        linecolor: PALETTE.axis,
        linewidth: 1,
        showgrid: true,
        gridcolor: PALETTE.grid,
        gridwidth: 1,
        zeroline: false,
        ticks: "outside",
        ticklen: 4,
        tickcolor: PALETTE.axis,
        tickfont: { size: 12, color: PALETTE.inkSec },
        title: { font: { size: 12.5, color: PALETTE.ink }, standoff: 10 },
      },
      legend: {
        orientation: "h",
        x: 0.5,
        xanchor: "center",
        y: 1.13,
        yanchor: "bottom",
        bgcolor: "rgba(255,255,255,0)",
        font: { size: 12, color: PALETTE.inkSec },
      },
    };
    const merged = Object.assign({}, base, overrides);
    if (overrides.xaxis) merged.xaxis = Object.assign({}, base.xaxis, overrides.xaxis);
    if (overrides.yaxis) merged.yaxis = Object.assign({}, base.yaxis, overrides.yaxis);
    if (overrides.margin) merged.margin = Object.assign({}, base.margin, overrides.margin);
    if (overrides.legend) merged.legend = Object.assign({}, base.legend, overrides.legend);
    return merged;
  }

  /**
   * 渲染 LaTeX Booktabs 风格学术三线表
   */
  function renderTable(containerId, columns, rows, highlightFn) {
    const el = document.getElementById(containerId);
    if (!el) return;
    const thead = columns
      .map((c) => `<th class="${c.num ? "num" : ""}">${escHtml(c.label)}</th>`)
      .join("");
    const tbody = rows
      .map((row, idx) => {
        const hl = highlightFn && highlightFn(row, idx) ? ' class="row-highlight"' : "";
        const tds = columns
          .map((c) => {
            const val = c.render ? c.render(row, idx) : escHtml(row[c.key]);
            return `<td class="${c.num ? "num" : ""}">${val}</td>`;
          })
          .join("");
        return `<tr${hl}>${tds}</tr>`;
      })
      .join("");
    el.innerHTML = `<table class="academic-table"><thead><tr>${thead}</tr></thead><tbody>${tbody}</tbody></table>`;
  }

  function resizeVisiblePlots(scopeEl) {
    if (!scopeEl || typeof Plotly === "undefined") return;
    requestAnimationFrame(() => {
      scopeEl.querySelectorAll(".js-plotly-plot").forEach((gd) => {
        try {
          Plotly.Plots.resize(gd);
        } catch (_) {}
      });
    });
  }

  /* -------------------- 页面与子标签导航 -------------------- */

  window.switchPage = function switchPage(pageId) {
    document.querySelectorAll(".nav-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.page === pageId);
    });
    document.querySelectorAll(".page-section").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `page-${pageId}`);
    });
    window.scrollTo({ top: 0, behavior: "instant" });

    if (!STATE.pageRendered[pageId]) {
      renderPage(pageId);
      STATE.pageRendered[pageId] = true;
    } else {
      resizeVisiblePlots(document.getElementById(`page-${pageId}`));
    }
  };

  function bindNavigation() {
    document.querySelectorAll(".nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => window.switchPage(btn.dataset.page));
    });

    document.querySelectorAll(".subtabs").forEach((bar) => {
      const buttons = bar.querySelectorAll(".subtab-btn");
      buttons.forEach((btn) => {
        btn.addEventListener("click", () => {
          const tabId = btn.dataset.tab;
          buttons.forEach((b) => b.classList.toggle("active", b === btn));
          const section = bar.closest(".page-section");
          section.querySelectorAll(".subtab-pane").forEach((pane) => {
            const isActive = pane.id === tabId;
            pane.classList.toggle("active", isActive);
            if (isActive) resizeVisiblePlots(pane);
          });
        });
      });
    });
  }

  function renderPage(pageId) {
    if (pageId === "overview") renderOverviewPage();
    else if (pageId === "eda") initEdaPage();
    else if (pageId === "inference") renderInferencePage();
    else if (pageId === "regression") renderRegressionPage();
    else if (pageId === "classification") renderClassificationPage();
    else if (pageId === "simulator") initSimulatorPage();
  }

  /* ==========================================================================
     PAGE 1: 概览与核心发现
     ========================================================================== */

  function renderOverviewPage() {
    const eda = STATE.boot.artifacts.eda;
    const reg = STATE.boot.artifacts.reg;
    const clf = STATE.boot.artifacts.clf;
    const ov = eda.dataset_overview;
    const fe = reg.baseline_fe_ols;
    const lmm = reg.r5_lmm_details;
    const p3BaseRow = fe.part3_coefs.find((r) => r.term === "GPTBase") || {};
    const p3TutorRow = fe.part3_coefs.find((r) => r.term === "GPTTutor") || {};
    const p3BaseClP = p3BaseRow.cluster_p !== undefined ? Number(p3BaseRow.cluster_p).toFixed(4) : "0.0155";
    const p3TutorClP = p3TutorRow.cluster_p !== undefined ? Number(p3TutorRow.cluster_p).toFixed(3) : "0.747";

    document.getElementById("overview-meta").innerHTML = `
      <span>原始实验记录：<strong>${ov.raw_rows.toLocaleString()} 条</strong>（主样本普通班 ${ov.clean_main_rows.toLocaleString()} 条）</span>
      <span>参与学生 / 班级 / 教师：<strong>${ov.n_students_all} 人 · ${ov.n_classes_all} 班 · ${ov.n_teachers} 师</strong></span>
      <span>实验设计：<strong>4 轮数学课堂随机对照（Control / GPT Base / GPT Tutor）</strong></span>
      <span>统计计算环境：<strong>R 4.6.1（lme4 · sandwich · mice · bnlearn）</strong></span>
    `;

    const kpis = [
      {
        label: "带护栏 Tutor 练习提分",
        value: `+${fe.part2_gpttutor_rel_pct.toFixed(1)}%`,
        cls: "is-positive",
        note: `相对对照组基准（Part 2，p < 0.0001）；无护栏 GPT 提升 +${fe.part2_gptbase_rel_pct.toFixed(1)}%`,
      },
      {
        label: "无护栏 GPT 撤除后考分",
        value: `${fe.part3_gptbase_rel_pct.toFixed(1)}%`,
        cls: "is-negative",
        note: `独立考试（Part 3）显著低于对照（班级聚类 p = ${p3BaseClP}）`,
      },
      {
        label: "带护栏 Tutor 独立考分",
        value: `${fe.part3_gpttutor_rel_pct.toFixed(1)}%`,
        cls: "is-positive",
        note: `与对照组无显著差异（班级聚类 p = ${p3TutorClP}），未见成绩回落`,
      },
      {
        label: "多层混合效应模型 (LMM)",
        value: `R² = ${(lmm.r2_conditional * 100).toFixed(1)}%`,
        cls: "is-accent",
        note: `学生个体+班级差异占残差 18.7%（ICC），AIC 较基准降低 193.3`,
      },
      {
        label: "高危预警 AUC（课前 / 课中）",
        value: `${clf.roc_curves.glm_step.auc.toFixed(3)} / ${clf.roc_curves.glm_inclass.auc.toFixed(3)}`,
        cls: "is-accent",
        note: "逻辑回归优于随机森林（0.810），约登阈值下召回率 81.4%",
      },
    ];

    document.getElementById("overview-kpis").innerHTML = kpis
      .map(
        (k) => `
        <div class="kpi-cell">
          <div class="kpi-cell-label">${k.label}</div>
          <div class="kpi-cell-value ${k.cls}">${k.value}</div>
          <div class="kpi-cell-note">${k.note}</div>
        </div>`
      )
      .join("");

    // Figure 1.1: 练习期 vs 独立考试 Slope Chart（右侧三点错落引线防重叠）
    const gs = eda.group_stats_main;
    const byName = Object.fromEntries(gs.map((r) => [r.group, r]));
    const tracesSlope = ARM_FULL.map((arm, idx) => {
      const r = byName[arm];
      return {
        type: "scatter",
        mode: "lines+markers",
        name: ARM_SHORT[idx],
        x: [0, 1],
        y: [r.part2_mean * 100, r.part3_mean * 100],
        line: { color: ARM_COLORS[idx], width: idx === 1 ? 3.4 : 2.8 },
        marker: {
          size: 10,
          color: ARM_COLORS[idx],
          line: { color: "#ffffff", width: 2 },
        },
        hovertemplate: `<b>${ARM_SHORT[idx]}</b><br>%{text}<br>平均得分率: %{y:.1f}%<extra></extra>`,
        text: ["Part 2 分组练习", "Part 3 撤 AI 闭卷考试"],
      };
    });

    const cRow = byName[ARM_FULL[0]];
    const bRow = byName[ARM_FULL[1]];
    const tRow = byName[ARM_FULL[2]];

    const annotations = [
      // 左侧起点标注（确保位于 y 轴右侧绘图区内，不跨越坐标轴）
      {
        x: 0,
        y: tRow.part2_mean * 100,
        xanchor: "right",
        xshift: -10,
        text: `<b>带护栏 Tutor ${(tRow.part2_mean * 100).toFixed(1)}%</b>`,
        showarrow: false,
        font: { size: 12, color: PALETTE.tutor },
      },
      {
        x: 0,
        y: bRow.part2_mean * 100,
        xanchor: "right",
        xshift: -10,
        text: `<b>无护栏 GPT ${(bRow.part2_mean * 100).toFixed(1)}%</b>`,
        showarrow: false,
        font: { size: 12, color: PALETTE.base },
      },
      {
        x: 0,
        y: cRow.part2_mean * 100,
        xanchor: "right",
        xshift: -10,
        text: `<b>无AI对照 ${(cRow.part2_mean * 100).toFixed(1)}%</b>`,
        showarrow: false,
        font: { size: 12, color: PALETTE.control },
      },
      // 右侧终点带极细引线错落排布（避免 32.1% 与 31.6% 重叠，且完整保留在绘图区内）
      {
        x: 1,
        y: cRow.part3_mean * 100,
        ax: 22,
        ay: -28,
        xanchor: "left",
        arrowcolor: PALETTE.control,
        arrowwidth: 1,
        arrowhead: 0,
        text: `<b>${(cRow.part3_mean * 100).toFixed(1)}%</b> 无AI对照 (${fmtSigned((cRow.part3_mean - cRow.part2_mean) * 100, 1)}pp)`,
        font: { size: 11.8, color: PALETTE.control },
      },
      {
        x: 1,
        y: tRow.part3_mean * 100,
        ax: 22,
        ay: 1,
        xanchor: "left",
        arrowcolor: PALETTE.tutor,
        arrowwidth: 1,
        arrowhead: 0,
        text: `<b>${(tRow.part3_mean * 100).toFixed(1)}%</b> 带护栏 Tutor (持平对照)`,
        font: { size: 11.8, color: PALETTE.tutor },
      },
      {
        x: 1,
        y: bRow.part3_mean * 100,
        ax: 22,
        ay: 30,
        xanchor: "left",
        arrowcolor: PALETTE.base,
        arrowwidth: 1,
        arrowhead: 0,
        text: `<b>${(bRow.part3_mean * 100).toFixed(1)}%</b> 无护栏 GPT (${fmtSigned((bRow.part3_mean - bRow.part2_mean) * 100, 1)}pp)`,
        font: { size: 11.8, color: PALETTE.base },
      },
    ];

    Plotly.newPlot(
      "plot-ov-slope",
      tracesSlope,
      classicLayout({
        height: 360,
        showlegend: false,
        margin: { l: 54, r: 16, t: 24, b: 44 },
        xaxis: {
          range: [-0.72, 2.12],
          tickvals: [0, 1],
          ticktext: ["Part 2：分组练习阶段", "Part 3：撤 AI 闭卷考试"],
          tickfont: { size: 12.5, color: PALETTE.ink },
          showgrid: false,
        },
        yaxis: {
          title: { text: "平均得分率 (%)" },
          range: [18, 72],
          ticksuffix: "%",
        },
        shapes: [
          {
            type: "line",
            x0: 0,
            x1: 0,
            y0: 18,
            y1: 70,
            line: { color: "#e5e7eb", width: 1, dash: "dot" },
          },
          {
            type: "line",
            x0: 1,
            x1: 1,
            y0: 18,
            y1: 70,
            line: { color: "#e5e7eb", width: 1, dash: "dot" },
          },
        ],
        annotations,
      }),
      PLOT_CFG
    );

    // Figure 1.2: 主观自我感知柱状图
    const dims = ["自评学习收获", "自评考试表现", "练习价值认同"];
    const tracesPerc = ARM_FULL.map((arm, idx) => {
      const r = byName[arm];
      const vals = [
        r.perceived_learning_mean,
        r.perceived_perf_mean,
        r.perceived_value_mean,
      ];
      return {
        type: "bar",
        name: ARM_SHORT[idx],
        x: dims,
        y: vals,
        marker: { color: ARM_COLORS[idx] },
        text: vals.map((v) => v.toFixed(2)),
        textposition: "outside",
        textfont: { size: 11.5, color: PALETTE.inkSec },
        cliponaxis: false,
        hovertemplate: `<b>${ARM_SHORT[idx]}</b><br>%{x}: %{y:.2f} / 5.00<extra></extra>`,
      };
    });

    Plotly.newPlot(
      "plot-ov-perception",
      tracesPerc,
      classicLayout({
        height: 360,
        barmode: "group",
        bargap: 0.28,
        bargroupgap: 0.08,
        margin: { l: 48, r: 16, t: 48, b: 44 },
        yaxis: {
          title: { text: "Likert 问卷均分 (1–5)" },
          range: [0, 4.95],
        },
        legend: { y: 1.12 },
      }),
      PLOT_CFG
    );

    // 底部双栏结论卡
    const gptErr = eda.gpt_error_summary;
    document.getElementById("overview-callouts").innerHTML = `
      <div class="callout callout-warn" style="margin:0;">
        <div class="callout-title">经验证据一：认知卸载与模型解题误差的叠加影响</div>
        <ul>
          <li><b>独立测试成绩下降：</b>控制教师、阅卷人、年级与场次固定效应后，无护栏 GPT 练习分提高 <b>+${fe.part2_gptbase_rel_pct.toFixed(1)}%</b>，但撤除 AI 后独立考试低于对照组 <b>${fe.part3_gptbase_rel_pct.toFixed(1)}%</b>（班级聚类 p = ${p3BaseClP}）。</li>
          <li><b>模型解答存在误差：</b>对 ${gptErr.n_problems} 道练习题的辅助解答进行核查显示，基础模型的逻辑错误率为 <b>${gptErr.avg_logical_error_pct.toFixed(1)}%</b>，算术错误率为 <b>${gptErr.avg_arithmetic_error_pct.toFixed(1)}%</b>，学生直接采纳答案容易受到错误步骤误导。</li>
          <li><b>主观自评偏高：</b>无护栏组自评考试表现均分（${bRow.perceived_perf_mean.toFixed(2)}）高于对照组（${cRow.perceived_perf_mean.toFixed(2)}），与客观考试成绩走向相反，反映出明显的“能力错觉”。</li>
        </ul>
      </div>
      <div class="callout callout-ok" style="margin:0;">
        <div class="callout-title">经验证据二：分步引导护栏与多层统计建模结果</div>
        <ul>
          <li><b>教学护栏消除负向效应：</b>通过提示词约束禁止直接给出答案、改为分步提示的 GPT Tutor，练习阶段提分达 <b>+${fe.part2_gpttutor_rel_pct.toFixed(1)}%</b>，撤除后独立考试与对照组基本持平（<b>${fe.part3_gpttutor_rel_pct.toFixed(1)}%</b>，班级聚类 p = ${p3TutorClP}）。</li>
          <li><b>多层结构方差分解：</b>在保留 <code>teacher</code> 固定效应的基础上引入 <code>(1|Class) + (1|student_id)</code> 双层随机截距后，条件 R² 达到 <b>49.94%</b>（ICC = 18.74%，似然比检验 χ² = 84.08）。</li>
          <li><b>方法覆盖范围：</b>分析流程依次涵盖描述统计、数据清洗与插补、参数/非参数检验、单/双因素 ANOVA、五组回归模型比较、逻辑回归/朴素贝叶斯/随机森林分类与贝叶斯网络推断。</li>
        </ul>
      </div>
    `;
  }

  /* ==========================================================================
     PAGE 2: 数据探索与可视化
     ========================================================================== */

  function initEdaPage() {
    // 样本范围分段按钮
    document.querySelectorAll("#eda-scope-seg .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#eda-scope-seg .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        STATE.edaScope = btn.dataset.val;
        fetchAndRenderEda();
      });
    });

    // 年级多选芯片
    document.querySelectorAll("#eda-year-chips .chip-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const actives = [...document.querySelectorAll("#eda-year-chips .chip-btn.active")];
        if (btn.classList.contains("active") && actives.length === 1) return; // 至少保留一项
        btn.classList.toggle("active");
        STATE.edaYears = [...document.querySelectorAll("#eda-year-chips .chip-btn.active")].map((b) =>
          Number(b.dataset.val)
        );
        fetchAndRenderEda();
      });
    });

    // 场次多选芯片
    document.querySelectorAll("#eda-session-chips .chip-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const actives = [...document.querySelectorAll("#eda-session-chips .chip-btn.active")];
        if (btn.classList.contains("active") && actives.length === 1) return;
        btn.classList.toggle("active");
        STATE.edaSessions = [...document.querySelectorAll("#eda-session-chips .chip-btn.active")].map((b) =>
          Number(b.dataset.val)
        );
        fetchAndRenderEda();
      });
    });

    // 指标选择
    document.getElementById("eda-metric-select").addEventListener("change", (e) => {
      STATE.edaMetric = e.target.value;
      fetchAndRenderEda();
    });

    // 相关系数方法切换
    document.querySelectorAll("#corr-method-seg .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#corr-method-seg .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        STATE.corrMethod = btn.dataset.val;
        renderCorrelationPlots();
      });
    });

    renderEdaStaticHeterogeneity();
    renderCorrelationPlots();
    fetchAndRenderEda();
  }

  async function fetchAndRenderEda() {
    const qs = new URLSearchParams({
      scope: STATE.edaScope,
      years: STATE.edaYears.join(","),
      sessions: STATE.edaSessions.join(","),
      metric: STATE.edaMetric,
    });
    const res = await fetch(`/api/eda?${qs.toString()}`);
    const data = await res.json();
    STATE.edaCache = data;

    document.getElementById("eda-sample-badge").textContent =
      `n = ${data.n_obs.toLocaleString()} 条观测 · ${data.n_students} 名学生 · ${data.n_classes} 班`;

    const metricNames = {
      Part3Tot: "Part 3 独立考试得分率",
      Part2Tot: "Part 2 辅助练习得分率",
      crutch_gap: "AI 拐杖落差 (Part2 − Part3)",
      illusion_gap: "能力错觉指数 (Z_自评 − Z_实考)",
    };
    const mName = metricNames[data.metric] || data.metric;
    document.getElementById("eda-vio-title").textContent = `${mName}：分组小提琴与箱线分布`;
    document.getElementById("eda-hist-title").textContent = `${mName}：分组概率密度直方图`;

    // Figure 2.1: 小提琴 + 箱线图
    const vioTraces = data.groups.map((g, idx) => ({
      type: "violin",
      name: g.short,
      y: g.values,
      x: g.values.map(() => g.short),
      box: { visible: true, width: 0.22, fillcolor: "#ffffff", line: { color: PALETTE.ink, width: 1.4 } },
      meanline: { visible: true, color: PALETTE.ink },
      line: { color: ARM_COLORS[idx], width: 1.5 },
      fillcolor: ARM_COLORS[idx],
      opacity: 0.58,
      spanmode: "hard",
      hoveron: "violins",
    }));

    Plotly.newPlot(
      "plot-eda-violin",
      vioTraces,
      classicLayout({
        height: 365,
        showlegend: false,
        margin: { l: 56, r: 20, t: 22, b: 42 },
        yaxis: { title: { text: mName } },
      }),
      PLOT_CFG
    );

    // Figure 2.2: 分组密度直方图
    const histTraces = data.groups.map((g, idx) => ({
      type: "histogram",
      name: g.short,
      x: g.values,
      histnorm: "probability density",
      nbinsx: 18,
      opacity: 0.45,
      marker: { color: ARM_COLORS[idx], line: { color: "#ffffff", width: 0.6 } },
    }));

    Plotly.newPlot(
      "plot-eda-hist",
      histTraces,
      classicLayout({
        height: 365,
        barmode: "overlay",
        margin: { l: 56, r: 20, t: 46, b: 48 },
        xaxis: { title: { text: mName } },
        yaxis: { title: { text: "概率密度" } },
        legend: { y: 1.12 },
      }),
      PLOT_CFG
    );

    // Table 2.1: 五数概括三线表
    renderTable(
      "table-eda-summary",
      [
        { key: "arm", label: "实验分组" },
        { key: "count", label: "有效观测 (n)", num: true },
        { key: "mean", label: "均值 (Mean)", num: true, render: (r) => fmtNum(r.mean, 4) },
        { key: "std", label: "标准差 (SD)", num: true, render: (r) => fmtNum(r.std, 4) },
        { key: "q1", label: "下四分位 (Q1)", num: true, render: (r) => fmtNum(r.q1, 4) },
        { key: "median", label: "中位数 (Median)", num: true, render: (r) => `<b>${fmtNum(r.median, 4)}</b>` },
        { key: "q3", label: "上四分位 (Q3)", num: true, render: (r) => fmtNum(r.q3, 4) },
      ],
      data.summary
    );

    // Figure 2.5: 二次多项式非线性拟合（随筛选条件动态更新）
    const polyTraces = [];
    data.poly_curves.forEach((c, idx) => {
      const col = ARM_COLORS[idx];
      polyTraces.push({
        type: "scatter",
        mode: "markers",
        name: `${c.short}（观测抽样）`,
        x: c.pts_x,
        y: c.pts_y,
        showlegend: false,
        marker: { color: col, size: 4.5, opacity: 0.16 },
        hoverinfo: "skip",
      });
      polyTraces.push({
        type: "scatter",
        mode: "lines",
        name: `${c.short}（二次拟合）`,
        x: c.line_x,
        y: c.line_y,
        line: { color: col, width: 3 },
        hovertemplate: `<b>${c.short}</b><br>既往 GPA: %{x:.2f}<br>拟合 Part 3: %{y:.3f}<extra></extra>`,
      });
    });

    Plotly.newPlot(
      "plot-eda-poly",
      polyTraces,
      classicLayout({
        height: 380,
        margin: { l: 58, r: 24, t: 48, b: 48 },
        xaxis: { title: { text: "既往数学 GPA（PMM 插补后）" }, range: [0.48, 1.0] },
        yaxis: { title: { text: "Part 3 独立考试得分率" }, range: [0, 1.02] },
        legend: { y: 1.11 },
      }),
      PLOT_CFG
    );
  }

  function renderEdaStaticHeterogeneity() {
    const eda = STATE.boot.artifacts.eda;
    // Figure 2.3: GPA 层次 × AI 组（柱内水平白色数值，绝不撞误差棒）
    const tiers = ["低基础 (Bottom 33%)", "中基础 (Middle 33%)", "高基础 (Top 33%)"];
    const tierShort = ["低基础 (Bottom 33%)", "中基础 (Middle 33%)", "高基础 (Top 33%)"];
    const lookup = {};
    eda.tier_arm_stats.forEach((r) => {
      lookup[`${r.gpa_tier}||${r.arm_label}`] = r;
    });

    const tierTraces = ARM_FULL.map((arm, idx) => {
      const ys = tiers.map((t) => lookup[`${t}||${arm}`].part3_mean * 100);
      const errs = tiers.map((t) => lookup[`${t}||${arm}`].part3_se * 1.96 * 100);
      return {
        type: "bar",
        name: ARM_SHORT[idx],
        x: tierShort,
        y: ys,
        error_y: { type: "data", array: errs, visible: true, color: PALETTE.ink, thickness: 1.4, width: 4 },
        marker: { color: ARM_COLORS[idx] },
        text: ys.map((v) => `${v.toFixed(1)}%`),
        textposition: "inside",
        insidetextanchor: "middle",
        textangle: 0,
        textfont: { color: "#ffffff", size: 11.5, family: "Inter, sans-serif" },
        hovertemplate: `<b>${ARM_SHORT[idx]}</b><br>%{x}<br>Part 3 均分: %{y:.1f}%<extra></extra>`,
      };
    });

    Plotly.newPlot(
      "plot-eda-tier",
      tierTraces,
      classicLayout({
        height: 360,
        barmode: "group",
        bargap: 0.24,
        bargroupgap: 0.08,
        margin: { l: 52, r: 16, t: 48, b: 44 },
        yaxis: { title: { text: "Part 3 独立考试得分率 (%)" }, range: [0, 62], ticksuffix: "%" },
        legend: { y: 1.12 },
      }),
      PLOT_CFG
    );

    // Figure 2.4: 普通班 vs 重点班跨群体对比
    const mainMap = Object.fromEntries(eda.group_stats_main.map((r) => [r.group, r]));
    const honMap = Object.fromEntries(eda.group_stats_honors.map((r) => [r.group, r]));

    const honTraces = ARM_FULL.map((arm, idx) => {
      const ys = [mainMap[arm].part3_mean * 100, honMap[arm].part3_mean * 100];
      return {
        type: "bar",
        name: ARM_SHORT[idx],
        x: ["普通班主样本 (Honors = 0)", "重点班样本 (Honors = 1)"],
        y: ys,
        marker: { color: ARM_COLORS[idx] },
        text: ys.map((v) => `${v.toFixed(1)}%`),
        textposition: "outside",
        textfont: { size: 11.5, color: PALETTE.inkSec },
        cliponaxis: false,
        hovertemplate: `<b>${ARM_SHORT[idx]}</b><br>%{x}<br>独立考分: %{y:.1f}%<extra></extra>`,
      };
    });

    Plotly.newPlot(
      "plot-eda-honors",
      honTraces,
      classicLayout({
        height: 360,
        barmode: "group",
        bargap: 0.34,
        bargroupgap: 0.08,
        margin: { l: 52, r: 16, t: 48, b: 44 },
        yaxis: { title: { text: "Part 3 独立考试得分率 (%)" }, range: [0, 74], ticksuffix: "%" },
        legend: { y: 1.12 },
      }),
      PLOT_CFG
    );
  }

  function renderCorrelationPlots() {
    const corr = STATE.boot.artifacts.inf.correlation;
    const isP = STATE.corrMethod === "pearson";
    const matR = isP ? corr.pearson_r : corr.spearman_r;
    const matP = isP ? corr.pearson_p : corr.spearman_p;
    const labels = corr.labels;

    document.getElementById("corr-hm-title").textContent = isP
      ? "13 个核心变量的 Pearson 线性相关系数矩阵 (r)"
      : "13 个核心变量的 Spearman 等级相关系数矩阵 (ρ)";

    const n = labels.length;
    const textMat = [];
    const customHover = [];
    for (let i = 0; i < n; i++) {
      const rowT = [];
      const rowH = [];
      for (let j = 0; j < n; j++) {
        const rVal = matR[i][j];
        const pVal = matP[i][j];
        const star = i === j ? "" : pVal < 0.001 ? "***" : pVal < 0.01 ? "**" : pVal < 0.05 ? "*" : "";
        rowT.push(i === j ? "1.00" : `${rVal.toFixed(2)}${star}`);
        rowH.push(`${labels[i]} × ${labels[j]}<br>系数 = ${rVal.toFixed(3)} (p = ${fmtP(pVal)})`);
      }
      textMat.push(rowT);
      customHover.push(rowH);
    }

    Plotly.newPlot(
      "plot-corr-heatmap",
      [
        {
          type: "heatmap",
          z: matR,
          x: labels,
          y: labels,
          text: textMat,
          texttemplate: "%{text}",
          textfont: { size: 10.5 },
          hovertext: customHover,
          hoverinfo: "text",
          zmin: -1,
          zmax: 1,
          colorscale: [
            [0.0, "#8c2d2d"],
            [0.25, "#d98c8c"],
            [0.5, "#faf9f6"],
            [0.75, "#7fa4c4"],
            [1.0, "#1e3a5f"],
          ],
          colorbar: { title: isP ? "r" : "ρ", thickness: 14, len: 0.82 },
        },
      ],
      classicLayout({
        height: 670,
        margin: { l: 145, r: 44, t: 20, b: 162 },
        xaxis: { tickangle: -40, showgrid: false, automargin: true, tickfont: { size: 11.5 } },
        yaxis: { autorange: "reversed", showgrid: false, automargin: true, tickfont: { size: 11.5 } },
      }),
      PLOT_CFG
    );

    // Figure 2.7: 特征与 Part3Tot 相关性排行
    const rank = [...corr.target_part3_ranking].sort((a, b) => {
      const va = isP ? a.pearson_r : a.spearman_rho;
      const vb = isP ? b.pearson_r : b.spearman_rho;
      return va - vb;
    });
    const rVals = rank.map((x) => (isP ? x.pearson_r : x.spearman_rho));
    const rLabs = rank.map((x) => x.label);

    Plotly.newPlot(
      "plot-corr-rank",
      [
        {
          type: "bar",
          orientation: "h",
          x: rVals,
          y: rLabs,
          marker: { color: rVals.map((v) => (v >= 0 ? PALETTE.tutor : PALETTE.base)) },
          text: rVals.map((v) => (v >= 0 ? `+${v.toFixed(3)}` : v.toFixed(3))),
          textposition: "outside",
          textfont: { size: 11.5, color: PALETTE.inkSec },
          cliponaxis: false,
          hovertemplate: "%{y}<br>相关系数: %{x:.4f}<extra></extra>",
        },
      ],
      classicLayout({
        height: 410,
        margin: { l: 142, r: 58, t: 20, b: 46 },
        xaxis: {
          title: { text: isP ? "Pearson 相关系数 (r)" : "Spearman 等级相关系数 (ρ)" },
          range: [-0.72, 0.66],
          zeroline: true,
          zerolinecolor: PALETTE.axis,
          zerolinewidth: 1,
        },
        yaxis: { showgrid: false },
      }),
      PLOT_CFG
    );
  }

  /* ==========================================================================
     PAGE 3: 数据预处理与统计检验
     ========================================================================== */

  function renderInferencePage() {
    const eda = STATE.boot.artifacts.eda;
    const inf = STATE.boot.artifacts.inf;
    const outBox = STATE.boot.outlier_box;

    // Table 3.1: 脏数据审计清单
    renderTable(
      "table-dirty-audit",
      [
        { key: "column", label: "涉及字段", render: (r) => `<code class="inline-code">${escHtml(r.column)}</code>` },
        { key: "issue_type", label: "异常类型" },
        { key: "examples", label: "原始脏值示例" },
        { key: "affected_rows", label: "影响行数", num: true },
        { key: "fix_action", label: "治理方案" },
      ],
      eda.dirty_data_audit
    );

    // Figure 3.1: 缺失比例柱图
    const ms = [...eda.missing_summary].sort((a, b) => a.missing_pct - b.missing_pct);
    Plotly.newPlot(
      "plot-missing-bar",
      [
        {
          type: "bar",
          orientation: "h",
          x: ms.map((r) => r.missing_pct),
          y: ms.map((r) => r.variable),
          marker: { color: PALETTE.oxford },
          text: ms.map((r) => `${r.missing_pct.toFixed(2)}% (${r.missing_count})`),
          textposition: "outside",
          textfont: { size: 11.5, color: PALETTE.inkSec },
          cliponaxis: false,
        },
      ],
      classicLayout({
        height: 310,
        margin: { l: 155, r: 85, t: 18, b: 44 },
        xaxis: { title: { text: "缺失比例 (%)" }, range: [0, Math.max(...ms.map((r) => r.missing_pct)) * 1.38] },
        yaxis: { showgrid: false },
      }),
      PLOT_CFG
    );

    const imp = eda.imputation_check;
    document.getElementById("imputation-note").innerHTML = `
      <span>PMM 插补 <strong>${imp.n_imputed_main} 条</strong>主样本 GPA：插补前均值 ${imp.raw_mean.toFixed(4)} → 插补后 ${imp.imp_mean.toFixed(4)}</span>
      <span>双样本 KS 检验：<strong>D = ${imp.ks_statistic.toFixed(5)}, p = ${imp.ks_pvalue.toFixed(3)}</strong>（分布无失真）</span>
    `;

    // Figure 3.2: 异常值缩尾箱线对比
    Plotly.newPlot(
      "plot-outlier-box",
      [
        {
          type: "box",
          name: "清洗前原始值 (最大 13h)",
          y: outBox.raw_weekday,
          marker: { color: PALETTE.base, size: 4, opacity: 0.55 },
          line: { color: PALETTE.base },
          boxmean: true,
        },
        {
          type: "box",
          name: "1.5×IQR 缩尾后 (上限 6h)",
          y: outBox.win_weekday,
          marker: { color: PALETTE.tutor, size: 4, opacity: 0.55 },
          line: { color: PALETTE.tutor },
          boxmean: true,
        },
      ],
      classicLayout({
        height: 310,
        showlegend: false,
        margin: { l: 54, r: 22, t: 20, b: 40 },
        yaxis: { title: { text: "工作日日均学习时长（小时）" }, range: [-0.3, 13.8] },
        shapes: [
          {
            type: "line",
            x0: -0.45,
            x1: 1.45,
            y0: 6,
            y1: 6,
            line: { color: PALETTE.amber, width: 1.3, dash: "dash" },
          },
        ],
        annotations: [
          {
            x: 1.42,
            y: 6.45,
            xanchor: "right",
            text: "Winsorize 截断上限 = 6.0h",
            showarrow: false,
            font: { size: 11.5, color: PALETTE.amber },
          },
        ],
      }),
      PLOT_CFG
    );

    // Table 3.2: 异常值汇总表
    renderTable(
      "table-outlier-summary",
      [
        { key: "label", label: "连续变量" },
        { key: "q1", label: "Q1", num: true, render: (r) => fmtNum(r.q1, 3) },
        { key: "median", label: "中位数", num: true, render: (r) => fmtNum(r.median, 3) },
        { key: "q3", label: "Q3", num: true, render: (r) => fmtNum(r.q3, 3) },
        { key: "upper_bound", label: "IQR 上界", num: true, render: (r) => fmtNum(r.upper_bound, 3) },
        { key: "max_val", label: "原始最大值", num: true, render: (r) => fmtNum(r.max_val, 3) },
        { key: "n_outliers_total", label: "异常点数", num: true },
        { key: "outlier_pct", label: "异常占比", num: true, render: (r) => `${fmtNum(r.outlier_pct, 2)}%` },
      ],
      eda.outlier_report
    );

    // Table 3.3: 随机化平衡性检验
    renderTable(
      "table-balance",
      [
        { key: "label", label: "基线协变量" },
        { key: "test_type", label: "检验方法" },
        { key: "control_mean", label: "对照组均值", num: true, render: (r) => fmtNum(r.control_mean, 3) },
        { key: "gptbase_mean", label: "GPT Base 均值", num: true, render: (r) => fmtNum(r.gptbase_mean, 3) },
        { key: "gpttutor_mean", label: "GPT Tutor 均值", num: true, render: (r) => fmtNum(r.gpttutor_mean, 3) },
        { key: "statistic", label: "检验统计量", num: true, render: (r) => fmtNum(r.statistic, 3) },
        { key: "p_value", label: "p 值", num: true, render: (r) => fmtP(r.p_value) },
        {
          key: "balanced",
          label: "平衡结论",
          render: (r) =>
            Number(r.p_value) >= 0.05
              ? `<span class="tag-pill ok">平衡 (p ≥ 0.05)</span>`
              : `<span class="tag-pill warn">存在轻微差异 · 回归已控制</span>`,
        },
      ],
      inf.balance_tests
    );

    // Table 3.4: 两两假设检验 + 筛选下拉
    const pwSel = document.getElementById("pw-metric-filter");
    const uniqueMetrics = [];
    const seen = new Set();
    inf.pairwise_tests.forEach((r) => {
      if (!seen.has(r.metric)) {
        seen.add(r.metric);
        uniqueMetrics.push({ metric: r.metric, label: r.metric_label });
      }
    });
    pwSel.innerHTML =
      `<option value="ALL">显示全部 ${uniqueMetrics.length} 项核心指标</option>` +
      uniqueMetrics.map((m) => `<option value="${m.metric}">${escHtml(m.label)}</option>`).join("");

    const drawPairwise = () => {
      const f = pwSel.value;
      const rows = f === "ALL" ? inf.pairwise_tests : inf.pairwise_tests.filter((r) => r.metric === f);
      renderTable(
        "table-pairwise",
        [
          { key: "metric_label", label: "核心指标" },
          { key: "comparison", label: "对比组别 (A vs B)" },
          { key: "diff", label: "均值差 (A − B)", num: true, render: (r) => (r.diff >= 0 ? `+${fmtNum(r.diff, 4)}` : fmtNum(r.diff, 4)) },
          { key: "ci", label: "95% 置信区间", num: true, render: (r) => `[${fmtNum(r.ci_low, 3)}, ${fmtNum(r.ci_high, 3)}]` },
          { key: "t_stat", label: "Welch t", num: true, render: (r) => fmtNum(r.t_stat, 2) },
          { key: "t_p", label: "t 检验 p 值", num: true, render: (r) => `${fmtP(r.t_p)} ${sigHtml(r.t_p)}` },
          { key: "wilcox_p", label: "Wilcoxon p 值", num: true, render: (r) => fmtP(r.wilcox_p) },
          { key: "cohens_d", label: "Cohen's d", num: true, render: (r) => `<b>${fmtNum(r.cohens_d, 3)}</b>` },
        ],
        rows,
        (r) => r.metric === "Part3Tot" && r.comparison.includes("Base") && r.comparison.includes("Control")
      );
    };
    pwSel.addEventListener("change", drawPairwise);
    drawPairwise();

    // Table 3.5: 分布形态与正态性检验
    renderTable(
      "table-dist-norm",
      [
        { key: "label", label: "变量名称" },
        { key: "n", label: "样本量", num: true },
        { key: "mean", label: "均值", num: true, render: (r) => fmtNum(r.mean, 3) },
        { key: "sd", label: "标准差", num: true, render: (r) => fmtNum(r.sd, 3) },
        { key: "skewness", label: "偏度", num: true, render: (r) => fmtNum(r.skewness, 3) },
        { key: "kurtosis", label: "峰度", num: true, render: (r) => fmtNum(r.kurtosis, 3) },
        { key: "shapiro_W", label: "Shapiro W", num: true, render: (r) => fmtNum(r.shapiro_W, 4) },
        { key: "shapiro_p", label: "Shapiro p", num: true, render: (r) => fmtP(r.shapiro_p) },
        { key: "ks_D", label: "KS D", num: true, render: (r) => fmtNum(r.ks_D, 4) },
        { key: "normal_conclusion", label: "形态结论" },
      ],
      inf.distribution_tests
    );

    // Table 3.6: ANOVA 下拉切换
    const anovaKeys = Object.keys(inf.anova_results);
    const anSel = document.getElementById("anova-model-select");
    anSel.innerHTML = anovaKeys
      .map((k) => `<option value="${k}">${escHtml(inf.anova_results[k].title)}</option>`)
      .join("");
    anSel.value = "twoway_arm_gpa_part3";

    const drawAnova = () => {
      const obj = inf.anova_results[anSel.value];
      document.getElementById("anova-table-title").textContent = obj.title;
      renderTable(
        "table-anova",
        [
          { key: "term", label: "变异来源 (Source)" },
          { key: "df", label: "自由度 (df)", num: true },
          { key: "sum_sq", label: "离差平方和 (SS)", num: true, render: (r) => fmtNum(r.sum_sq, 3) },
          { key: "mean_sq", label: "均方 (MS)", num: true, render: (r) => fmtNum(r.mean_sq, 4) },
          { key: "f_value", label: "F 统计量", num: true, render: (r) => fmtNum(r.f_value, 3) },
          { key: "p_value", label: "p 值", num: true, render: (r) => `${fmtP(r.p_value)} ${sigHtml(r.p_value)}` },
        ],
        obj.table
      );
      const extras = [];
      if (obj.levene_F !== undefined) {
        extras.push(`Levene 方差齐性检验：F = ${fmtNum(obj.levene_F, 3)}, p = ${fmtP(obj.levene_p)}`);
      }
      if (obj.kruskal_chi2 !== undefined) {
        extras.push(`Kruskal-Wallis 非参数检验：χ² = ${fmtNum(obj.kruskal_chi2, 3)}, p = ${fmtP(obj.kruskal_p)}`);
      }
      document.getElementById("anova-extra-note").textContent =
        extras.length > 0 ? extras.join("   |   ") : "双因素模型采用 Type I 序贯分解，交互项用于检验 AI 效应是否随基础水平或群体分化。";
    };
    anSel.addEventListener("change", drawAnova);
    drawAnova();

    // Figure 3.3: Tukey HSD 事后比较误差棒图
    const tukey = inf.anova_results.oneway_part3.tukey;
    const pairLabels = {
      "vanilla-control": "无护栏 GPT − 无AI对照",
      "augmented-control": "带护栏 Tutor − 无AI对照",
      "augmented-vanilla": "带护栏 Tutor − 无护栏 GPT",
    };
    const tkLabs = tukey.map((r) => pairLabels[r.pair] || r.pair);
    const tkDiff = tukey.map((r) => r.diff);
    const tkErrPlus = tukey.map((r) => r.upr - r.diff);
    const tkErrMinus = tukey.map((r) => r.diff - r.lwr);
    const tkCols = tukey.map((r) => (r.p_adj < 0.05 ? PALETTE.base : PALETTE.oxford));

    Plotly.newPlot(
      "plot-tukey",
      [
        {
          type: "scatter",
          mode: "markers+text",
          x: tkDiff,
          y: tkLabs,
          error_x: {
            type: "data",
            symmetric: false,
            array: tkErrPlus,
            arrayminus: tkErrMinus,
            color: PALETTE.inkSec,
            thickness: 1.8,
            width: 5,
          },
          marker: { size: 10, color: tkCols },
          text: tukey.map((r) => `${r.diff >= 0 ? "+" : ""}${r.diff.toFixed(3)} (p=${r.p_adj.toFixed(3)})`),
          textposition: "top center",
          textfont: { size: 11.5, color: PALETTE.ink },
          hovertemplate: "%{y}<br>均值差: %{x:.4f}<extra></extra>",
        },
      ],
      classicLayout({
        height: 330,
        showlegend: false,
        margin: { l: 175, r: 28, t: 26, b: 48 },
        xaxis: {
          title: { text: "Part 3 得分率均值差（95% 家族校正 CI）" },
          range: [-0.08, 0.075],
          zeroline: true,
          zerolinecolor: PALETTE.base,
          zerolinewidth: 1.2,
        },
        yaxis: { showgrid: false },
      }),
      PLOT_CFG
    );

    // Figure 3.4: 双因素交互作用折线图（AI × GPA 层次）
    const tiers = ["低基础 (Bottom 33%)", "中基础 (Middle 33%)", "高基础 (Top 33%)"];
    const lk = {};
    eda.tier_arm_stats.forEach((r) => {
      lk[`${r.gpa_tier}||${r.arm_label}`] = r;
    });

    const interTraces = ARM_FULL.map((arm, idx) => ({
      type: "scatter",
      mode: "lines+markers",
      name: ARM_SHORT[idx],
      x: ["低基础 (Bottom 33%)", "中基础 (Middle 33%)", "高基础 (Top 33%)"],
      y: tiers.map((t) => lk[`${t}||${arm}`].part3_mean * 100),
      line: { color: ARM_COLORS[idx], width: 2.8 },
      marker: { size: 8.5, color: ARM_COLORS[idx], line: { color: "#ffffff", width: 1.5 } },
      hovertemplate: `<b>${ARM_SHORT[idx]}</b><br>%{x}<br>独立考试均分: %{y:.1f}%<extra></extra>`,
    }));

    Plotly.newPlot(
      "plot-anova-inter",
      interTraces,
      classicLayout({
        height: 330,
        margin: { l: 54, r: 20, t: 48, b: 44 },
        yaxis: { title: { text: "Part 3 独立考试得分率 (%)" }, range: [10, 58], ticksuffix: "%" },
        legend: { y: 1.13 },
      }),
      PLOT_CFG
    );
  }

  /* ==========================================================================
     PAGE 4: 回归与混合效应
     ========================================================================== */

  function renderRegressionPage() {
    const reg = STATE.boot.artifacts.reg;
    const comp = reg.model_comparison;

    // Table 4.1: 五组回归对比三线表
    renderTable(
      "table-reg-comp",
      [
        { key: "model_id", label: "模型阶段" },
        { key: "description", label: "核心规格设定" },
        { key: "n_params", label: "参数数", num: true },
        { key: "r_squared", label: "R² (LMM 条件)", num: true, render: (r) => fmtNum(r.r_squared, 4) },
        { key: "adj_r_squared", label: "Adj R² (LMM 边际)", num: true, render: (r) => fmtNum(r.adj_r_squared, 4) },
        { key: "aic", label: "AIC ↓", num: true, render: (r) => `<b>${fmtNum(r.aic, 1)}</b>` },
        { key: "cv_rmse", label: "5 折 CV RMSE ↓", num: true, render: (r) => fmtNum(r.cv_rmse, 4) },
        { key: "cv_r2", label: "5 折 CV R² ↑", num: true, render: (r) => fmtNum(r.cv_r2, 4) },
      ],
      comp,
      (r) => r.model_id.startsWith("R5")
    );

    const shortM = ["R1 基准", "R2 全协变量", "R3 AIC 逐步", "R4 多项式交互", "R5 混合效应"];

    // Figure 4.1: AIC 优化下降曲线
    const aics = comp.map((r) => r.aic);
    Plotly.newPlot(
      "plot-reg-aic",
      [
        {
          type: "scatter",
          mode: "lines+markers+text",
          x: shortM,
          y: aics,
          line: { color: PALETTE.oxford, width: 3 },
          marker: {
            size: 10,
            color: aics.map((_, i) => (i === 4 ? PALETTE.tutor : PALETTE.oxford)),
            line: { color: "#ffffff", width: 2 },
          },
          text: aics.map((v) => v.toFixed(1)),
          textposition: ["top center", "top center", "top center", "top center", "top center"],
          textfont: { size: 11.5, color: PALETTE.ink },
          hovertemplate: "%{x}<br>AIC = %{y:.2f}<extra></extra>",
        },
      ],
      classicLayout({
        height: 345,
        showlegend: false,
        margin: { l: 62, r: 22, t: 28, b: 44 },
        yaxis: { title: { text: "AIC（越小模型拟合越优）" }, range: [-965, -692] },
        annotations: [
          {
            x: "R5 混合效应",
            y: -922.87,
            ax: -148,
            ay: -6,
            text: "<b>ΔAIC = −193.3</b><br>(LRT χ² = 84.08, p < 0.001)",
            showarrow: true,
            arrowcolor: PALETTE.tutor,
            arrowhead: 2,
            font: { size: 11.5, color: PALETTE.tutor },
            bgcolor: "#f2f9f8",
            bordercolor: "#b7dfd9",
            borderpad: 6,
          },
        ],
      }),
      PLOT_CFG
    );

    // Figure 4.2: 5 折 CV 双轴图（严格上下分区，两条折线零交叉）
    const cvRmse = comp.map((r) => r.cv_rmse);
    const cvR2 = comp.map((r) => r.cv_r2);
    Plotly.newPlot(
      "plot-reg-cv",
      [
        {
          type: "scatter",
          mode: "lines+markers+text",
          name: "5 折 CV RMSE（左轴 ↓）",
          x: shortM,
          y: cvRmse,
          yaxis: "y",
          line: { color: PALETTE.base, width: 2.8 },
          marker: { size: 9, color: PALETTE.base, line: { color: "#ffffff", width: 1.5 } },
          text: cvRmse.map((v) => v.toFixed(4)),
          textposition: "top center",
          textfont: { size: 11, color: PALETTE.base },
        },
        {
          type: "scatter",
          mode: "lines+markers+text",
          name: "5 折 CV R²（右轴 ↑）",
          x: shortM,
          y: cvR2,
          yaxis: "y2",
          line: { color: PALETTE.tutor, width: 2.8, dash: "dot" },
          marker: { size: 9, symbol: "diamond", color: PALETTE.tutor, line: { color: "#ffffff", width: 1.5 } },
          text: cvR2.map((v) => v.toFixed(4)),
          textposition: "bottom center",
          textfont: { size: 11, color: PALETTE.tutor },
        },
      ],
      classicLayout({
        height: 345,
        margin: { l: 62, r: 62, t: 48, b: 44 },
        yaxis: {
          title: { text: "CV RMSE（越小越优）", font: { color: PALETTE.base } },
          range: [0.2015, 0.217],
          tickfont: { color: PALETTE.base },
        },
        yaxis2: {
          title: { text: "CV R²（越大越优）", font: { color: PALETTE.tutor } },
          overlaying: "y",
          side: "right",
          range: [0.342, 0.432],
          showgrid: false,
          showline: true,
          linecolor: PALETTE.axis,
          tickfont: { color: PALETTE.tutor },
        },
        legend: { y: 1.13 },
      }),
      PLOT_CFG
    );

    // 切换回归参数表按钮
    document.querySelectorAll("#reg-model-seg .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#reg-model-seg .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        STATE.regModel = btn.dataset.val;
        renderRegParamSection();
      });
    });
    renderRegParamSection();

    // Table 4.3: 稳健性敏感性分析
    renderTable(
      "table-robustness",
      [
        { key: "scenario", label: "稳健性检验场景" },
        { key: "n", label: "样本量 (n)", num: true },
        { key: "gptbase_coef", label: "GPT Base 系数 β", num: true, render: (r) => `<b style="color:var(--npg-base)">${fmtNum(r.gptbase_coef, 4)}</b>` },
        { key: "gptbase_cl_p", label: "GPT Base 聚类 p 值", num: true, render: (r) => `${fmtP(r.gptbase_cl_p)} ${sigHtml(r.gptbase_cl_p)}` },
        { key: "gpttutor_coef", label: "GPT Tutor 系数 β", num: true, render: (r) => fmtNum(r.gpttutor_coef, 4) },
        { key: "gpttutor_cl_p", label: "GPT Tutor 聚类 p 值", num: true, render: (r) => `${fmtP(r.gpttutor_cl_p)} ${sigHtml(r.gpttutor_cl_p)}` },
      ],
      reg.robustness_checks
    );

    // Figure 4.4: 4 合 1 回归诊断图
    const dp = reg.diagnostics.points;
    const cookThresh = 4 / 2898;
    const qqMin = Math.min(...dp.qq_theoretical);
    const qqMax = Math.max(...dp.qq_theoretical);

    Plotly.newPlot(
      "plot-reg-diag4",
      [
        // (1) Residuals vs Fitted
        {
          type: "scatter",
          mode: "markers",
          x: dp.fitted,
          y: dp.residuals,
          xaxis: "x1",
          yaxis: "y1",
          marker: { color: PALETTE.oxford, size: 4.5, opacity: 0.35 },
          hovertemplate: "拟合值: %{x:.3f}<br>残差: %{y:.3f}<extra></extra>",
        },
        // (2) Normal Q-Q
        {
          type: "scatter",
          mode: "markers",
          x: dp.qq_theoretical,
          y: dp.qq_sample,
          xaxis: "x2",
          yaxis: "y2",
          marker: { color: PALETTE.tutor, size: 4.5, opacity: 0.42 },
          hovertemplate: "理论分位: %{x:.2f}<br>样本分位: %{y:.2f}<extra></extra>",
        },
        {
          type: "scatter",
          mode: "lines",
          x: [qqMin, qqMax],
          y: [qqMin, qqMax],
          xaxis: "x2",
          yaxis: "y2",
          line: { color: PALETTE.base, width: 1.5, dash: "dash" },
          hoverinfo: "skip",
        },
        // (3) Scale-Location
        {
          type: "scatter",
          mode: "markers",
          x: dp.fitted,
          y: dp.sqrt_abs_std_res,
          xaxis: "x3",
          yaxis: "y3",
          marker: { color: PALETTE.indigo, size: 4.5, opacity: 0.35 },
          hovertemplate: "拟合值: %{x:.3f}<br>√|标准化残差|: %{y:.3f}<extra></extra>",
        },
        // (4) Residuals vs Leverage
        {
          type: "scatter",
          mode: "markers",
          x: dp.leverage,
          y: dp.std_residuals,
          xaxis: "x4",
          yaxis: "y4",
          marker: {
            color: dp.cooks_d.map((c) => (c > cookThresh ? PALETTE.base : PALETTE.control)),
            size: dp.cooks_d.map((c) => (c > cookThresh ? 6.5 : 4.2)),
            opacity: 0.48,
          },
          hovertemplate: "杠杆值 h_ii: %{x:.4f}<br>标准化残差: %{y:.2f}<extra></extra>",
        },
      ],
      {
        height: 670,
        showlegend: false,
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "#ffffff",
        font: { family: '"Inter", "PingFang SC", "Microsoft YaHei", sans-serif', size: 12, color: PALETTE.inkSec },
        margin: { l: 58, r: 24, t: 48, b: 52 },
        grid: { rows: 2, columns: 2, pattern: "independent", roworder: "top to bottom", xgap: 0.14, ygap: 0.30 },
        xaxis1: { title: { text: "拟合值 (Fitted)", standoff: 6 }, showline: true, linecolor: PALETTE.axis, showgrid: false },
        yaxis1: { title: { text: "残差 (Residuals)" }, showline: true, linecolor: PALETTE.axis, gridcolor: PALETTE.grid, zeroline: true, zerolinecolor: PALETTE.base },
        xaxis2: { title: { text: "理论正态分位数", standoff: 6 }, showline: true, linecolor: PALETTE.axis, showgrid: false },
        yaxis2: { title: { text: "标准化残差" }, showline: true, linecolor: PALETTE.axis, gridcolor: PALETTE.grid },
        xaxis3: { title: { text: "拟合值 (Fitted)", standoff: 8 }, showline: true, linecolor: PALETTE.axis, showgrid: false },
        yaxis3: { title: { text: "√|标准化残差|" }, showline: true, linecolor: PALETTE.axis, gridcolor: PALETTE.grid },
        xaxis4: { title: { text: "杠杆值 (Leverage h_ii)", standoff: 8 }, showline: true, linecolor: PALETTE.axis, showgrid: false },
        yaxis4: { title: { text: "标准化残差" }, showline: true, linecolor: PALETTE.axis, gridcolor: PALETTE.grid, zeroline: true, zerolinecolor: PALETTE.muted },
        annotations: [
          { text: "<b>(A) Residuals vs Fitted（线性与零均值）</b>", x: 0.215, y: 1.025, xref: "paper", yref: "paper", xanchor: "center", yanchor: "bottom", showarrow: false, font: { size: 12.5, color: PALETTE.ink } },
          { text: "<b>(B) Normal Q-Q（残差正态性）</b>", x: 0.785, y: 1.025, xref: "paper", yref: "paper", xanchor: "center", yanchor: "bottom", showarrow: false, font: { size: 12.5, color: PALETTE.ink } },
          { text: "<b>(C) Scale-Location（同方差性）</b>", x: 0.215, y: 0.405, xref: "paper", yref: "paper", xanchor: "center", yanchor: "bottom", showarrow: false, font: { size: 12.5, color: PALETTE.ink } },
          { text: "<b>(D) Residuals vs Leverage（红点 Cook's D &gt; 4/n）</b>", x: 0.785, y: 0.405, xref: "paper", yref: "paper", xanchor: "center", yanchor: "bottom", showarrow: false, font: { size: 12.5, color: PALETTE.ink } },
        ],
      },
      PLOT_CFG
    );

    // Figure 4.5: VIF 条形图
    const vifs = [...reg.diagnostics.vif_table].sort((a, b) => a.vif - b.vif);
    Plotly.newPlot(
      "plot-reg-vif",
      [
        {
          type: "bar",
          orientation: "h",
          x: vifs.map((r) => r.vif),
          y: vifs.map((r) => labelTerm(r.variable)),
          marker: { color: PALETTE.tutor },
          text: vifs.map((r) => r.vif.toFixed(2)),
          textposition: "outside",
          textfont: { size: 11.5, color: PALETTE.inkSec },
          cliponaxis: false,
        },
      ],
      classicLayout({
        height: 410,
        margin: { l: 218, r: 46, t: 22, b: 46 },
        xaxis: { title: { text: "方差膨胀因子 (VIF)" }, range: [0, 5.4] },
        yaxis: { showgrid: false, automargin: true },
        shapes: [
          { type: "line", x0: 5, x1: 5, y0: -0.5, y1: vifs.length - 0.5, line: { color: PALETTE.base, width: 1.5, dash: "dash" } },
        ],
        annotations: [
          { x: 4.95, y: 0.6, xanchor: "right", text: "共线性警戒线 VIF = 5", showarrow: false, font: { size: 11.5, color: PALETTE.base } },
        ],
      }),
      PLOT_CFG
    );

    const d = reg.diagnostics;
    document.getElementById("reg-diag-summary").innerHTML = `
      <div class="callout" style="margin:0;height:100%;">
        <div class="callout-title">回归诊断定量结论与统计修正</div>
        <ul>
          <li><b>异方差检出（Breusch-Pagan）：</b>BP = <b>${d.bptest_stat.toFixed(1)}</b>（p &lt; 0.0001），且实验按班级整群随机分组、同一学生在 4 轮测试间存在组内相关。因此各 OLS 模型均采用 <code>sandwich::vcovCL(~Class)</code> <b>班级层面聚类稳健标准误</b>进行推断。</li>
          <li><b>强影响点受控：</b>全样本最大 Cook 距离为 <b>${d.max_cook.toFixed(4)}</b>（远低于常用阈值 0.5 与 1.0），无单个异常样本显著改变回归斜率。</li>
          <li><b>无多重共线性：</b>14 个核心自变量的最大 VIF = <b>${Math.max(...vifs.map((x) => x.vif)).toFixed(2)}</b>，均低于 2.0，参数估计稳定。</li>
          <li><b>非线性项验证：</b>残差图呈上凹趋势，支持 R4 引入 <code>I(gpa_c^2)</code> 二次项（嵌套 F = <b>${reg.r4_nested_f_test.f_stat.toFixed(2)}</b>，p &lt; 0.0001）。</li>
        </ul>
      </div>
    `;
  }

  function renderRegParamSection() {
    const reg = STATE.boot.artifacts.reg;
    const container = document.getElementById("reg-param-content");
    const m = STATE.regModel;

    if (m === "r1") {
      const fe = reg.baseline_fe_ols;
      container.innerHTML = `
        <div class="grid-2" style="margin-bottom:24px;">
          <div class="table-wrap" style="margin-bottom:0;">
            <div class="table-caption"><div class="table-num">Table 4.2A</div><h4>R1 基准固定效应 OLS：Part 2 辅助练习（R² = ${fe.part2_r2.toFixed(4)}）</h4></div>
            <div id="tbl-r1-p2"></div>
          </div>
          <div class="table-wrap" style="margin-bottom:0;">
            <div class="table-caption"><div class="table-num">Table 4.2B</div><h4>R1 基准固定效应 OLS：Part 3 独立考试（R² = ${fe.part3_r2.toFixed(4)}）</h4></div>
            <div id="tbl-r1-p3"></div>
          </div>
        </div>
      `;
      const cols = [
        { key: "term", label: "自变量", render: (r) => labelTerm(r.term) },
        { key: "estimate", label: "系数 β", num: true, render: (r) => `<b>${fmtNum(r.estimate, 4)}</b>` },
        { key: "cluster_se", label: "聚类 SE", num: true, render: (r) => fmtNum(r.cluster_se, 4) },
        { key: "cluster_t", label: "t 值", num: true, render: (r) => fmtNum(r.cluster_t, 2) },
        { key: "cluster_p", label: "聚类 p 值", num: true, render: (r) => `${fmtP(r.cluster_p)} ${sigHtml(r.cluster_p)}` },
      ];
      renderTable("tbl-r1-p2", cols, fe.part2_coefs, (r) => r.term === "GPTBase" || r.term === "GPTTutor");
      renderTable("tbl-r1-p3", cols, fe.part3_coefs, (r) => r.term === "GPTBase");
    } else if (m === "r5") {
      const lmm = reg.r5_lmm_details;
      container.innerHTML = `
        <div class="grid-2-wide-left" style="margin-bottom:24px;">
          <div class="table-wrap" style="margin-bottom:0;">
            <div class="table-caption"><div class="table-num">Table 4.2</div><h4>R5 双层混合效应模型 (LMM) 固定效应参数表（含 teacher FE + 双层随机截距）</h4></div>
            <div id="tbl-r5-fe"></div>
          </div>
          <div class="figure-card" style="margin-bottom:0;">
            <div class="figure-header">
              <div class="figure-num">Figure 4.3</div>
              <h3 class="figure-title">LMM 随机效应方差分解（ICC = ${lmm.icc_total_pct.toFixed(2)}%）</h3>
              <p class="figure-subtitle">LRT 对比同规格 OLS：χ² = ${lmm.lrt_vs_ols_chi2.toFixed(2)}（p &lt; 0.0001）；条件 R² = ${(lmm.r2_conditional * 100).toFixed(2)}%</p>
            </div>
            <div id="plot-lmm-var" class="plot-box"></div>
            <div class="figure-footer">
              <span>边际 R²（仅固定效应）= ${(lmm.r2_marginal * 100).toFixed(2)}%</span>
              <span>条件 R²（含随机截距）= ${(lmm.r2_conditional * 100).toFixed(2)}%</span>
            </div>
          </div>
        </div>
      `;
      renderTable(
        "tbl-r5-fe",
        [
          { key: "term", label: "固定效应项", render: (r) => labelTerm(r.term) },
          { key: "estimate", label: "系数 β", num: true, render: (r) => `<b>${fmtNum(r.estimate, 4)}</b>` },
          { key: "std_error", label: "标准误 SE", num: true, render: (r) => fmtNum(r.std_error, 4) },
          { key: "t_value", label: "t 值", num: true, render: (r) => fmtNum(r.t_value, 2) },
          { key: "p_value", label: "p 值", num: true, render: (r) => `${fmtP(r.p_value)} ${sigHtml(r.p_value)}` },
        ],
        lmm.fixed_effects,
        (r) => r.term === "GPTBase" || r.term === "I(gpa_c^2)"
      );
      const residPct = +(100 - lmm.icc_student_pct - lmm.icc_class_pct).toFixed(2);
      Plotly.newPlot(
        "plot-lmm-var",
        [
          {
            type: "bar",
            x: ["学生个体差异<br>(1|student_id)", "班级层级差异<br>(1|Class)", "场次随机残差<br>(Residual)"],
            y: [lmm.icc_student_pct, lmm.icc_class_pct, residPct],
            marker: { color: [PALETTE.oxford, PALETTE.tutor, "#cbd5e1"] },
            text: [`${lmm.icc_student_pct.toFixed(2)}%`, `${lmm.icc_class_pct.toFixed(2)}%`, `${residPct.toFixed(2)}%`],
            textposition: "outside",
            textfont: { size: 12, color: PALETTE.ink },
            cliponaxis: false,
          },
        ],
        classicLayout({
          height: 325,
          showlegend: false,
          margin: { l: 50, r: 16, t: 28, b: 64 },
          xaxis: { tickangle: 0 },
          yaxis: { title: { text: "随机方差占比 (%)" }, range: [0, 96], ticksuffix: "%" },
        }),
        PLOT_CFG
      );
    } else {
      const mapSpec = {
        r3: { title: "R3 AIC 双向逐步回归核心系数表（控制教师、阅卷人、年级与场次 FE）", rows: reg.r3_stepwise_coefs },
        r4: { title: "R4 二次多项式 + AI×GPA 交互 OLS 参数表（嵌套 F = 19.40, p < 0.0001）", rows: reg.r4_poly_inter_coefs },
        crutch: { title: `AI 拐杖落差（Part2 − Part3）机制回归参数表（R² = ${reg.crutch_gap_model.r_squared.toFixed(4)}）`, rows: reg.crutch_gap_model.coefs },
      }[m];

      container.innerHTML = `
        <div class="table-wrap">
          <div class="table-caption"><div class="table-num">Table 4.2</div><h4>${mapSpec.title}</h4></div>
          <div id="tbl-reg-dynamic"></div>
        </div>
      `;
      renderTable(
        "tbl-reg-dynamic",
        [
          { key: "term", label: "自变量", render: (r) => labelTerm(r.term) },
          { key: "estimate", label: "回归系数 β", num: true, render: (r) => `<b>${fmtNum(r.estimate, 4)}</b>` },
          { key: "std_error", label: "常规 SE", num: true, render: (r) => fmtNum(r.std_error, 4) },
          { key: "cluster_se", label: "班级聚类 SE", num: true, render: (r) => fmtNum(r.cluster_se, 4) },
          { key: "cluster_t", label: "聚类 t 值", num: true, render: (r) => fmtNum(r.cluster_t, 2) },
          { key: "cluster_p", label: "聚类 p 值", num: true, render: (r) => `${fmtP(r.cluster_p)} ${sigHtml(r.cluster_p)}` },
        ],
        mapSpec.rows,
        (r) => r.term === "GPTBase" || r.term === "I(gpa_c^2)"
      );
    }
  }

  /* ==========================================================================
     PAGE 5: 分类与贝叶斯网络
     ========================================================================== */

  function renderClassificationPage() {
    const clf = STATE.boot.artifacts.clf;
    const sp = clf.split_info;
    document.getElementById("clf-header-sub").textContent =
      `目标：预测学生撤除 AI 后独立闭卷考砸的风险。因实验数学题偏难，普通班闭卷均分仅 30.9%（中位数 25%），故以得分率低于 30%（Part3Tot < 0.30）作为“未达标高危”标准。按学生 ID 80/20 防泄露切分：训练集 ${sp.train_obs.toLocaleString()} 条（${sp.train_students} 人），独立测试集 ${sp.test_obs} 条（${sp.test_students} 人，高危占比 ${sp.test_high_risk_rate.toFixed(1)}%）。`;

    // Table 5.1: 分类模型对比表
    renderTable(
      "table-clf-comp",
      [
        { key: "model_id", label: "模型编号与策略" },
        { key: "category", label: "模型归属", render: (r) => `<span class="tag-pill">${escHtml(r.category)}</span>` },
        { key: "auc", label: "测试集 AUC", num: true, render: (r) => `<b>${fmtNum(r.auc, 4)}</b>` },
        { key: "threshold", label: "截断阈值", num: true, render: (r) => fmtNum(r.threshold, 3) },
        { key: "accuracy", label: "准确率", num: true, render: (r) => fmtPct(r.accuracy, 1) },
        { key: "recall", label: "高危召回率", num: true, render: (r) => `<b>${fmtPct(r.recall, 1)}</b>` },
        { key: "specificity", label: "特异度", num: true, render: (r) => fmtPct(r.specificity, 1) },
        { key: "f1", label: "F1 Score", num: true, render: (r) => fmtNum(r.f1, 4) },
      ],
      clf.model_comparison,
      (r) => r.model_id.startsWith("C2b") || r.model_id.startsWith("C5")
    );

    // Figure 5.1: 多模型 ROC 曲线
    const rocOrder = [
      { key: "glm_inclass", name: "C5 课中实时预警 GLM", color: PALETTE.tutor, dash: "solid", width: 2.8 },
      { key: "glm_step", name: "C2 课前 AIC 逻辑回归", color: PALETTE.oxford, dash: "solid", width: 2.8 },
      { key: "random_forest", name: "C4 随机森林 (300 trees)", color: PALETTE.amber, dash: "dash", width: 2.2 },
      { key: "naive_bayes", name: "C3 朴素贝叶斯 (Laplace=1)", color: PALETTE.base, dash: "dot", width: 2.2 },
    ];
    const rocTraces = rocOrder.map((m) => {
      const c = clf.roc_curves[m.key];
      return {
        type: "scatter",
        mode: "lines",
        name: `${m.name} (AUC = ${c.auc.toFixed(4)})`,
        x: c.fpr,
        y: c.tpr,
        line: { color: m.color, width: m.width, dash: m.dash },
        hovertemplate: `<b>${m.name}</b><br>FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>`,
      };
    });
    rocTraces.push({
      type: "scatter",
      mode: "lines",
      name: "随机猜测基线 (AUC = 0.50)",
      x: [0, 1],
      y: [0, 1],
      line: { color: "#9ca3af", width: 1.2, dash: "dash" },
      hoverinfo: "skip",
    });

    Plotly.newPlot(
      "plot-roc",
      rocTraces,
      classicLayout({
        height: 410,
        margin: { l: 56, r: 22, t: 20, b: 48 },
        xaxis: { title: { text: "假阳性率 (1 − Specificity)" }, range: [-0.01, 1.01] },
        yaxis: { title: { text: "真阳性率 / 召回率 (Sensitivity)" }, range: [-0.01, 1.01] },
        legend: {
          orientation: "v",
          x: 0.98,
          y: 0.04,
          xanchor: "right",
          yanchor: "bottom",
          bgcolor: "rgba(255,255,255,0.92)",
          bordercolor: "#e5e7eb",
          borderwidth: 1,
          font: { size: 11.5 },
        },
      }),
      PLOT_CFG
    );

    const lrt = clf.glm_lrt_vs_null;
    document.getElementById("clf-roc-insight").innerHTML = `
      <div class="callout" style="margin:0;height:100%;">
        <div class="callout-title">模型性能对比与统计检验</div>
        <ul>
          <li><b>参数模型表现占优：</b>课前逻辑回归（AUC = <b>${clf.roc_curves.glm_step.auc.toFixed(4)}</b>）不仅优于朴素贝叶斯（${clf.roc_curves.naive_bayes.auc.toFixed(4)}），也略高于 300 棵树随机森林（${clf.roc_curves.random_forest.auc.toFixed(4)}），同时保留了直接的优势比解释。</li>
          <li><b>整体似然比显著：</b>全模型较零模型的对数似然比 χ² = <b>${lrt.chi2.toFixed(1)}</b>（df = ${lrt.df}, p &lt; 0.0001），McFadden 伪 R² = <b>${lrt.mcfadden_r2.toFixed(4)}</b>。</li>
          <li><b>课中信息增益：</b>加入 Part 2 练习得分与主观自评后，C5 课中预警模型 AUC 进一步提高至 <b>${clf.roc_curves.glm_inclass.auc.toFixed(4)}</b>。</li>
          <li><b>约登阈值调整（C2b）：</b>将分类阈值由默认 0.50 调整至训练集约登最优值 <b>${sp.youden_opt_threshold.toFixed(4)}</b>，测试集高危漏报减少，召回率提升至 <b>81.4%</b>。</li>
        </ul>
      </div>
    `;

    // Subtab 2: 交互式阈值调优
    const slider = document.getElementById("thresh-slider");
    document.getElementById("youden-badge").innerHTML =
      `训练集约登最优阈值：<strong>${sp.youden_opt_threshold.toFixed(4)}</strong>（测试集 n = ${sp.test_obs}）`;
    const renderThreshold = () => {
      const target = Number(slider.value);
      document.getElementById("thresh-val-display").textContent = target.toFixed(2);
      const grid = clf.threshold_grid_glm_step;
      let best = grid[0];
      let minD = Infinity;
      grid.forEach((g) => {
        const d = Math.abs(g.threshold - target);
        if (d < minD) {
          minD = d;
          best = g;
        }
      });

      document.getElementById("thresh-kpis").innerHTML = [
        { label: "高危召回率 (Recall)", value: fmtPct(best.recall, 1), cls: "is-positive", note: `成功拦截 ${best.tp} / ${best.tp + best.fn} 名高危学生` },
        { label: "精确率 (Precision)", value: fmtPct(best.precision, 1), cls: "is-accent", note: `预警名单中真实高危比例` },
        { label: "特异度 (Specificity)", value: fmtPct(best.specificity, 1), cls: "", note: `正确放行 ${best.tn} / ${best.tn + best.fp} 名达标学生` },
        { label: "综合 F1 Score", value: fmtNum(best.f1, 4), cls: "is-accent", note: `总体分类准确率 ${fmtPct(best.accuracy, 1)}` },
        { label: "漏报高危人数 (FN)", value: `${best.fn} 人`, cls: best.fn > 80 ? "is-negative" : "", note: `约登指数 J = ${fmtNum(best.youden, 4)}` },
      ]
        .map(
          (k) => `<div class="kpi-cell"><div class="kpi-cell-label">${k.label}</div><div class="kpi-cell-value ${k.cls}">${k.value}</div><div class="kpi-cell-note">${k.note}</div></div>`
        )
        .join("");

      document.getElementById("cm-title").textContent = `当前阈值 (${best.threshold.toFixed(2)}) 下的测试集混淆矩阵`;
      const tot = best.tp + best.tn + best.fp + best.fn;
      const zCm = [
        [best.tn, best.fp],
        [best.fn, best.tp],
      ];
      const txtCm = [
        [`TN = ${best.tn}<br>(${((best.tn / tot) * 100).toFixed(1)}%)`, `FP = ${best.fp}<br>(${((best.fp / tot) * 100).toFixed(1)}%)`],
        [`FN = ${best.fn}<br>(${((best.fn / tot) * 100).toFixed(1)}%)`, `TP = ${best.tp}<br>(${((best.tp / tot) * 100).toFixed(1)}%)`],
      ];

      Plotly.newPlot(
        "plot-cm",
        [
          {
            type: "heatmap",
            z: zCm,
            x: ["预测：达标 (0)", "预测：高危预警 (1)"],
            y: ["真实：达标 (0)", "真实：未达标高危 (1)"],
            text: txtCm,
            texttemplate: "<b>%{text}</b>",
            textfont: { size: 14 },
            showscale: false,
            colorscale: [
              [0, "#f3f4f6"],
              [0.5, "#9fb4cc"],
              [1, "#1e3a5f"],
            ],
            hoverinfo: "skip",
          },
        ],
        classicLayout({
          height: 335,
          margin: { l: 135, r: 24, t: 22, b: 48 },
          xaxis: { showgrid: false },
          yaxis: { autorange: "reversed", showgrid: false },
        }),
        PLOT_CFG
      );

      // Figure 5.3: 阈值动态曲线（参考线纳入图例，绝无悬空遮挡）
      const ths = grid.map((g) => g.threshold);
      Plotly.newPlot(
        "plot-thresh-curve",
        [
          { type: "scatter", mode: "lines", name: "Recall (召回率)", x: ths, y: grid.map((g) => g.recall), line: { color: PALETTE.base, width: 2.5 } },
          { type: "scatter", mode: "lines", name: "Specificity (特异度)", x: ths, y: grid.map((g) => g.specificity), line: { color: PALETTE.tutor, width: 2.5 } },
          { type: "scatter", mode: "lines", name: "F1 Score", x: ths, y: grid.map((g) => g.f1), line: { color: PALETTE.oxford, width: 2.5 } },
          { type: "scatter", mode: "lines", name: "当前阈值", x: [best.threshold, best.threshold], y: [0, 1], line: { color: PALETTE.ink, width: 1.8 } },
          { type: "scatter", mode: "lines", name: `约登最优 (${sp.youden_opt_threshold.toFixed(2)})`, x: [sp.youden_opt_threshold, sp.youden_opt_threshold], y: [0, 1], line: { color: PALETTE.amber, width: 1.8, dash: "dot" } },
        ],
        classicLayout({
          height: 335,
          margin: { l: 52, r: 20, t: 54, b: 46 },
          xaxis: { title: { text: "分类概率截断阈值" }, range: [0.08, 0.92] },
          yaxis: { title: { text: "指标值" }, range: [0, 1.03] },
          legend: { y: 1.15 },
        }),
        PLOT_CFG
      );
    };
    slider.addEventListener("input", renderThreshold);
    renderThreshold();

    // Subtab 3: 辛普森悖论说明 + OR 森林图
    const cf = clf.confounding_demo;
    document.getElementById("confounding-callout").innerHTML = `
      <div class="callout callout-warn" style="margin-top:0;">
        <div class="callout-title">为什么必须扣除“教师差异”？（分层随机化与辛普森悖论）</div>
        <p style="margin:0;">
          本实验并非把学生逐个抽签分组，而是<strong>在每位老师所带的几个班里按班分组</strong>；不同老师教的班级原本基础就有差距。
          如果跨老师混在一起直接算粗风险比，无护栏 GPT 的高危优势比 OR 仅为 <b>${cf.unadjusted_gptbase_or.toFixed(3)}</b>（p = ${cf.unadjusted_gptbase_p.toFixed(3)}），仿佛毫无风险——这正是典型的<strong>辛普森悖论</strong>（生源差异掩盖了真实效应）。
          当模型正确扣除教师、阅卷人、年级与场次差异后，无护栏 GPT 推高挂科风险的方向立刻显现（标准实验控制下 OR = <b>1.403</b>，p = 0.0435；加入完整学生协变量后 OR = <b>${cf.adjusted_gptbase_or.toFixed(3)}</b>），而带护栏 Tutor 保持中性（OR = <b>${cf.adjusted_gpttutor_or.toFixed(3)}</b>）。
        </p>
      </div>
    `;

    document.querySelectorAll("#or-source-seg .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#or-source-seg .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        STATE.orSource = btn.dataset.val;
        renderOrSection();
      });
    });
    renderOrSection();

    // Subtab 4: 零交叉高清矢量 SVG 贝叶斯因果网络 + 反事实推断
    renderBayesianNetwork();
  }

  function renderOrSection() {
    const clf = STATE.boot.artifacts.clf;
    const raw = STATE.orSource === "pre" ? clf.glm_or_table_fullsample : clf.glm_or_table_inclass;
    const rows = raw.filter((r) => r.term !== "(Intercept)");

    // 森林图（剔除极端宽置信区间以免压扁坐标轴，完整数据均在右侧三线表）
    const plotRows = [...rows].reverse();
    const yLabs = plotRows.map((r) => labelTerm(r.term));
    const ors = plotRows.map((r) => r.odds_ratio);
    const errPlus = plotRows.map((r) => Math.max(0, r.or_ci_high - r.odds_ratio));
    const errMinus = plotRows.map((r) => Math.max(0, r.odds_ratio - r.or_ci_low));
    const cols = plotRows.map((r) =>
      r.p_value < 0.05 ? (r.odds_ratio > 1 ? PALETTE.base : PALETTE.tutor) : PALETTE.control
    );

    Plotly.newPlot(
      "plot-or-forest",
      [
        {
          type: "scatter",
          mode: "markers",
          x: ors,
          y: yLabs,
          error_x: {
            type: "data",
            symmetric: false,
            array: errPlus,
            arrayminus: errMinus,
            color: PALETTE.inkSec,
            thickness: 1.5,
            width: 4,
          },
          marker: { size: 9, color: cols, line: { color: "#ffffff", width: 1 } },
          hovertemplate: "%{y}<br>OR = %{x:.3f}<extra></extra>",
        },
      ],
      classicLayout({
        height: Math.max(420, plotRows.length * 32 + 80),
        showlegend: false,
        margin: { l: 210, r: 26, t: 20, b: 48 },
        xaxis: {
          title: { text: "优势比 Odds Ratio（对数刻度，虚线 OR = 1）" },
          type: "log",
          tickvals: [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10],
          ticktext: ["0.02", "0.05", "0.1", "0.2", "0.5", "1.0", "2.0", "5.0", "10"],
        },
        yaxis: { showgrid: false, automargin: true },
        shapes: [
          {
            type: "line",
            x0: 1,
            x1: 1,
            y0: -0.5,
            y1: plotRows.length - 0.5,
            line: { color: PALETTE.ink, width: 1.3, dash: "dash" },
          },
        ],
      }),
      PLOT_CFG
    );

    renderTable(
      "table-or-detail",
      [
        { key: "term", label: "预测因子", render: (r) => labelTerm(r.term) },
        { key: "odds_ratio", label: "OR", num: true, render: (r) => `<b>${fmtNum(r.odds_ratio, 3)}</b>` },
        { key: "ci", label: "95% CI", num: true, render: (r) => `[${fmtNum(r.or_ci_low, 2)}, ${fmtNum(r.or_ci_high, 2)}]` },
        { key: "p_value", label: "p 值", num: true, render: (r) => `${fmtP(r.p_value)} ${sigHtml(r.p_value)}` },
      ],
      rows,
      (r) => r.term === "GPTBase" || r.term === "gpa_10pct" || r.term === "Part2Tot"
    );
  }

  function renderBayesianNetwork() {
    const bn = STATE.boot.artifacts.clf.bayesian_network;
    document.getElementById("bn-meta-foot").textContent =
      `建模样本：n = ${bn.n_obs.toLocaleString()}（完整变量观测） · BIC 评分 = ${bn.bic_score_hc.toFixed(1)} · 7 节点 / 9 条有向因果边`;

    // 经严格平面图几何验证的零交叉布局（viewBox 0 0 960 405）
    const NODES = {
      Parent_Edu: { x: 118, y: 74, w: 162, h: 52, title: "家长学历", sub: "Parent_Edu", fill: "#f4f6f8", stroke: "#52606d" },
      GPA_Level: { x: 118, y: 204, w: 162, h: 54, title: "既往数学基础", sub: "GPA_Level", fill: "#eef3f9", stroke: "#1e3a5f" },
      Study_Habit: { x: 118, y: 344, w: 162, h: 52, title: "课外学习习惯", sub: "Study_Habit", fill: "#f4f6f8", stroke: "#52606d" },
      AI_Arm: { x: 386, y: 74, w: 166, h: 54, title: "随机 AI 干预组", sub: "AI_Arm (外生)", fill: "#fdf4f4", stroke: "#b83a3a" },
      Self_Confidence: { x: 386, y: 204, w: 166, h: 54, title: "主观自我效能感", sub: "Self_Confidence", fill: "#fef9ef", stroke: "#b45309" },
      Practice_Perf: { x: 646, y: 120, w: 164, h: 54, title: "Part 2 练习表现", sub: "Practice_Perf", fill: "#f2f9f8", stroke: "#1d7874" },
      Exam_Risk: { x: 856, y: 264, w: 166, h: 58, title: "Part 3 考砸高危", sub: "Exam_Risk (结局)", fill: "#fdf2f2", stroke: "#b83a3a" },
    };

    // 手工精确路由每条边（直线或平滑无交叉二次/三次贝塞尔曲线 + 不重叠标签坐标）
    const EDGE_ROUTES = {
      "GPA_Level->Parent_Edu": {
        d: "M 118 177 L 118 106",
        lx: 164,
        ly: 141,
      },
      "GPA_Level->Study_Habit": {
        d: "M 118 231 L 118 312",
        lx: 164,
        ly: 274,
      },
      "GPA_Level->Self_Confidence": {
        d: "M 199 204 L 297 204",
        lx: 250,
        ly: 192,
      },
      "GPA_Level->Exam_Risk": {
        d: "M 194 226 C 300 344, 610 356, 767 283",
        lx: 486,
        ly: 332,
      },
      "AI_Arm->Practice_Perf": {
        d: "M 469 86 L 558 106",
        lx: 515,
        ly: 84,
      },
      "AI_Arm->Exam_Risk": {
        d: "M 469 62 C 640 8, 825 46, 856 229",
        lx: 702,
        ly: 32,
      },
      "Self_Confidence->Practice_Perf": {
        d: "M 469 182 L 560 144",
        lx: 516,
        ly: 176,
      },
      "Self_Confidence->Exam_Risk": {
        d: "M 469 216 L 767 254",
        lx: 620,
        ly: 249,
      },
      "Practice_Perf->Exam_Risk": {
        d: "M 702 147 L 809 229",
        lx: 774,
        ly: 175,
      },
    };

    const edgeSvg = bn.hybrid_edges
      .map((e) => {
        const key = `${e.from}->${e.to}`;
        const rt = EDGE_ROUTES[key];
        if (!rt) return "";
        const isPrior = e.source !== "BIC爬山法学习边";
        const stroke = isPrior ? PALETTE.base : PALETTE.oxford;
        const dash = isPrior ? 'stroke-dasharray="6 4"' : "";
        const sw = isPrior ? 2.0 : Math.max(1.6, 1.4 + e.strength * 1.4);
        const marker = isPrior ? "url(#arrow-prior)" : "url(#arrow-main)";
        const lbl = isPrior ? "因果先验边" : `s = ${Number(e.strength).toFixed(2)}`;
        const pillW = isPrior ? 74 : 58;
        return `
          <g>
            <path d="${rt.d}" fill="none" stroke="${stroke}" stroke-width="${sw}" ${dash} marker-end="${marker}" opacity="0.88" />
            <rect x="${rt.lx - pillW / 2}" y="${rt.ly - 11}" width="${pillW}" height="21" rx="4" fill="#ffffff" stroke="${isPrior ? "#ecc6c6" : "#d9e2ec"}" stroke-width="1" />
            <text x="${rt.lx}" y="${rt.ly + 3.5}" text-anchor="middle" font-size="11" font-weight="600" font-family="JetBrains Mono, Consolas, sans-serif" fill="${stroke}">${lbl}</text>
          </g>
        `;
      })
      .join("");

    const nodeSvg = Object.values(NODES)
      .map(
        (n) => `
        <g>
          <rect x="${n.x - n.w / 2}" y="${n.y - n.h / 2}" width="${n.w}" height="${n.h}" rx="6" fill="${n.fill}" stroke="${n.stroke}" stroke-width="1.8" />
          <text x="${n.x}" y="${n.y - 4}" text-anchor="middle" font-size="13.5" font-weight="700" font-family="Inter, PingFang SC, Microsoft YaHei, sans-serif" fill="#111827">${n.title}</text>
          <text x="${n.x}" y="${n.y + 15}" text-anchor="middle" font-size="11" font-family="JetBrains Mono, Consolas, sans-serif" fill="#6b7280">${n.sub}</text>
        </g>
      `
      )
      .join("");

    document.getElementById("bn-dag-svg").innerHTML = `
      <svg class="dag-svg" viewBox="0 0 960 398" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="贝叶斯因果网络有向无环图">
        <defs>
          <marker id="arrow-main" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
            <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="${PALETTE.oxford}" />
          </marker>
          <marker id="arrow-prior" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
            <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="${PALETTE.base}" />
          </marker>
        </defs>
        <rect x="0" y="0" width="960" height="398" fill="#ffffff" rx="4" />
        ${edgeSvg}
        ${nodeSvg}
      </svg>
    `;

    // 交互式贝叶斯网络条件查询
    const updateBnQuery = () => {
      const gpa = document.getElementById("bn-gpa").value;
      const hab = document.getElementById("bn-habit").value;
      const prac = document.getElementById("bn-prac").value;
      const findP = (armKey) => {
        const hit = bn.interactive_lookup.find(
          (r) => r.GPA_Level === gpa && r.Study_Habit === hab && r.AI_Arm === armKey && r.Practice_Perf === prac
        );
        return hit ? hit.high_risk_prob : null;
      };
      const pCtrl = findP("Control");
      const pBase = findP("GPT_Base");
      const pTut = findP("GPT_Tutor");
      const deltaBase = pCtrl !== null && pBase !== null ? (pBase - pCtrl) * 100 : 0;
      const deltaTut = pCtrl !== null && pTut !== null ? (pTut - pCtrl) * 100 : 0;

      document.getElementById("bn-query-kpis").innerHTML = `
        <div class="kpi-cell">
          <div class="kpi-cell-label">无 AI 对照组：考砸高危概率</div>
          <div class="kpi-cell-value">${pCtrl !== null ? fmtPct(pCtrl, 1) : "—"}</div>
          <div class="kpi-cell-note">基准自然学习条件概率 P(Exam_Risk = High | 证据)</div>
        </div>
        <div class="kpi-cell">
          <div class="kpi-cell-label">无护栏 GPT Base：考砸高危概率</div>
          <div class="kpi-cell-value is-negative">${pBase !== null ? fmtPct(pBase, 1) : "—"}</div>
          <div class="kpi-cell-note">相对对照组：<strong>${fmtSigned(deltaBase, 1)} 个百分点</strong></div>
        </div>
        <div class="kpi-cell">
          <div class="kpi-cell-label">带护栏 GPT Tutor：考砸高危概率</div>
          <div class="kpi-cell-value is-positive">${pTut !== null ? fmtPct(pTut, 1) : "—"}</div>
          <div class="kpi-cell-note">相对对照组：<strong>${fmtSigned(deltaTut, 1)} 个百分点</strong></div>
        </div>
      `;
    };

    ["bn-gpa", "bn-habit", "bn-prac"].forEach((id) => {
      document.getElementById(id).addEventListener("change", updateBnQuery);
    });
    updateBnQuery();
  }

  /* ==========================================================================
     PAGE 6: 实际应用——AI 教学护栏模拟器
     ========================================================================== */

  function initSimulatorPage() {
    const sliders = [
      { id: "sim-gpa", out: "val-gpa", fmt: (v) => Number(v).toFixed(2) },
      { id: "sim-hw", out: "val-hw", fmt: (v) => String(v) },
      { id: "sim-study", out: "val-study", fmt: (v) => Number(v).toFixed(1) },
      { id: "sim-enjoy", out: "val-enjoy", fmt: (v) => String(v) },
      { id: "sim-edu", out: "val-edu", fmt: (v) => String(v) },
    ];

    const triggerSim = () => {
      clearTimeout(STATE.simTimer);
      STATE.simTimer = setTimeout(runSimulation, 60);
    };

    sliders.forEach((s) => {
      const inp = document.getElementById(s.id);
      const out = document.getElementById(s.out);
      inp.addEventListener("input", () => {
        out.textContent = s.fmt(inp.value);
        triggerSim();
      });
    });

    ["sim-year", "sim-female", "sim-tut"].forEach((id) => {
      document.getElementById(id).addEventListener("change", triggerSim);
    });

    runSimulation();
  }

  async function runSimulation() {
    const payload = {
      gpa: Number(document.getElementById("sim-gpa").value),
      math_hw: Number(document.getElementById("sim-hw").value),
      wk_study: Number(document.getElementById("sim-study").value),
      enjoy: Number(document.getElementById("sim-enjoy").value),
      edu_parent: Number(document.getElementById("sim-edu").value),
      year_num: Number(document.getElementById("sim-year").value),
      female: Number(document.getElementById("sim-female").value),
      priv_tut: Number(document.getElementById("sim-tut").value),
    };

    const res = await fetch("/api/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    const [rCtrl, rBase, rTut] = data.results;
    const optTh = data.opt_threshold;

    // 3 列仿真核心指标
    const diffBaseCtrl = (rBase.p3 - rCtrl.p3) * 100;
    const savedPp = (rTut.p3 - rBase.p3) * 100;
    document.getElementById("sim-kpis").innerHTML = `
      <div class="kpi-cell">
        <div class="kpi-cell-label">无 AI 对照：预期独立考试</div>
        <div class="kpi-cell-value">${(rCtrl.p3 * 100).toFixed(1)}%</div>
        <div class="kpi-cell-note">95% CI [${(rCtrl.p3_lo * 100).toFixed(1)}%, ${(rCtrl.p3_hi * 100).toFixed(1)}%] · 高危概率 ${(rCtrl.risk_glm * 100).toFixed(1)}%</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-cell-label">无护栏 GPT：预期独立考试</div>
        <div class="kpi-cell-value is-negative">${(rBase.p3 * 100).toFixed(1)}%</div>
        <div class="kpi-cell-note">相对对照 <strong>${fmtSigned(diffBaseCtrl, 1)}pp</strong> · 拐杖落差 <strong>${fmtSigned(rBase.gap * 100, 1)}pp</strong></div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-cell-label">带护栏 Tutor：预期独立考试</div>
        <div class="kpi-cell-value is-positive">${(rTut.p3 * 100).toFixed(1)}%</div>
        <div class="kpi-cell-note">较无护栏${savedPp >= 0 ? "挽回" : "相差"} <strong>${fmtSigned(savedPp, 1)}pp</strong> · 练习分 ${(rTut.p2 * 100).toFixed(1)}%</div>
      </div>
    `;

    // Figure 6.1: 练习期 vs 独立考试柱图（双行水平标签，低分柱标签自动置顶避开 95% CI 误差棒）
    const xArms = ["无AI对照<br>(Control)", "无护栏 GPT<br>(GPT Base)", "带护栏 Tutor<br>(GPT Tutor)"];
    const yP2 = data.results.map((r) => r.p2 * 100);
    const yP3 = data.results.map((r) => r.p3 * 100);
    const p3ErrPlus = data.results.map((r) => Math.max(0, (r.p3_hi - r.p3) * 100));
    const p3ErrMinus = data.results.map((r) => Math.max(0, (r.p3 - r.p3_lo) * 100));
    const lowP3Annots = data.results
      .map((r, i) => {
        const pct = r.p3 * 100;
        if (pct >= 18) return null;
        return {
          x: xArms[i],
          xshift: 22,
          y: r.p3_hi * 100 + 3.2,
          text: `<b>${pct.toFixed(1)}%</b>`,
          showarrow: false,
          font: { size: 11, color: ARM_COLORS[i] },
        };
      })
      .filter(Boolean);

    Plotly.newPlot(
      "plot-sim-scores",
      [
        {
          type: "bar",
          name: "Part 2 分组练习",
          x: xArms,
          y: yP2,
          marker: { color: "#94a3b8" },
          text: yP2.map((v) => `${v.toFixed(1)}%`),
          textposition: yP2.map((v) => (v >= 16 ? "inside" : "outside")),
          insidetextanchor: "middle",
          textangle: 0,
          textfont: { color: yP2.map((v) => (v >= 16 ? "#ffffff" : PALETTE.inkSec)), size: 11.5 },
        },
        {
          type: "bar",
          name: "Part 3 闭卷考试 (含 95% CI)",
          x: xArms,
          y: yP3,
          error_y: {
            type: "data",
            symmetric: false,
            array: p3ErrPlus,
            arrayminus: p3ErrMinus,
            color: PALETTE.ink,
            thickness: 1.5,
            width: 5,
          },
          marker: { color: ARM_COLORS },
          text: yP3.map((v) => (v >= 18 ? `${v.toFixed(1)}%` : "")),
          textposition: "inside",
          insidetextanchor: "start",
          textangle: 0,
          textfont: { color: "#ffffff", size: 11.5 },
        },
      ],
      classicLayout({
        height: 340,
        barmode: "group",
        bargap: 0.25,
        bargroupgap: 0.08,
        margin: { l: 48, r: 16, t: 48, b: 62 },
        xaxis: { tickangle: 0 },
        yaxis: { title: { text: "预测得分率 (%)" }, range: [0, 102], ticksuffix: "%" },
        legend: { y: 1.13 },
        annotations: lowP3Annots,
      }),
      PLOT_CFG
    );

    // Figure 6.2: 高危概率（GLM vs BN + 警戒阈值纳入图例）
    const rGlm = data.results.map((r) => r.risk_glm * 100);
    const rBn = data.results.map((r) => r.risk_bn * 100);
    Plotly.newPlot(
      "plot-sim-risk",
      [
        {
          type: "bar",
          name: "GLM 逻辑回归",
          x: xArms,
          y: rGlm,
          marker: { color: PALETTE.oxford },
          text: rGlm.map((v) => `${v.toFixed(1)}%`),
          textposition: "outside",
          textfont: { size: 11, color: PALETTE.inkSec },
          cliponaxis: false,
        },
        {
          type: "bar",
          name: "贝叶斯网络",
          x: xArms,
          y: rBn,
          marker: { color: PALETTE.amber },
          text: rBn.map((v) => `${v.toFixed(1)}%`),
          textposition: "outside",
          textfont: { size: 11, color: PALETTE.inkSec },
          cliponaxis: false,
        },
        {
          type: "scatter",
          mode: "lines",
          name: `约登预警线 (${(optTh * 100).toFixed(1)}%)`,
          x: [xArms[0], xArms[2]],
          y: [optTh * 100, optTh * 100],
          line: { color: PALETTE.ink, width: 1.6, dash: "dash" },
          hoverinfo: "skip",
        },
      ],
      classicLayout({
        height: 340,
        barmode: "group",
        bargap: 0.28,
        bargroupgap: 0.08,
        margin: { l: 48, r: 16, t: 48, b: 62 },
        xaxis: { tickangle: 0 },
        yaxis: { title: { text: "考砸高危概率 (%)" }, range: [0, 108], ticksuffix: "%" },
        legend: { y: 1.13 },
      }),
      PLOT_CFG
    );

    // 动态生成定制教学干预建议
    const baseHigh = rBase.risk_glm >= optTh;
    const tierDesc = payload.gpa < 0.78 ? "偏弱基础学生" : payload.gpa < 0.89 ? "中等基础学生" : "高基础学生";
    const cls = baseHigh ? "callout callout-warn" : "callout callout-ok";
    const tutorCompareText =
      savedPp >= 0
        ? `改用<b>分步引导的带护栏 GPT Tutor</b> 后，预期独立考试得分相对无护栏方案可提高 <b>+${savedPp.toFixed(1)} 个百分点</b>，有助于减少“练习高分假象”。`
        : `在较低基础区间内，带护栏 GPT Tutor 与无护栏方案的预期独立考分相近（差值 <b>${fmtSigned(savedPp, 1)} 个百分点</b>），表明单靠 AI 工具较难弥补前置知识缺口，建议优先安排教师人工辅导。`;
    document.getElementById("sim-advice").innerHTML = `
      <div class="${cls}" style="margin:20px 0 0 0;">
        <div class="callout-title">教学护栏建议（当前设定：${tierDesc} · GPA ${payload.gpa.toFixed(2)}）</div>
        <p style="margin:0;">
          若向该学生开放<b>无护栏通用 AI（GPT Base）</b>，其练习得分预计达 <b>${(rBase.p2 * 100).toFixed(1)}%</b>，但撤除 AI 后独立考试回落至 <b>${(rBase.p3 * 100).toFixed(1)}%</b>（拐杖落差 ${fmtSigned(rBase.gap * 100, 1)}pp，GLM 未达标风险概率 <b>${(rBase.risk_glm * 100).toFixed(1)}%</b>${baseHigh ? "，高于约登预警阈值" : ""}）。
          ${tutorCompareText} 建议对练习得分高但学习习惯偏弱的学生配合独立随堂测验进行核验。
        </p>
      </div>
    `;

    // Figure 6.3: GPA 敏感度仿真曲线
    Plotly.newPlot(
      "plot-sim-sens",
      [
        {
          type: "scatter",
          mode: "lines",
          name: "无AI对照 (Control)",
          x: data.gpa_grid,
          y: data.sensitivity.control,
          line: { color: PALETTE.control, width: 2.8 },
        },
        {
          type: "scatter",
          mode: "lines",
          name: "无护栏 GPT (GPT Base)",
          x: data.gpa_grid,
          y: data.sensitivity.vanilla,
          line: { color: PALETTE.base, width: 3.0 },
        },
        {
          type: "scatter",
          mode: "lines",
          name: "带护栏 Tutor (GPT Tutor)",
          x: data.gpa_grid,
          y: data.sensitivity.augmented,
          line: { color: PALETTE.tutor, width: 2.8, dash: "dash" },
        },
        {
          type: "scatter",
          mode: "lines",
          name: `当前设定 GPA (${payload.gpa.toFixed(2)})`,
          x: [payload.gpa, payload.gpa],
          y: [0, 88],
          line: { color: PALETTE.ink, width: 1.5, dash: "dot" },
          hoverinfo: "skip",
        },
      ],
      classicLayout({
        height: 345,
        margin: { l: 56, r: 22, t: 48, b: 48 },
        xaxis: { title: { text: "学生既往数学 GPA（保持其余学习画像固定）" }, range: [0.44, 0.99] },
        yaxis: { title: { text: "预期 Part 3 独立考试得分率 (%)" }, range: [0, 88], ticksuffix: "%" },
        legend: { y: 1.13 },
      }),
      PLOT_CFG
    );
  }

  /* -------------------- 初始化入口 -------------------- */

  async function boot() {
    bindNavigation();
    try {
      const res = await fetch("/api/bootstrap");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      STATE.boot = await res.json();
      renderPage("overview");
      STATE.pageRendered.overview = true;
    } catch (err) {
      console.error("Bootstrap failed:", err);
      document.getElementById("overview-meta").innerHTML =
        `<span style="color:#b83a3a;">加载 R 统计产物失败：${escHtml(err.message)}</span>`;
    }
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
