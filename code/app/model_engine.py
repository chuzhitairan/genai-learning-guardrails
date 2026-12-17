"""
model_engine.py
加载 R 统计建模引擎导出的精确 JSON 产物与清洗数据，提供动态 EDA 筛选聚合与精确 95% CI 预测引擎。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "code" / "artifacts"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

ARM_ORDER = [
    "Control (无AI对照组)",
    "GPT Base (无护栏AI)",
    "GPT Tutor (带护栏AI)",
]

ARM_SHORT_MAP = {
    "Control (无AI对照组)": "无AI对照",
    "GPT Base (无护栏AI)": "无护栏 GPT",
    "GPT Tutor (带护栏AI)": "带护栏 Tutor",
}


class StatisticalEngine:
    """加载并缓存 R 4.6.1 统计建模产物与清洗数据集。"""

    def __init__(self) -> None:
        self.artifacts = self._load_artifacts()
        self.df_main = pd.read_csv(PROCESSED_DIR / "clean_main.csv")
        self.df_all = pd.read_csv(PROCESSED_DIR / "clean_all.csv")

    def _load_artifacts(self) -> Dict[str, Any]:
        mapping = {
            "eda": ARTIFACTS_DIR / "01_eda_preprocess.json",
            "inf": ARTIFACTS_DIR / "02_inference_results.json",
            "reg": ARTIFACTS_DIR / "03_regression_results.json",
            "clf": ARTIFACTS_DIR / "04_classification_bn.json",
        }
        out: Dict[str, Any] = {}
        for k, fp in mapping.items():
            if not fp.exists():
                raise FileNotFoundError(f"缺少 R 统计产物：{fp}，请先运行 code/r_modeling/run_all.R")
            with open(fp, "r", encoding="utf-8") as f:
                out[k] = json.load(f)
        return out

    def get_bootstrap_payload(self) -> Dict[str, Any]:
        # 轻量化补传学习时长缩尾对比样本（供预处理箱线图直接绘图）
        outlier_box = {
            "raw_weekday": [float(v) for v in self.df_main["n_weekday_study_hours"].dropna().tolist()],
            "win_weekday": [float(v) for v in self.df_main["weekday_study_win"].dropna().tolist()],
        }
        return {
            "artifacts": self.artifacts,
            "outlier_box": outlier_box,
        }

    def query_eda(self, scope: str, years: List[int], sessions: List[int], metric: str) -> Dict[str, Any]:
        base = self.df_main if scope == "main" else self.df_all
        dff = base[base["Year"].isin(years) & base["Session"].isin(sessions)].copy()
        if metric not in ("Part3Tot", "Part2Tot", "crutch_gap", "illusion_gap"):
            metric = "Part3Tot"

        groups_out = []
        summary_rows = []
        poly_curves = []

        for arm in ARM_ORDER:
            sub = dff[dff["arm_label"] == arm]
            vals = sub[metric].dropna().to_numpy(dtype=float)
            short_name = ARM_SHORT_MAP[arm]
            groups_out.append({
                "arm": arm,
                "short": short_name,
                "values": [round(float(v), 4) for v in vals.tolist()],
            })
            if len(vals) > 0:
                summary_rows.append({
                    "arm": arm,
                    "short": short_name,
                    "count": int(len(vals)),
                    "mean": round(float(np.mean(vals)), 4),
                    "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                    "median": round(float(np.median(vals)), 4),
                    "q1": round(float(np.quantile(vals, 0.25)), 4),
                    "q3": round(float(np.quantile(vals, 0.75)), 4),
                })

            # GPA vs Part3 二次多项式拟合曲线 + 轻量化抽样散点
            sub_gp = sub[["gpa_prev_imp", "Part3Tot"]].dropna()
            if len(sub_gp) >= 12:
                coef2 = np.polyfit(sub_gp["gpa_prev_imp"], sub_gp["Part3Tot"], deg=2)
                xs = np.linspace(float(sub_gp["gpa_prev_imp"].quantile(0.02)), float(sub_gp["gpa_prev_imp"].quantile(0.99)), 50)
                ys = np.clip(np.polyval(coef2, xs), 0.0, 1.0)
                samp = sub_gp.sample(min(260, len(sub_gp)), random_state=42)
                poly_curves.append({
                    "arm": arm,
                    "short": short_name,
                    "line_x": [round(float(v), 4) for v in xs],
                    "line_y": [round(float(v), 4) for v in ys],
                    "pts_x": [round(float(v), 4) for v in samp["gpa_prev_imp"]],
                    "pts_y": [round(float(v), 4) for v in samp["Part3Tot"]],
                })

        return {
            "n_obs": int(len(dff)),
            "n_students": int(dff["student_id"].nunique()),
            "n_classes": int(dff["Class"].nunique()),
            "metric": metric,
            "groups": groups_out,
            "summary": summary_rows,
            "poly_curves": poly_curves,
        }

    @staticmethod
    def _build_design_vector(terms: List[str], features: Dict[str, float]) -> np.ndarray:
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

    def _predict_linear(self, spec: Dict[str, Any], features: Dict[str, float]) -> Dict[str, float]:
        x = self._build_design_vector(spec["terms"], features)
        beta = np.array(spec["coefs"], dtype=float)
        vcov = np.array(spec["vcov"], dtype=float)
        pred = float(np.dot(x, beta))
        se = float(math.sqrt(max(float(x @ vcov @ x), 0.0)))
        return {
            "pred": max(0.0, min(1.0, pred)),
            "ci_low": max(0.0, min(1.0, pred - 1.96 * se)),
            "ci_high": max(0.0, min(1.0, pred + 1.96 * se)),
        }

    def _predict_logit(self, spec: Dict[str, Any], features: Dict[str, float]) -> Dict[str, float]:
        x = self._build_design_vector(spec["terms"], features)
        beta = np.array(spec["coefs"], dtype=float)
        vcov = np.array(spec["vcov"], dtype=float)
        eta = float(np.dot(x, beta))
        se = float(math.sqrt(max(float(x @ vcov @ x), 0.0)))
        sig = lambda z: 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
        return {
            "prob": sig(eta),
            "ci_low": sig(eta - 1.96 * se),
            "ci_high": sig(eta + 1.96 * se),
        }

    def _query_bn(self, gpa_level: str, study_habit: str, ai_arm: str, practice_perf: str = "Any") -> float:
        for row in self.artifacts["clf"]["bayesian_network"]["interactive_lookup"]:
            if (
                row["GPA_Level"] == gpa_level
                and row["Study_Habit"] == study_habit
                and row["AI_Arm"] == ai_arm
                and row["Practice_Perf"] == practice_perf
            ):
                return float(row["high_risk_prob"])
        return 0.5

    def simulate(self, params: Dict[str, Any]) -> Dict[str, Any]:
        gpa = float(params.get("gpa", 0.82))
        year_num = int(params.get("year_num", 10))
        math_hw = int(params.get("math_hw", 3))
        wk_study = float(params.get("wk_study", 2.0))
        enjoy = int(params.get("enjoy", 2))
        edu_parent = int(params.get("edu_parent", 7))
        female = int(params.get("female", 0))
        priv_tut = int(params.get("priv_tut", 0))

        sim_p2 = self.artifacts["reg"]["simulator_models"]["part2_model"]
        sim_p3 = self.artifacts["reg"]["simulator_models"]["part3_model"]
        sim_clf = self.artifacts["clf"]["simulator_clf_model"]
        opt_th = float(sim_clf["opt_threshold"])

        gpa_lvl = "Low" if gpa < 0.7828 else ("Mid" if gpa < 0.8886 else "High")
        study_hab = "Strong" if (math_hw >= 3 and wk_study >= 2.0) else "Weak"

        arm_cfgs = [
            ("control", "无AI对照", "Control", 0.0, 0.0),
            ("vanilla", "无护栏 GPT", "GPT_Base", 1.0, 0.0),
            ("augmented", "带护栏 Tutor", "GPT_Tutor", 0.0, 1.0),
        ]

        rows = []
        for code, short, bn_key, is_base, is_tut in arm_cfgs:
            feat = {
                "GPTBase": is_base, "GPTTutor": is_tut, "gpa_prev_imp": gpa,
                "weekday_study_win": wk_study, "math_hw_completion": math_hw,
                "class_enjoyment": enjoy, "female": female,
                "education_parent": edu_parent, "private_tutorship": priv_tut,
                "Year_num": year_num,
            }
            p2 = self._predict_linear(sim_p2, feat)
            p3 = self._predict_linear(sim_p3, feat)
            cl = self._predict_logit(sim_clf, feat)
            bn_p = self._query_bn(gpa_lvl, study_hab, bn_key, "Any")
            rows.append({
                "code": code,
                "short": short,
                "p2": round(p2["pred"], 4),
                "p2_lo": round(p2["ci_low"], 4),
                "p2_hi": round(p2["ci_high"], 4),
                "p3": round(p3["pred"], 4),
                "p3_lo": round(p3["ci_low"], 4),
                "p3_hi": round(p3["ci_high"], 4),
                "gap": round(p2["pred"] - p3["pred"], 4),
                "risk_glm": round(cl["prob"], 4),
                "risk_bn": round(bn_p, 4),
            })

        # GPA 敏感度曲线 (0.45 -> 0.98)
        gpa_grid = np.linspace(0.45, 0.98, 54)
        sensitivity = {}
        for code, short, _, is_base, is_tut in arm_cfgs:
            ys = []
            for g in gpa_grid:
                f_tmp = {
                    "GPTBase": is_base, "GPTTutor": is_tut, "gpa_prev_imp": float(g),
                    "weekday_study_win": wk_study, "math_hw_completion": math_hw,
                    "class_enjoyment": enjoy, "female": female,
                    "education_parent": edu_parent, "private_tutorship": priv_tut,
                    "Year_num": year_num,
                }
                ys.append(round(self._predict_linear(sim_p3, f_tmp)["pred"] * 100, 2))
            sensitivity[code] = ys

        return {
            "opt_threshold": round(opt_th, 4),
            "results": rows,
            "gpa_grid": [round(float(g), 3) for g in gpa_grid],
            "sensitivity": sensitivity,
        }
