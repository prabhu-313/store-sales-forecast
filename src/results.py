"""Collect every number the README reports into reports/results.json.

Reads saved results only (the committed holdout record and result tables,
the backtest report tables and the fold and holdout definitions); it fits,
forecasts and scores nothing, and it never reads the holdout actuals.

    .venv\\Scripts\\python.exe -m src.results

The file has a section per topic with full-precision values, and a
"display" map with each value formatted exactly as the README writes it.
tests/test_readme_numbers.py checks that every number in the README is one
of those display strings, and that the file matches a fresh build.
"""

import json
from pathlib import Path

import pandas as pd

from src import data, decision

REPORTS_DIR = data.PROJECT_ROOT / "reports"
RESULTS_PATH = REPORTS_DIR / "results.json"
FROZEN_COSTS = data.PROCESSED_DIR / "frozen" / "costs.csv"
POLICIES = {"A_last_week": "A", "B_mean_forecast": "B", "C_quantile": "C"}
BASELINES = ["seasonal_ma", "seasonal_naive", "ma7", "ma28", "naive"]

# Facts that are not model results, with their source.
DATA_FACTS = {  # Step 0 inventory, docs/data_quality_log.md
    "train_rows": 3_000_888, "first_date": "2013-01-01", "last_date": "2017-08-15",
    "stores": 54, "families": 33, "series": 1_782, "test_rows": 28_512,
    "test_start": "2017-08-16", "test_end": "2017-08-31",
}
SETTINGS = {  # fixed in the project rules and src/
    "horizon_days": data.HORIZON_DAYS, "interval_level": 0.80, "lower_q": 0.1, "upper_q": 0.9,
    "seed": 42, "min_lag": 16, "bootstrap_samples": 1_000, "bootstrap_level": 0.95,
    "sensitivity_change": 0.5, "python": "3.13",
}
# Measured in Step 8 on the development machine; see docs/decisions.md.
REBUILD_CHECK = {
    "panel_identical": True, "holiday_calendar_identical": True, "point_model_identical": True,
    "sealed_forecasts_identical": True, "point_refit_minutes": 2,
}
RUN_TIMES = {  # rough, on the development machine (4 cores, 16 GB)
    "notebook_01_minutes": 2, "notebook_02_first_hours": 3, "notebook_02_cached_minutes": 4,
    "quantile_fit_minutes_max": 36, "quantile_fits": 16, "final_fit_minutes_max": 6,
    "notebook_03_cached_minutes": 6, "app_data_minutes": 1,
}


def _csv(name: str, reports_dir: Path) -> pd.DataFrame:
    return pd.read_csv(reports_dir / name)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


# ------------------------------------------------------------ sections


def holdout_section(reports_dir: Path) -> dict:
    record = _read_json(reports_dir / "holdout_run.json")
    metrics = _csv("holdout_metrics.csv", reports_dir).set_index("model")
    boot = _csv("holdout_bootstrap.csv", reports_dir).set_index("statistic")
    intervals = _csv("holdout_intervals.csv", reports_dir).set_index(["breakdown", "group"])
    policies = _csv("holdout_policies.csv", reports_dir)
    quantiles = _csv("holdout_quantiles.csv", reports_dir).set_index("cost_type")
    start, end = data.load_holdout_range()

    def ci(name):
        return {k: float(boot.loc[name, k]) for k in ["value", "lower_95", "upper_95"]}

    out = {
        "start": start.date().isoformat(), "end": end.date().isoformat(),
        "scored_on": record["scored_at"][:10], "rows": int(record["forecast_rows"]),
        "series": int(metrics.loc["lightgbm", "series_scored"]),
        "models": {m: {k: float(metrics.loc[m, k]) for k in ["wape", "mase", "bias", "rmsle"]}
                   for m in ["lightgbm", "seasonal_ma"]},
        "bootstrap": {name: ci(name) for name in boot.index},
        "interval": {k: float(intervals.loc[("all", "all"), k])
                     for k in ["coverage", "below_lower", "above_upper", "relative_width"]},
        "interval_by_group": {g: float(intervals.loc[("family_group", g), "coverage"])
                              for g in ["large", "regular", "sparse"]},
        "quantile_share_below": {t: float(quantiles.loc[t, "share_below"]) for t in quantiles.index},
        "quantile_share_at_or_below": {t: float(quantiles.loc[t, "share_at_or_below"]) for t in quantiles.index},
    }
    out["policies"] = _policy_table(policies)
    return out


def _policy_table(policies: pd.DataFrame) -> dict:
    """Cost per sales, fill and waste rate per policy, in total and by cost type."""
    out = {}
    for _, row in policies[policies["breakdown"].isin(["total", "cost_type"])].iterrows():
        group = "total" if row["breakdown"] == "total" else row["group"]
        out.setdefault(group, {})[POLICIES[row["policy"]]] = {
            k: float(row[k]) for k in ["cost_per_sales", "fill_rate", "waste_rate"]}
    return out


def backtest_section(reports_dir: Path) -> dict:
    folds = _csv("metrics_by_fold.csv", reports_dir)
    evaluation = folds[folds["role"] == "evaluation"]
    out = {}
    for series_set, part in evaluation.groupby("series_set"):
        stats = part.groupby("model")[["wape", "mase", "bias", "rmsle"]].agg(["mean", "min", "max"])
        out[series_set] = {
            model: {f"{m}_{s}": float(stats.loc[model, (m, s)]) for m, s in stats.columns}
            for model in stats.index
        }
    family = _csv("metrics_by_family.csv", reports_dir)
    lgbm = family[family["model"] == "lightgbm"].set_index("family")
    out["lightgbm_family_wape"] = {f: float(lgbm.loc[f, "wape"]) for f in ["BOOKS", "BABY CARE", "GROCERY I"]}
    return out


def intervals_section(reports_dir: Path) -> dict:
    table = _csv("interval_coverage.csv", reports_dir)
    pooled = table[(table["fold"] == "all") & (table["role"] == "evaluation")]
    pooled = pooled.drop_duplicates(["method", "series_set"]).set_index(["method", "series_set"])
    out = {}
    for method, series_set in [("lgbm_quantile", "all"), ("lgbm_quantile_calibrated", "all"),
                               ("lgbm_residual", "all"), ("sarimax_builtin", "stat_24")]:
        row = pooled.loc[(method, series_set)]
        out[method] = {k: float(row[k]) for k in ["coverage", "below_lower", "above_upper", "relative_width",
                                                    "scaled_pinball"]}
    spread = _csv("holdout_vs_backtest.csv", reports_dir)
    deployed = spread[(spread["table"] == "interval") & (spread["measure"] == "coverage")].iloc[0]
    out["deployed_fold_min"] = float(deployed["folds_min"])
    out["deployed_fold_max"] = float(deployed["folds_max"])
    return out


def policies_section(reports_dir: Path) -> dict:
    out = {"evaluation": _policy_table(_csv("policy_comparison.csv", reports_dir))}
    sens = _csv("policy_sensitivity.csv", reports_dir)
    totals = sens.groupby(["c_u_factor", "c_o_factor", "policy"])["cost"].sum().unstack("policy")
    out["sensitivity_cells"] = int(len(totals))
    out["sensitivity_cells_c_cheapest"] = int((totals.idxmin(axis=1) == "C_quantile").sum())
    check = _csv("quantile_check.csv", reports_dir)
    check = check[check["table"] == "cost_type_check"].set_index("cost_type")
    out["quantile_check"] = {t: {"q_star": float(check.loc[t, "q_star"]),
                                 "share_below": float(check.loc[t, "share_below"]),
                                 "passes": bool(check.loc[t, "passes"])} for t in check.index}
    # The frozen table; on a clone without it, the same table from its source.
    costs = pd.read_csv(FROZEN_COSTS) if FROZEN_COSTS.exists() else decision.cost_table().reset_index()
    out["costs"] = {row["cost_type"]: {"c_u": float(row["c_u"]), "c_o": float(row["c_o"]),
                                       "q_star": round(float(row["q_star"]), 4), "families": int(row["families"])}
                    for _, row in costs.iterrows()}
    return out


def data_section() -> dict:
    status = pd.read_csv(data.PROCESSED_DIR / "series_status.csv")
    folds = _read_json(data.PROCESSED_DIR / "folds.json")
    return {
        **DATA_FACTS,
        "series_forecast": int((status["status"] != "inactive").sum()),
        "series_never_sold": int((status["status"] == "inactive").sum()),
        "stat_series": int(len(pd.read_csv(data.PROCESSED_DIR / "stat_series.csv"))),
        "development_end": data.development_end().date().isoformat(),
        "folds": folds,
        "calibration_folds": [f["fold"] for f in folds if f["role"] == "calibration"],
        "evaluation_folds": [f["fold"] for f in folds if f["role"] == "evaluation"],
    }


def build(reports_dir: Path = REPORTS_DIR) -> dict:
    results = {
        "holdout": holdout_section(reports_dir),
        "backtest": backtest_section(reports_dir),
        "intervals": intervals_section(reports_dir),
        "policies": policies_section(reports_dir),
        "data": data_section(),
        "settings": SETTINGS,
        "rebuild_check": REBUILD_CHECK,
        "run_times": RUN_TIMES,
    }
    results["display"] = display(results)
    return results


# ------------------------------------------------------------- display


def dec(x: float, places: int = 3) -> str:
    return f"{x:.{places}f}"


def pct(x: float, places: int = 1, signed: bool = False) -> str:
    return f"{x * 100:{'+' if signed else ''}.{places}f}%"


def count(x: int) -> str:
    return f"{x:,}"


def display(r: dict) -> dict[str, str]:
    """Every README number, formatted as written there."""
    h, b, iv, p, d = r["holdout"], r["backtest"], r["intervals"], r["policies"], r["data"]
    boot = h["bootstrap"]
    out = {
        "holdout_start": h["start"], "holdout_end": h["end"], "holdout_scored_on": h["scored_on"],
        "holdout_rows": count(h["rows"]), "holdout_series": count(h["series"]),
        "development_end": d["development_end"],
    }
    for model, key in [("lightgbm", "lgbm"), ("seasonal_ma", "sma")]:
        wape, mase, bias = boot[f"wape_{model}"], boot[f"mase_{model}"], boot[f"bias_{model}"]
        out |= {
            f"holdout_wape_{key}": dec(wape["value"]), f"holdout_wape_{key}_lo": dec(wape["lower_95"]),
            f"holdout_wape_{key}_hi": dec(wape["upper_95"]),
            f"holdout_mase_{key}": dec(mase["value"], 2), f"holdout_mase_{key}_lo": dec(mase["lower_95"], 2),
            f"holdout_mase_{key}_hi": dec(mase["upper_95"], 2),
            f"holdout_bias_{key}": pct(bias["value"], signed=True),
            f"holdout_bias_{key}_lo": pct(bias["lower_95"], signed=True),
            f"holdout_bias_{key}_hi": pct(bias["upper_95"], signed=True),
            f"holdout_rmsle_{key}": dec(h["models"][model]["rmsle"]),
        }
    gap = boot["wape_gap_lightgbm_minus_seasonal_ma"]
    out |= {"holdout_wape_gap_points": dec(-gap["value"] * 100, 1),
            "holdout_wape_gap_lo": dec(-gap["upper_95"] * 100, 1),
            "holdout_wape_gap_hi": dec(-gap["lower_95"] * 100, 1)}
    cov = boot["interval_coverage"]
    out |= {"holdout_coverage": pct(cov["value"]), "holdout_coverage_lo": pct(cov["lower_95"]),
            "holdout_coverage_hi": pct(cov["upper_95"]),
            "holdout_below": pct(h["interval"]["below_lower"]), "holdout_above": pct(h["interval"]["above_upper"]),
            "holdout_width": pct(h["interval"]["relative_width"], 0)}
    out |= {f"holdout_coverage_{g}": pct(v) for g, v in h["interval_by_group"].items()}
    for t in h["quantile_share_below"]:
        out[f"holdout_q_below_{t}"] = dec(h["quantile_share_below"][t])
        out[f"holdout_q_at_or_below_{t}"] = dec(h["quantile_share_at_or_below"][t])
    for scope, table in [("holdout", h["policies"]), ("eval", p["evaluation"])]:
        for group, by_policy in table.items():
            for policy, values in by_policy.items():
                for k, v in values.items():
                    out[f"{scope}_{group}_{policy}_{k}"] = pct(v)
    cb = boot["cost_per_sales_gap_C_minus_B"]
    out |= {"holdout_cost_gap_c_b": dec(cb["value"] * 100, 2), "holdout_cost_gap_c_b_lo": dec(cb["lower_95"] * 100, 2),
            "holdout_cost_gap_c_b_hi": dec(cb["upper_95"] * 100, 2)}

    for series_set, prefix in [("all", "eval"), ("stat_24", "stat24")]:
        for model, values in b[series_set].items():
            out[f"{prefix}_wape_{model}"] = dec(values["wape_mean"])
            out[f"{prefix}_mase_{model}"] = dec(values["mase_mean"], 2)
            out[f"{prefix}_bias_{model}"] = pct(values["bias_mean"], signed=True)
    lg = b["all"]["lightgbm"]
    out |= {"eval_wape_lightgbm_min": dec(lg["wape_min"]), "eval_wape_lightgbm_max": dec(lg["wape_max"]),
            "eval_bias_lightgbm_min": pct(lg["bias_min"], signed=True),
            "eval_bias_lightgbm_max": pct(lg["bias_max"], signed=True),
            "eval_rmsle_lightgbm": dec(lg["rmsle_mean"]), "eval_rmsle_seasonal_ma": dec(b["all"]["seasonal_ma"]["rmsle_mean"]),
            "eval_wape_seasonal_ma_min": dec(b["all"]["seasonal_ma"]["wape_min"]),
            "eval_wape_seasonal_ma_max": dec(b["all"]["seasonal_ma"]["wape_max"])}
    out |= {f"eval_family_wape_{f}": dec(v, 2) for f, v in b["lightgbm_family_wape"].items()}

    for method, values in iv.items():
        if isinstance(values, dict):
            out[f"eval_coverage_{method}"] = pct(values["coverage"])
            out[f"eval_width_{method}"] = pct(values["relative_width"], 0)
            out[f"eval_above_{method}"] = pct(values["above_upper"])
            out[f"eval_below_{method}"] = pct(values["below_lower"])
            out[f"eval_pinball_{method}"] = dec(values["scaled_pinball"])
    out |= {"eval_coverage_deployed_min": pct(iv["deployed_fold_min"]),
            "eval_coverage_deployed_max": pct(iv["deployed_fold_max"])}

    for t, c in p["costs"].items():
        out |= {f"cost_{t}_c_u": dec(c["c_u"], 2), f"cost_{t}_c_o": dec(c["c_o"], 2),
                f"cost_{t}_q_star": dec(c["q_star"], 2), f"cost_{t}_families": str(c["families"])}
    for t, c in p["quantile_check"].items():
        out[f"eval_q_below_{t}"] = dec(c["share_below"])
    out |= {"sensitivity_cells": str(p["sensitivity_cells"]),
            "sensitivity_c_cheapest": str(p["sensitivity_cells_c_cheapest"])}

    out |= {"train_rows": count(d["train_rows"]), "first_date": d["first_date"], "last_date": d["last_date"],
            "stores": str(d["stores"]), "families": str(d["families"]), "series": count(d["series"]),
            "series_forecast": count(d["series_forecast"]), "series_never_sold": str(d["series_never_sold"]), "stat_series": str(d["stat_series"]),
            "test_rows": count(d["test_rows"]), "test_start": d["test_start"], "test_end": d["test_end"],
            "folds": str(len(d["folds"])), "calibration_folds": f"{d['calibration_folds'][0]} to {d['calibration_folds'][-1]}",
            "evaluation_folds": f"{d['evaluation_folds'][0]} to {d['evaluation_folds'][-1]}"}
    for fold in d["folds"]:
        out[f"fold{fold['fold']}_start"] = fold["window_start"]
        out[f"fold{fold['fold']}_end"] = fold["window_end"]
    s = r["settings"]
    out |= {"horizon": str(s["horizon_days"]), "interval_level": pct(s["interval_level"], 0),
            "lower_q": str(s["lower_q"]), "upper_q": str(s["upper_q"]), "seed": str(s["seed"]),
            "min_lag": str(s["min_lag"]), "bootstrap_samples": count(s["bootstrap_samples"]),
            "bootstrap_level": pct(s["bootstrap_level"], 0), "sensitivity_change": pct(s["sensitivity_change"], 0),
            "python": s["python"]}
    out |= {f"run_{k}": str(v) for k, v in r["run_times"].items()}
    out["rebuild_point_refit_minutes"] = str(r["rebuild_check"]["point_refit_minutes"])
    return out


def write(results: dict, path: Path = RESULTS_PATH) -> None:
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    results = build()
    write(results)
    print(f"wrote {RESULTS_PATH.relative_to(data.PROJECT_ROOT).as_posix()}: "
          f"{len(results['display'])} display values")


if __name__ == "__main__":
    main()
