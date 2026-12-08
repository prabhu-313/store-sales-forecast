"""Final forecast: freeze the chosen artifacts and score the holdout once.

Order of the final run:
1. build_forecast_inputs: the Step 5 feature table on a panel whose sales
   after the cutoff were never loaded, so no holdout sale can reach a feature.
2. fit_final: the point model and the 0.1 and 0.9 quantile models with the
   cutoff at the development end, by the same procedure as every fold.
3. freeze: write the frozen artifacts and a manifest of their SHA-256
   hashes. Write-once: a rerun compares, never overwrites.
4. run_holdout: forecast from the frozen files only, seal the forecasts,
   then read the holdout actuals and score them. Write-once as well: a rerun
   verifies every hash and returns the saved results, or refuses.

The long fits can be cached ahead of the notebook, one model per call:

    .venv\\Scripts\\python.exe -m src.forecast --fit point
"""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import backtest, baselines, data, decision, features, gbm, intervals, metrics

FROZEN_DIR = data.PROCESSED_DIR / "frozen"
FROZEN_MODEL_DIR = data.PROJECT_ROOT / "models" / "frozen"
RUN_DIR = data.PROCESSED_DIR / "holdout_run"
REPORTS_DIR = data.PROJECT_ROOT / "reports"
HOLIDAY_CALENDAR_PATH = data.PROCESSED_DIR / "holiday_calendar.parquet"
MANIFEST_NAME = "manifest.json"
RUN_RECORD_NAME = "holdout_run.json"
FORECASTS_NAME = "holdout_forecasts.parquet"

FINAL_FOLD = 0  # fold number of the final run, apart from the backtest folds 1 to 8
MODEL_KINDS = {"point": None, "q10": intervals.LOWER_Q, "q90": intervals.UPPER_Q}
FROZEN_SOURCES = ["features", "gbm", "intervals", "decision", "forecast"]
COMPARATOR = "seasonal_ma"  # the best baseline on the evaluation folds
CHOSEN_POLICY = "C_quantile"
INTERVAL_METHOD = "lgbm_quantile_calibrated"
CALIBRATION_FOLDS = [1, 2, 3, 4]
# Step 5 rule: the pooled calibration bias (-0.002) was not material, so the
# forecast is the plain back-transform, with no family ratio correction.
BACK_TRANSFORM_CORRECTION = False
SALES_COLUMNS = ["sales_model", "is_closed", "is_unrecorded"]  # known only after the day
BOOTSTRAP_SAMPLES = 1000
SEED = 42


class FrozenArtifactError(RuntimeError):
    """A frozen artifact or a saved holdout result differs from its recorded hash."""


# ------------------------------------------------------- the final fold


def final_fold() -> pd.Series:
    """The final run as a fold: cutoff at the development end, window = holdout."""
    start, end = data.load_holdout_range()
    return pd.Series(
        {"fold": FINAL_FOLD, "role": "holdout", "cutoff": start - pd.Timedelta(days=1), "window_start": start,
         "window_end": end}
    )


def as_folds(fold: pd.Series) -> pd.DataFrame:
    """One fold as a folds table, the shape backtest and metrics helpers take."""
    return pd.DataFrame([fold]).astype({"fold": int})


# ------------------------------------------------------------- inputs


def load_forecast_panel(cutoff: pd.Timestamp, end: pd.Timestamp, path: Path = data.PANEL_PATH) -> pd.DataFrame:
    """The panel up to `end`, with sales read only up to the cutoff.

    Rows after the cutoff are read without sales_model and the closure and
    recording flags, which are known only once the day's sales are in. They
    keep what is known in advance: calendar, holidays, promotions and store
    attributes. Their sales are missing and the flags False.
    """
    columns = ["date", *features.PANEL_COLUMNS]
    known = [c for c in columns if c not in SALES_COLUMNS]
    history = pd.read_parquet(path, columns=columns, filters=[("date", "<=", cutoff)])
    future = pd.read_parquet(path, columns=known, filters=[("date", ">", cutoff), ("date", "<=", end)])
    future = future.assign(sales_model=np.nan, is_closed=False, is_unrecorded=False)[columns]
    panel = pd.concat([history, future], ignore_index=True)
    # Same category lists as the development panel, so the category codes used
    # as features match the ones every fold was trained on.
    for column in columns:
        if isinstance(history[column].dtype, pd.CategoricalDtype):
            panel[column] = panel[column].astype(history[column].dtype)
            assert panel[column].notna().all(), f"{column} has a value unknown before the cutoff"
    assert panel.loc[panel["date"] > cutoff, "sales_model"].isna().all(), "a sale after the cutoff was loaded"
    return panel


def build_forecast_inputs(fold: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Feature table (features.build_features, as in every fold) and the
    date x series sales history up to the cutoff."""
    panel = load_forecast_panel(fold["cutoff"], fold["window_end"])
    wide = backtest.wide_history(panel).loc[: fold["cutoff"]]
    holiday_calendar = pd.read_parquet(HOLIDAY_CALENDAR_PATH)
    carnival = data.carnival_dates(data.load_holidays())
    table = features.build_features(panel, holiday_calendar, carnival, start=gbm.TRAIN_START)
    return table, wide


# --------------------------------------------------------------- fits


def model_settings(kind: str) -> tuple[str, dict]:
    """Cache name and LightGBM parameters of one final model, as in the backtest."""
    config = intervals.chosen_config()
    q = MODEL_KINDS[kind]
    if q is None:
        return config, {**gbm.BASE_PARAMS, **gbm.TUNING_GRID[config]}
    return intervals.quantile_config_name(q, config), intervals.quantile_params(q, config)


def fit_final(table: pd.DataFrame, fold: pd.Series, kind: str) -> dict:
    """Fit (or load from the cache) one final model with gbm.run_fold.

    The same procedure as every fold: training rows up to 16 days before the
    cutoff, early stopping on the 16 days up to it, no refit. Returns the fit
    information, including the cached model file.
    """
    config, params = model_settings(kind)
    _, info, _, _ = gbm.run_fold(table, fold, config, params)
    return {"kind": kind, **info}


# ------------------------------------------------------ frozen content


def family_groups(folds: pd.DataFrame) -> pd.DataFrame:
    """The Step 6 family groups, from the 365 days up to the last calibration window."""
    panel = data.load_development_panel(["store_nbr", "family", *SALES_COLUMNS])
    until = folds.loc[folds["role"] == "calibration", "window_end"].max()
    return intervals.family_groups(panel, until)


def backtest_rows(folds: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """LightGBM backtest forecasts with their sorted 0.1 and 0.9 quantiles and
    calibration cells, exactly as Steps 6 and 7 used them."""
    keys = ["date", "store_nbr", "family", "fold"]
    point = pd.read_parquet(backtest.FORECASTS_DIR / "lgbm.parquet", columns=[*keys, "forecast", "actual"])
    bounds = pd.read_parquet(backtest.FORECASTS_DIR / "lgbm_quantiles.parquet", columns=[*keys, "q10", "q90"])
    rows = point.astype({"family": str}).merge(bounds.astype({"family": str}), on=keys, how="left", validate="one_to_one")
    assert rows["q10"].notna().all(), "a LightGBM row has no quantile forecast"
    return intervals.add_cells(rows, folds, groups)


def frozen_shifts(rows: pd.DataFrame, folds: pd.DataFrame, costs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calibration shifts of the deployed interval and of the q* orders.

    Both come from the calibration folds only (intervals.fit_shifts drops
    every other fold), per horizon day x family group, as evaluated.
    """
    calibration = sorted(folds.loc[folds["role"] == "calibration", "fold"])
    assert calibration == CALIBRATION_FOLDS, "the calibration folds changed"
    keys = intervals.CELL_KEYS
    quantile = pd.concat([
        intervals.fit_shifts(rows, folds, "q10", intervals.LOWER_Q, keys).assign(bound="lower"),
        intervals.fit_shifts(rows, folds, "q90", intervals.UPPER_Q, keys).assign(bound="upper"),
    ], ignore_index=True)
    levels = sorted({round(q, 3) for q in costs["q_star"]})
    residual = pd.concat(
        [intervals.fit_shifts(rows, folds, "forecast", q, keys).assign(level=q) for q in levels], ignore_index=True
    )
    return quantile, residual


def feature_settings(fold: pd.Series, fits: pd.DataFrame) -> dict:
    """Everything that defines the features and the fits, for the record."""
    valid_start = fold["cutoff"] - pd.Timedelta(days=data.HORIZON_DAYS - 1)
    return {
        "config": intervals.chosen_config(),
        "params": {kind: model_settings(kind)[1] for kind in MODEL_KINDS},
        "train_start": gbm.TRAIN_START.date().isoformat(),
        "train_end": (valid_start - pd.Timedelta(days=1)).date().isoformat(),
        "early_stopping_window": [valid_start.date().isoformat(), fold["cutoff"].date().isoformat()],
        "early_stopping_rounds": gbm.EARLY_STOPPING_ROUNDS,
        "max_rounds": gbm.MAX_ROUNDS,
        "refit_with_stopping_window": False,
        "best_iterations": {row["kind"]: int(row["best_iteration"]) for _, row in fits.iterrows()},
        "back_transform_correction": BACK_TRANSFORM_CORRECTION,
        "min_lag": features.MIN_LAG,
        "sales_lags": features.SALES_LAGS,
        "rolling_windows": features.ROLLING_WINDOWS,
        "scale_window": features.SCALE_WINDOW,
        "promo_window": features.PROMO_WINDOW,
        "holiday_distance_cap": features.HOLIDAY_DISTANCE_CAP,
        "feature_columns": features.FEATURE_COLUMNS,
        "categorical_features": features.CATEGORICAL_FEATURES,
    }


def _csv_bytes(frame: pd.DataFrame, index: bool = False) -> bytes:
    # Default float formatting round-trips exactly; fixed line ends keep hashes stable across systems.
    return frame.to_csv(index=index, lineterminator="\n").encode("utf-8")


def _json_bytes(value) -> bytes:
    return (json.dumps(value, indent=2, default=str) + "\n").encode("utf-8")


def frozen_contents(
    fold: pd.Series,
    fits: pd.DataFrame,
    quantile_shifts: pd.DataFrame,
    residual_shifts: pd.DataFrame,
    groups: pd.DataFrame,
    costs: pd.DataFrame,
    frozen_dir: Path = FROZEN_DIR,
    model_dir: Path = FROZEN_MODEL_DIR,
) -> dict[Path, bytes]:
    """Every frozen file and its content, before anything is written."""
    content = {
        model_dir / f"lgbm_{row['kind']}.txt": Path(row["model_file"]).read_bytes() for _, row in fits.iterrows()
    }
    policy = {
        "policy": CHOSEN_POLICY,
        "description": decision.POLICIES[CHOSEN_POLICY],
        "quantile_route": "LightGBM forecast moved by the calibration-fold conformal quantile of its "
                          "horizon day x family group log1p residuals",
        "interval_method": INTERVAL_METHOD,
        "calibration_folds": CALIBRATION_FOLDS,
        "comparator": COMPARATOR,
        "fold": {k: (v.date().isoformat() if isinstance(v, pd.Timestamp) else v) for k, v in fold.items()},
    }
    content.update({
        frozen_dir / "quantile_shifts.csv": _csv_bytes(quantile_shifts),
        frozen_dir / "residual_shifts.csv": _csv_bytes(residual_shifts),
        frozen_dir / "family_groups.csv": _csv_bytes(groups.rename_axis("family"), index=True),
        frozen_dir / "costs.csv": _csv_bytes(costs.reset_index()),
        frozen_dir / "policy.json": _json_bytes(policy),
        frozen_dir / "feature_settings.json": _json_bytes(feature_settings(fold, fits)),
        frozen_dir / "folds.json": backtest.FOLDS_PATH.read_bytes(),
        frozen_dir / "holdout.json": data.HOLDOUT_PATH.read_bytes(),
    })
    return content


def frozen_references() -> list[Path]:
    """Files hashed in place: the source modules and the data the forecast reads."""
    sources = [data.PROJECT_ROOT / "src" / f"{name}.py" for name in FROZEN_SOURCES]
    return [*sources, data.PANEL_PATH, HOLIDAY_CALENDAR_PATH]


# ------------------------------------------------------------- hashes


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _name(path: Path) -> str:
    """Path as stored in a manifest: relative to the project when inside it."""
    path = Path(path).resolve()
    try:
        return path.relative_to(data.PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _resolve(name: str) -> Path:
    path = Path(name)
    return path if path.is_absolute() else data.PROJECT_ROOT / path


def _mismatches(expected: dict[str, str]) -> list[str]:
    """Names whose file is missing or hashes differently from expected."""
    bad = []
    for name, digest in expected.items():
        path = _resolve(name)
        if not path.exists() or sha256_file(path) != digest:
            bad.append(name)
    return bad


def verify_manifest(manifest_path: Path) -> dict:
    """The saved manifest, after checking every listed file against its hash."""
    if not manifest_path.exists():
        raise FrozenArtifactError(f"no manifest at {manifest_path}: nothing is frozen")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bad = _mismatches(manifest["sha256"])
    if bad:
        raise FrozenArtifactError(f"frozen artifacts changed since the freeze: {bad}")
    return manifest


def freeze(
    content: dict[Path, bytes],
    references: list[Path],
    frozen_dir: Path = FROZEN_DIR,
    report_copy: Path | None = REPORTS_DIR / "frozen_manifest.json",
) -> tuple[dict, str]:
    """Write the frozen files and their manifest, once.

    If a manifest exists, the content is regenerated and compared instead:
    any difference raises, and nothing is overwritten. Returns the manifest
    and "frozen now" or "verified".
    """
    expected = {_name(path): sha256_bytes(blob) for path, blob in content.items()}
    expected.update({_name(path): sha256_file(path) for path in references})
    manifest_path = frozen_dir / MANIFEST_NAME
    if manifest_path.exists():
        manifest = verify_manifest(manifest_path)
        changed = sorted(n for n in set(expected) | set(manifest["sha256"])
                         if expected.get(n) != manifest["sha256"].get(n))
        if changed:
            raise FrozenArtifactError(f"regenerated artifacts differ from the frozen ones: {changed}")
        status = "verified"
    else:
        for path, blob in content.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob)
        manifest = {"frozen_at": pd.Timestamp.now().isoformat(timespec="seconds"), "sha256": expected}
        frozen_dir.mkdir(parents=True, exist_ok=True)
        manifest_path.write_bytes(_json_bytes(manifest))
        manifest = verify_manifest(manifest_path)
        status = "frozen now"
    if report_copy is not None:
        report_copy.write_bytes(manifest_path.read_bytes())
    return manifest, status


def load_frozen(frozen_dir: Path = FROZEN_DIR, model_dir: Path = FROZEN_MODEL_DIR) -> dict:
    """Every frozen artifact the forecast needs, after verifying the manifest."""
    verify_manifest(frozen_dir / MANIFEST_NAME)
    policy = json.loads((frozen_dir / "policy.json").read_text(encoding="utf-8"))
    fold = pd.Series(policy["fold"])
    for column in ["cutoff", "window_start", "window_end"]:
        fold[column] = pd.Timestamp(fold[column])
    return {
        "fold": fold,
        "boosters": {kind: lgb.Booster(model_file=str(model_dir / f"lgbm_{kind}.txt")) for kind in MODEL_KINDS},
        "quantile_shifts": pd.read_csv(frozen_dir / "quantile_shifts.csv"),
        "residual_shifts": pd.read_csv(frozen_dir / "residual_shifts.csv"),
        "groups": pd.read_csv(frozen_dir / "family_groups.csv", index_col="family"),
        "costs": pd.read_csv(frozen_dir / "costs.csv"),
        "policy": policy,
    }


# ----------------------------------------------------------- forecast


def _string_families(wide: pd.DataFrame) -> pd.DataFrame:
    """The matrix with (int16 store, str family) column labels, to match forecast rows."""
    out = wide.copy()
    out.columns = pd.MultiIndex.from_arrays(
        [out.columns.get_level_values(0).astype("int16"), out.columns.get_level_values(1).astype(str)],
        names=backtest.SERIES_KEY,
    )
    return out


def baseline_columns(wide: pd.DataFrame, rows: pd.DataFrame, fold: pd.Series) -> pd.DataFrame:
    """Seasonal moving average (the comparator) and seasonal naive (policy A)
    for the window rows, from history up to the cutoff only."""
    series = pd.MultiIndex.from_frame(rows[backtest.SERIES_KEY].drop_duplicates())
    history = _string_families(wide.loc[: fold["cutoff"]])
    missing = series.difference(history.columns)
    assert len(missing) == 0, f"series without history: {list(missing)[:5]}"
    history = history[series]
    dates = pd.date_range(fold["window_start"], fold["window_end"], freq="D")
    forecasts, _ = baselines.baseline_forecasts(history, dates)
    out = []
    for model, name in [(COMPARATOR, "seasonal_ma"), ("seasonal_naive", "last_week")]:
        long = forecasts[model].rename_axis(index="date").stack(backtest.SERIES_KEY, future_stack=True)
        out.append(long.rename(name))
    out = pd.concat(out, axis=1).reset_index()
    return out.astype({"family": str, "store_nbr": "int16"})


def forecast_from_frozen(table: pd.DataFrame, wide: pd.DataFrame, frozen: dict) -> pd.DataFrame:
    """Forecast, 80% interval, q* quantile, baselines and the three policies'
    orders for every window row, from frozen artifacts only. Reads no actual."""
    fold = frozen["fold"]
    folds = as_folds(fold)
    window = table[gbm.fold_masks(table, fold)["window"]]
    x = features.model_matrix(window)
    rows = window[["date", "store_nbr", "family"]].astype({"family": str}).reset_index(drop=True)
    rows["fold"] = int(fold["fold"])
    boosters = frozen["boosters"]
    # float32, as the backtest tables stored them before calibration.
    rows["forecast"] = gbm.predict(boosters["point"], x).astype("float32")
    q10, q90, crossed = intervals.order_bounds(gbm.predict(boosters["q10"], x), gbm.predict(boosters["q90"], x))
    rows["q10"], rows["q90"] = q10.astype("float32"), q90.astype("float32")
    rows = intervals.add_cells(rows, folds, frozen["groups"])

    shifts = frozen["quantile_shifts"]
    keys = intervals.CELL_KEYS
    lower = intervals.apply_shift(rows, shifts[shifts["bound"] == "lower"], "q10", keys)
    upper = intervals.apply_shift(rows, shifts[shifts["bound"] == "upper"], "q90", keys)
    lower, upper, _ = intervals.order_bounds(lower, upper)
    rows["lower_80"], rows["upper_80"] = lower.astype("float32"), upper.astype("float32")

    costs = frozen["costs"].set_index("cost_type")
    rows["cost_type"] = decision.cost_type_of(rows["family"]).to_numpy()
    rows["c_u"] = rows["cost_type"].map(costs["c_u"])
    rows["c_o"] = rows["cost_type"].map(costs["c_o"])
    rows["q_star"] = rows["cost_type"].map(costs["q_star"])
    residual = frozen["residual_shifts"]
    levels = sorted(residual["level"].unique())
    matrix = np.column_stack(
        [intervals.apply_shift(rows, residual[residual["level"] == q], "forecast", keys) for q in levels]
    )
    matrix, quantile_crossed = decision.sort_quantiles(matrix)
    quantiles = pd.DataFrame(matrix, columns=[decision.level_name(q) for q in levels])
    rows["order_quantile"] = decision.pick_level(quantiles, rows["q_star"])

    rows = rows.merge(baseline_columns(wide, rows, fold), on=["date", *backtest.SERIES_KEY], how="left",
                      validate="one_to_one")
    assert rows[["seasonal_ma", "last_week"]].notna().all().all(), "a row has no baseline forecast"
    rows.attrs.update({"crossed_q10_q90": crossed, "crossed_quantiles": quantile_crossed})
    return rows


# ------------------------------------------------------------ actuals


def load_actuals(fold: pd.Series, path: Path = data.PANEL_PATH) -> pd.DataFrame:
    """Actual values of the window, read only here: model history, missing on
    closed days, as in every backtest window."""
    columns = ["date", "store_nbr", "family", *SALES_COLUMNS]
    rows = pd.read_parquet(path, columns=columns, filters=[("date", ">=", fold["window_start"]),
                                                           ("date", "<=", fold["window_end"])])
    out = backtest.window_actuals(rows, fold)
    return out.astype({"family": str, "store_nbr": "int16"})


# ------------------------------------------------------------- scoring


def policy_long(scored: pd.DataFrame) -> pd.DataFrame:
    """One row per policy and series-day with order, actual, c_u and c_o."""
    base = scored[["date", "store_nbr", "family", "fold", "cost_type", "actual", "c_u", "c_o"]]
    return pd.concat([
        base.assign(policy="A_last_week", order=scored["last_week"].to_numpy()),
        base.assign(policy="B_mean_forecast", order=scored["forecast"].to_numpy()),
        base.assign(policy="C_quantile", order=scored["order_quantile"].to_numpy()),
    ], ignore_index=True)


def score_metrics(scored: pd.DataFrame, wide: pd.DataFrame, fold: pd.Series) -> pd.DataFrame:
    """WAPE, MASE, bias and RMSLE of LightGBM and the comparator."""
    long = pd.concat([
        scored.assign(model="lightgbm"),
        scored.assign(model=COMPARATOR, forecast=scored["seasonal_ma"]),
    ], ignore_index=True)[backtest.FORECAST_COLUMNS]
    scales = metrics.mase_scales(wide, as_folds(fold)).astype({"family": str})
    return metrics.score_by_fold(long, scales)


def score_intervals(scored: pd.DataFrame) -> pd.DataFrame:
    """Coverage, misses below and above, and width: in total and by cost
    type, family group and horizon day."""
    total = scored.assign(all="all")
    parts = []
    for key, frame in [("all", total), ("cost_type", scored), ("family_group", scored), ("horizon_day", scored)]:
        part = intervals.interval_scores(frame, [key]).rename(columns={key: "group"})
        parts.append(part.assign(breakdown=key, group=part["group"].astype(str)))
    out = pd.concat(parts, ignore_index=True)
    return out[["breakdown", "group", *[c for c in out.columns if c not in ("breakdown", "group")]]]


def score_policies(scored: pd.DataFrame) -> pd.DataFrame:
    """Cost, fill rate and waste rate of each policy, in total and by cost type."""
    orders = policy_long(scored)
    total = decision.policy_outcomes(orders.assign(group="all"), ["group"]).assign(breakdown="total")
    by_type = decision.policy_outcomes(orders, ["cost_type"]).rename(columns={"cost_type": "group"})
    out = pd.concat([total, by_type.assign(breakdown="cost_type")], ignore_index=True)
    return out[["breakdown", "group", *[c for c in out.columns if c not in ("breakdown", "group")]]]


def score_quantiles(scored: pd.DataFrame) -> pd.DataFrame:
    """Per cost type: where the q* order lies among the actuals, and its
    pinball loss against the mean forecast at the same level."""
    rows = scored[scored["actual"].notna()]
    out = []
    for cost_type, part in rows.groupby("cost_type"):
        q = float(part["q_star"].iloc[0])
        below, at_or_below = decision.share_range(part["actual"], part["order_quantile"])
        out.append({
            "cost_type": cost_type, "q_star": q, "share_below": below, "share_at_or_below": at_or_below,
            "gap": decision.gap_to_range(q, below, at_or_below),
            "pinball_quantile": metrics.pinball_loss(part["actual"], part["order_quantile"], q),
            "pinball_mean_forecast": metrics.pinball_loss(part["actual"], part["forecast"], q),
            "rows": int(len(part)),
        })
    return pd.DataFrame(out)


def series_totals(scored: pd.DataFrame, wide: pd.DataFrame, fold: pd.Series) -> pd.DataFrame:
    """Per series sums that every bootstrap statistic is built from."""
    rows = scored[scored["actual"].notna()].copy()
    for name, column in [("lgbm", "forecast"), ("base", "seasonal_ma")]:
        rows[f"abs_{name}"] = (rows[column] - rows["actual"]).abs()
        rows[f"err_{name}"] = rows[column] - rows["actual"]
    rows["inside"] = ((rows["actual"] >= rows["lower_80"]) & (rows["actual"] <= rows["upper_80"])).astype(float)
    for policy, column in [("A", "last_week"), ("B", "forecast"), ("C", "order_quantile")]:
        rows[f"cost_{policy}"] = decision.newsvendor_cost(rows["actual"], rows[column], rows["c_u"], rows["c_o"])
    sums = ["actual", "abs_lgbm", "abs_base", "err_lgbm", "err_base", "inside", "cost_A", "cost_B", "cost_C"]
    out = rows.groupby(backtest.SERIES_KEY)[sums].sum().assign(rows=rows.groupby(backtest.SERIES_KEY).size())
    scale = metrics.mase_scale(_string_families(wide.loc[: fold["cutoff"]]))
    out["scale"] = scale.reindex(out.index).to_numpy()
    usable = out["scale"] > 0
    out["mase_lgbm"] = (out["abs_lgbm"] / out["rows"] / out["scale"]).where(usable)
    out["mase_base"] = (out["abs_base"] / out["rows"] / out["scale"]).where(usable)
    return out


def _statistics(t: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Every bootstrap statistic from (weighted) series sums."""
    stats = {
        "wape_lightgbm": t["abs_lgbm"] / t["actual"],
        "wape_" + COMPARATOR: t["abs_base"] / t["actual"],
        "bias_lightgbm": t["err_lgbm"] / t["actual"],
        "bias_" + COMPARATOR: t["err_base"] / t["actual"],
        "mase_lightgbm": t["mase_lgbm"] / t["mase_n"],
        "mase_" + COMPARATOR: t["mase_base"] / t["mase_n"],
        "interval_coverage": t["inside"] / t["rows"],
    }
    stats["wape_gap_lightgbm_minus_" + COMPARATOR] = stats["wape_lightgbm"] - stats["wape_" + COMPARATOR]
    for policy in "ABC":
        stats[f"cost_per_sales_{policy}"] = t[f"cost_{policy}"] / t["actual"]
    stats["cost_per_sales_gap_C_minus_B"] = stats["cost_per_sales_C"] - stats["cost_per_sales_B"]
    return stats


def series_bootstrap(totals: pd.DataFrame, samples: int = BOOTSTRAP_SAMPLES, seed: int = SEED) -> pd.DataFrame:
    """95% intervals by resampling whole series with replacement.

    Days of one series are correlated, so series, not days, are the units
    drawn. Each draw is a vector of counts per series; weighted sums give
    every statistic at once.
    """
    values = totals.assign(
        mase_n=totals["mase_lgbm"].notna().astype(float),
        mase_lgbm=totals["mase_lgbm"].fillna(0.0),
        mase_base=totals["mase_base"].fillna(0.0),
    ).drop(columns="scale")
    rng = np.random.default_rng(seed)
    n = len(values)
    counts = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(samples)]).astype(float)
    matrix = values.to_numpy(dtype="float64")
    drawn = counts @ matrix
    full = matrix.sum(axis=0)
    point = _statistics(dict(zip(values.columns, full)))
    # A draw can hold no series with a MASE scale; that draw gives no MASE and is skipped.
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = _statistics({c: drawn[:, i] for i, c in enumerate(values.columns)})
    return pd.DataFrame([
        {"statistic": name, "value": float(point[name]), "lower_95": float(np.nanpercentile(boot[name], 2.5)),
         "upper_95": float(np.nanpercentile(boot[name], 97.5))}
        for name in point
    ])


def score_holdout(forecasts: pd.DataFrame, actuals: pd.DataFrame, wide: pd.DataFrame, fold: pd.Series) -> dict:
    """Every holdout result table from sealed forecasts and the actuals."""
    keys = ["date", *backtest.SERIES_KEY]
    scored = forecasts.merge(actuals, on=keys, how="left", validate="one_to_one")
    assert len(scored) == len(forecasts), "rows were lost when the actuals were joined"
    return {
        "scored": scored,
        "metrics": score_metrics(scored, wide, fold),
        "bootstrap": series_bootstrap(series_totals(scored, wide, fold)),
        "intervals": score_intervals(scored),
        "policies": score_policies(scored),
        "quantiles": score_quantiles(scored),
    }


# --------------------------------------------------------- write-once run

RESULT_FILES = {
    "scored": "holdout_scored.parquet",
    "metrics": "holdout_metrics.csv",
    "bootstrap": "holdout_bootstrap.csv",
    "intervals": "holdout_intervals.csv",
    "policies": "holdout_policies.csv",
    "quantiles": "holdout_quantiles.csv",
}


def _save_result(name: str, frame: pd.DataFrame, run_dir: Path) -> Path:
    path = run_dir / RESULT_FILES[name]
    if path.suffix == ".parquet":
        frame.to_parquet(path, index=False)
    else:
        path.write_bytes(_csv_bytes(frame))
    return path


def _load_result(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def _write_record(record: dict, run_dir: Path) -> None:
    (run_dir / RUN_RECORD_NAME).write_bytes(_json_bytes(record))


def run_holdout(
    table: pd.DataFrame,
    wide: pd.DataFrame,
    frozen_dir: Path = FROZEN_DIR,
    model_dir: Path = FROZEN_MODEL_DIR,
    run_dir: Path = RUN_DIR,
    reports_dir: Path | None = REPORTS_DIR,
) -> tuple[dict, str]:
    """Score the holdout once; on any later call, verify and return the saved results.

    First call: verify the freeze, forecast from frozen files, save and hash
    the forecasts (sealed) before any actual is read, then read the actuals,
    score, save and hash every result. Later calls verify the manifest, the
    sealed forecasts and every result against the run record and load them;
    any change raises and nothing is reported. If a call stopped after
    sealing, the next one scores the sealed forecasts and never forecasts again.
    Returns the results and "scored now" or "verified, not rescored".
    """
    manifest_path = frozen_dir / MANIFEST_NAME
    verify_manifest(manifest_path)
    record_path = run_dir / RUN_RECORD_NAME
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else None
    if record is not None and record["manifest_sha256"] != sha256_file(manifest_path):
        raise FrozenArtifactError("the manifest changed after the holdout forecasts were sealed")

    frozen = load_frozen(frozen_dir, model_dir)
    fold = frozen["fold"]
    forecasts_path = run_dir / FORECASTS_NAME
    if record is None:
        run_dir.mkdir(parents=True, exist_ok=True)
        forecasts = forecast_from_frozen(table, wide, frozen)
        forecasts.to_parquet(forecasts_path, index=False)
        record = {
            "manifest_sha256": sha256_file(manifest_path),
            "sealed_at": pd.Timestamp.now().isoformat(timespec="seconds"),
            "forecasts": {_name(forecasts_path): sha256_file(forecasts_path)},
            "forecast_rows": len(forecasts),
            "crossed_q10_q90": int(forecasts.attrs["crossed_q10_q90"]),
            "crossed_quantiles": int(forecasts.attrs["crossed_quantiles"]),
            "results": None,
        }
        _write_record(record, run_dir)
    if _mismatches(record["forecasts"]):
        raise FrozenArtifactError("the sealed holdout forecasts changed")

    if record["results"] is None:
        forecasts = pd.read_parquet(forecasts_path)
        results = score_holdout(forecasts, load_actuals(fold), wide, fold)
        paths = {name: _save_result(name, frame, run_dir) for name, frame in results.items()}
        record["results"] = {_name(path): sha256_file(path) for path in paths.values()}
        record["scored_at"] = pd.Timestamp.now().isoformat(timespec="seconds")
        _write_record(record, run_dir)
        status = "scored now"
    else:
        status = "verified, not rescored"
    bad = _mismatches(record["results"])
    if bad:
        raise FrozenArtifactError(f"saved holdout results changed: {bad}")
    results = {name: _load_result(run_dir / file) for name, file in RESULT_FILES.items()}
    if reports_dir is not None:
        for name, file in RESULT_FILES.items():
            if file.endswith(".csv"):
                shutil.copyfile(run_dir / file, reports_dir / file)
        shutil.copyfile(record_path, reports_dir / RUN_RECORD_NAME)
    return results, status


# ----------------------------------------------------------------- CLI


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit and cache one final model (cutoff at the development end).")
    parser.add_argument("--fit", choices=list(MODEL_KINDS), required=True)
    args = parser.parse_args()
    fold = final_fold()
    start = time.time()
    table, _ = build_forecast_inputs(fold)
    print(f"feature table built in {(time.time() - start) / 60:.1f} min", flush=True)
    start = time.time()
    info = fit_final(table, fold, args.fit)
    print(f"{args.fit}: best iteration {info['best_iteration']}, {info['rows_train']:,} training rows, "
          f"{(time.time() - start) / 60:.1f} min, {info['model_file']}", flush=True)


if __name__ == "__main__":
    main()
