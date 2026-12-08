"""One global LightGBM regressor across all series, one model per fold.

Direct strategy: every sales input is at least 16 days old (src/features.py),
so a single model trained on rows up to the cutoff forecasts all 16 days of
the window from the same feature table.

Per fold:
- training rows: TRAIN_START up to 16 days before the cutoff;
- early stopping: the last 16 days up to the cutoff, never the scored window;
- forecast: the 16 window days of every series that started by the cutoff.

The target is log1p(sales_model); forecasts are expm1 of the prediction,
clipped at zero. Closed and unrecorded days are never targets.
"""

import gc
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src import backtest, data, features, metrics

TRAIN_START = pd.Timestamp("2014-05-01")  # promotions are recorded from April 2014
MODEL_DIR = data.PROJECT_ROOT / "models" / "lgbm"
MODEL_NAME = "lightgbm"
MAX_ROUNDS = 3000
EARLY_STOPPING_ROUNDS = 100
BIAS_MARGIN = 0.02  # fixed before the run: pooled calibration bias this far below zero is material

BASE_PARAMS = {
    "objective": "regression",  # squared error on the log1p scale
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "seed": 42,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 4,  # physical cores of the development machine
    "verbose": -1,
}
# Light tuning on the calibration folds only: tree size and leaf minimum.
TUNING_GRID = {
    "leaves63_min100": {"num_leaves": 63, "min_data_in_leaf": 100},
    "leaves255_min100": {"num_leaves": 255, "min_data_in_leaf": 100},
    "leaves255_min300": {"num_leaves": 255, "min_data_in_leaf": 300},
}


# ------------------------------------------------------------- rows


def fold_masks(table: pd.DataFrame, fold: pd.Series, train_start: pd.Timestamp = TRAIN_START) -> dict[str, pd.Series]:
    """Training, early-stopping and forecast rows of one fold.

    The early-stopping window has the length of the forecast window and ends
    on the cutoff, so it mirrors the task without touching the scored days.
    """
    valid_start = fold["cutoff"] - pd.Timedelta(days=data.HORIZON_DAYS - 1)
    has_target = table["y"].notna()
    first_date = table.groupby(["store_nbr", "family"], observed=True)["date"].transform("min")
    return {
        "train": has_target & table["date"].between(train_start, valid_start - pd.Timedelta(days=1)),
        "valid": has_target & table["date"].between(valid_start, fold["cutoff"]),
        # Every day of the window (closed days too), for series started by the cutoff.
        "window": table["date"].between(fold["window_start"], fold["window_end"]) & (first_date <= fold["cutoff"]),
    }


# -------------------------------------------------------------- fit


def _model_path(fold_number: int, config: str, key: str):
    return MODEL_DIR / f"fold{fold_number}_{config}_{key[:12]}.txt"


def fit(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_valid: pd.DataFrame,
    y_valid: np.ndarray,
    params: dict,
    max_rounds: int = MAX_ROUNDS,
) -> lgb.Booster:
    """Train on log1p(y) with early stopping on the validation rows."""
    train_set = lgb.Dataset(x_train, np.log1p(y_train), categorical_feature=features.CATEGORICAL_FEATURES, free_raw_data=True)
    valid_set = lgb.Dataset(x_valid, np.log1p(y_valid), reference=train_set)
    return lgb.train(
        params,
        train_set,
        num_boost_round=max_rounds,
        valid_sets=[valid_set],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )


def fit_cached(
    x_train, y_train, x_valid, y_valid, params: dict, fold_number: int, config: str, max_rounds: int = MAX_ROUNDS
) -> tuple[lgb.Booster, Path]:
    """fit, saved to models/lgbm under a hash of its inputs and reloaded on a rerun.

    The saved model holds only the trees up to the best iteration. Returns the
    model and its file, so the final model can be frozen from that exact file.
    """
    key = joblib.hash((params, max_rounds, list(x_train.columns), x_train, y_train, x_valid, y_valid))
    path = _model_path(fold_number, config, key)
    if not path.exists():
        booster = fit(x_train, y_train, x_valid, y_valid, params, max_rounds)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        booster.save_model(str(path), num_iteration=booster.best_iteration)
    return lgb.Booster(model_file=str(path)), path


def predict(booster: lgb.Booster, x: pd.DataFrame) -> np.ndarray:
    """Forecast on the sales scale: expm1 of the log1p prediction, clipped at zero."""
    return np.clip(np.expm1(booster.predict(x)), 0.0, None)


def family_ratios(family: pd.Series, actual: np.ndarray, forecast: np.ndarray) -> pd.Series:
    """Per family: total actual over total forecast on the early-stopping window.

    Used to correct the back-transform bias if it proves material. 1 where
    a family has no forecast volume to scale.
    """
    frame = pd.DataFrame({"family": family.astype(str).to_numpy(), "actual": actual, "forecast": forecast})
    totals = frame.groupby("family")[["actual", "forecast"]].sum()
    ratio = totals["actual"] / totals["forecast"]
    return ratio.where(totals["forecast"] > 0, 1.0).rename("ratio")


# ------------------------------------------------------------- folds


def run_fold(
    table: pd.DataFrame, fold: pd.Series, config: str, params: dict, max_rounds: int = MAX_ROUNDS
) -> tuple[pd.DataFrame, dict, pd.Series, pd.Series]:
    """Fit one fold and forecast its window.

    Returns the forecast rows (shared table columns plus forecast_median and
    the family ratio), fit information, gain importance and family ratios.
    """
    masks = fold_masks(table, fold)
    x_train = features.model_matrix(table[masks["train"]])
    y_train = table.loc[masks["train"], "y"].to_numpy()
    x_valid = features.model_matrix(table[masks["valid"]])
    y_valid = table.loc[masks["valid"], "y"].to_numpy()
    booster, model_file = fit_cached(x_train, y_train, x_valid, y_valid, {**params}, int(fold["fold"]), config, max_rounds)
    rows_train = len(x_train)
    del x_train, y_train
    gc.collect()

    valid_forecast = predict(booster, x_valid)
    ratios = family_ratios(table.loc[masks["valid"], "family"], y_valid, valid_forecast)

    window = table.loc[masks["window"], ["date", "store_nbr", "family", "y"]]
    forecast = predict(booster, features.model_matrix(table[masks["window"]]))
    out = window.rename(columns={"y": "actual"}).assign(
        fold=int(fold["fold"]),
        model=MODEL_NAME,
        forecast_median=forecast.astype("float32"),
        family_ratio=window["family"].astype(str).map(ratios).to_numpy(dtype="float32"),
    )
    info = {
        "fold": int(fold["fold"]),
        "config": config,
        "rows_train": rows_train,
        "rows_valid": len(x_valid),
        "best_iteration": booster.current_iteration(),
        "valid_wape": metrics.wape(y_valid, valid_forecast),
        "model_file": str(model_file),
    }
    importance = pd.Series(booster.feature_importance("gain"), index=booster.feature_name(), name=int(fold["fold"]))
    return out, info, importance, ratios


def run_folds(
    table: pd.DataFrame, folds: pd.DataFrame, config: str, params: dict, max_rounds: int = MAX_ROUNDS
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """run_fold on each fold. Returns forecast rows, fit info and gain importance (feature x fold)."""
    rows, infos, importances = [], [], []
    for _, fold in folds.iterrows():
        out, info, importance, _ = run_fold(table, fold, config, params, max_rounds)
        rows.append(out)
        infos.append(info)
        importances.append(importance)
        gc.collect()
    forecasts = pd.concat(rows, ignore_index=True)
    forecasts["family"] = forecasts["family"].astype(str)
    return forecasts, pd.DataFrame(infos), pd.concat(importances, axis=1)


# ----------------------------------------------------------- tuning


def tune(table: pd.DataFrame, folds: pd.DataFrame, grid: dict = TUNING_GRID) -> tuple[pd.DataFrame, dict]:
    """Every grid configuration on the calibration folds; the evaluation folds are not used.

    Returns one row per configuration and fold (WAPE of the uncorrected
    forecast, best iteration) and the forecast rows per configuration, so
    the chosen configuration's calibration folds need no refit.
    """
    calibration = folds[folds["role"] == "calibration"]
    records, outputs = [], {}
    for config, settings in grid.items():
        forecasts, info, importance = run_folds(table, calibration, config, {**BASE_PARAMS, **settings})
        outputs[config] = (forecasts, info, importance)
        for fold_number, rows in forecasts.groupby("fold"):
            fit_info = info.set_index("fold").loc[fold_number]
            records.append(
                {
                    "config": config,
                    **settings,
                    "fold": fold_number,
                    "wape": metrics.wape(rows["actual"], rows["forecast_median"]),
                    "best_iteration": int(fit_info["best_iteration"]),
                }
            )
    return pd.DataFrame(records), outputs


def choose_config(tuning: pd.DataFrame) -> str:
    """Lowest mean WAPE over the calibration folds."""
    return tuning.groupby("config")["wape"].mean().idxmin()


# ------------------------------------------------- back-transform bias


def bias_is_material(forecasts: pd.DataFrame, folds: pd.DataFrame) -> tuple[bool, float]:
    """Is the pooled bias of the uncorrected forecast on the calibration folds
    at least BIAS_MARGIN below zero? Returns the decision and the bias."""
    calibration = forecasts["fold"].isin(folds.loc[folds["role"] == "calibration", "fold"])
    rows = forecasts[calibration]
    value = metrics.bias(rows["actual"], rows["forecast_median"])
    return bool(value <= -BIAS_MARGIN), value


def finalize(forecasts: pd.DataFrame, correct: bool) -> pd.DataFrame:
    """Shared forecast table: forecast is the ratio-corrected value when the
    bias was material, the plain back-transform otherwise."""
    forecast = forecasts["forecast_median"] * forecasts["family_ratio"] if correct else forecasts["forecast_median"]
    out = forecasts.assign(forecast=forecast)
    out = out[[*backtest.FORECAST_COLUMNS, "forecast_median", "family_ratio"]]
    out = out.astype({"forecast": "float32", "actual": "float32", "fold": "int8", "store_nbr": "int16"})
    return out.assign(model=out["model"].astype("category"))


def importance_share(importance: pd.DataFrame) -> pd.DataFrame:
    """Gain importance per fold as a share of the fold total, with mean and spread."""
    share = importance / importance.sum()
    return share.assign(mean=share.mean(axis=1), std=share.std(axis=1)).sort_values("mean", ascending=False)



# ------------------------------------------------------------ figures


def plot_importance(share: pd.DataFrame, top: int = 20):
    """Mean gain share of the top features over all folds, with the fold range."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    from src.exploration import INK_SECONDARY, SERIES_COLORS, _style

    shown = share.head(top).iloc[::-1]
    folds = shown.drop(columns=["mean", "std"])
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(shown.index, shown["mean"], color=SERIES_COLORS[0], height=0.7)
    # Thin line: lowest to highest share across folds.
    ax.hlines(range(len(shown)), folds.min(axis=1), folds.max(axis=1), color=INK_SECONDARY, linewidth=1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
    _style(ax, f"LightGBM gain importance, top {top} features", "Mean share of total gain over the 8 folds; line: range across folds")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_by_horizon(by_horizon: pd.DataFrame, models: list[str]):
    """WAPE by horizon day on the evaluation folds, one line per model."""
    import matplotlib.pyplot as plt

    from src.exploration import INK, SERIES_COLORS, _style

    fig, ax = plt.subplots(figsize=(8, 4))
    for color, model in zip(SERIES_COLORS, models):
        values = by_horizon[model]
        ax.plot(values.index, values.to_numpy(), color=color, linewidth=2, marker="o", markersize=4, label=model)
        ax.annotate(model, (values.index[-1], values.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.set_xlabel("horizon day (days after the cutoff)")
    ax.set_ylabel("WAPE")
    ax.set_ylim(bottom=0)
    ax.set_xticks(range(1, data.HORIZON_DAYS + 1))
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _style(ax, "Error by horizon day", "Pooled WAPE over all series, evaluation folds")
    fig.tight_layout()
    return fig
