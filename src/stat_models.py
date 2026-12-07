"""Per-series statistical models: ETS and SARIMAX, with and without inputs.

Each chosen series is fitted on its own for every fold, on the last
TRAIN_DAYS days up to the fold cutoff. Closed and unrecorded days stay
missing: the state space models below skip them in the Kalman filter, so
no zero is ever read as demand.

Models and their candidates (the candidate with the lowest AIC on the
training data wins, per series and fold):
- ets: linear exponential smoothing with a weekly season, no trend or a
  damped trend.
- sarimax: seasonal ARIMA with exogenous inputs known in advance
  (promotions, location-aware holidays, Carnival, paydays, month start).
- sarima: the order and transform chosen for sarimax, refitted without
  the inputs, so the comparison isolates what the inputs add.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Memory, Parallel, delayed, parallel_config
from scipy import stats
from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf

from src import backtest, baselines, data, metrics

CACHE_DIR = data.PROJECT_ROOT / "models" / "cache" / "stat_models"
STAT_MODELS = ["ets", "sarimax", "sarima"]
SEASON_DAYS = 7
TRAIN_DAYS = 728  # 104 weeks: two of each calendar week, recent enough to stay relevant
INTERVAL_LEVEL = 0.80
SWING_CV = 0.5  # coefficient of variation above which log1p is also tried
MIN_FLAG_DAYS = 2  # a flag set on fewer training days cannot be estimated
MONTH_START_DAYS = 5  # days 1 to 5 sell 10 to 15% more (Step 2, finding 5)
LJUNG_BOX_LAGS = 14  # two weeks of residual autocorrelation
MAX_ITER = 200
N_JOBS = 4  # one worker per physical core of the development machine

ETS_TRENDS = [False, True]  # no trend, or a damped additive trend
SEASONAL_ORDER = (1, 0, 1, SEASON_DAYS)
# (order, trend): a constant only without differencing, since with d = 1 a
# constant would be a drift that extrapolates growth over the horizon.
SARIMAX_ORDERS = [
    ((1, 0, 0), "c"),
    ((1, 0, 1), "c"),
    ((0, 1, 1), "n"),
    ((1, 1, 1), "n"),
]
EXOG_COLUMNS = [
    "promo_log",
    "is_carnival",
    "hol_national_other",
    "hol_regional",
    "hol_local",
    "hol_additional",
    "hol_work_day",
    "hol_event",
    "is_payday",
    "is_month_start",
    "is_earthquake_period",
]
PANEL_COLUMNS = [
    "store_nbr",
    "family",
    "sales_model",
    "is_closed",
    "is_unrecorded",
    "onpromotion",
    "hol_national",
    "hol_regional",
    "hol_local",
    "hol_additional",
    "hol_work_day",
    "hol_event",
    "is_payday",
    "is_earthquake_period",
]


# ------------------------------------------------------------ inputs


def load_stat_panel(stat_series: pd.DataFrame) -> pd.DataFrame:
    """Development panel rows of the chosen series only, to keep memory low."""
    panel = data.load_development_panel(PANEL_COLUMNS)
    keys = stat_series[backtest.SERIES_KEY]
    chosen = pd.MultiIndex.from_frame(panel[backtest.SERIES_KEY]).isin(pd.MultiIndex.from_frame(keys))
    return panel[chosen].reset_index(drop=True)


def series_frame(rows: pd.DataFrame, carnival: pd.DatetimeIndex) -> pd.DataFrame:
    """One series on a daily index: target y and every exogenous input.

    y is the model history (missing on closed and unrecorded days). The
    inputs are all known in advance for any future date.
    """
    rows = rows.sort_values("date").set_index("date")
    is_carnival = rows.index.isin(carnival)
    frame = pd.DataFrame(index=rows.index)
    frame["y"] = backtest.model_history(rows).astype("float64")
    frame["promo_log"] = np.log1p(rows["onpromotion"].astype("float64"))
    frame["is_carnival"] = is_carnival
    frame["hol_national_other"] = rows["hol_national"] & ~is_carnival
    for column in ["hol_regional", "hol_local", "hol_additional", "hol_work_day", "hol_event"]:
        frame[column] = rows[column]
    frame["is_payday"] = rows["is_payday"]
    frame["is_month_start"] = rows.index.day <= MONTH_START_DAYS
    frame["is_earthquake_period"] = rows["is_earthquake_period"]
    frame[EXOG_COLUMNS] = frame[EXOG_COLUMNS].astype("float64")
    return frame.asfreq("D")


def usable_exog(exog_train: pd.DataFrame) -> list[str]:
    """Inputs that vary enough in the training window to be estimated.

    A constant column cannot be told apart from the level, and a flag set
    on only one day would just fit that day exactly.
    """
    keep = []
    for column in exog_train.columns:
        values = exog_train[column]
        if values.nunique() < 2:
            continue
        is_flag = set(values.unique()) <= {0.0, 1.0}
        if is_flag and values.sum() < MIN_FLAG_DAYS:
            continue
        keep.append(column)
    return keep


def has_large_swings(y: pd.Series) -> bool:
    """True when the spread of the training days is large relative to their level."""
    observed = y.dropna()
    return bool(observed.mean() > 0 and observed.std() / observed.mean() > SWING_CV)


# --------------------------------------------------- transforms and AIC


def to_model_scale(y: pd.Series, transform: str) -> tuple[pd.Series, float]:
    """Series the model is fitted on, and the scale that was divided out.

    Raw series are divided by their mean: on sales in the thousands the
    optimizer fails to converge, while a series around 1 fits reliably.
    """
    if transform == "log1p":
        return np.log1p(y), 1.0
    scale = float(y.mean())
    return y / scale, scale


def sales_scale_aic(aic: float, y_counted: np.ndarray, transform: str, scale: float) -> float:
    """AIC of the model as a density of sales, so raw and log1p fits compare.

    A transform z = g(y) changes the log-likelihood by log |g'(y)| per
    observation: -log(scale) for z = y / scale, -log1p(y) for z = log1p(y).
    """
    if transform == "log1p":
        return aic + 2 * float(np.log1p(y_counted).sum())
    return aic + 2 * len(y_counted) * np.log(scale)


def to_sales_scale(mu: np.ndarray, var: np.ndarray, transform: str, scale: float) -> dict:
    """Point forecasts and 80% bounds on the sales scale, clipped at zero.

    For log1p fits expm1(mu) is the median of the forecast distribution and
    expm1(mu + var / 2) its mean (lognormal); both are kept. Bounds are
    quantiles, so they transform back directly.
    """
    z = stats.norm.ppf(0.5 + INTERVAL_LEVEL / 2)
    sd = np.sqrt(var)
    if transform == "log1p":
        median = np.expm1(mu)
        mean = np.expm1(mu + var / 2)
        lower, upper = np.expm1(mu - z * sd), np.expm1(mu + z * sd)
    else:
        median = mean = mu * scale
        lower, upper = (mu - z * sd) * scale, (mu + z * sd) * scale
    out = {"forecast_median": median, "forecast_mean": mean, "lower_80": lower, "upper_80": upper}
    return {key: np.clip(values, 0.0, None) for key, values in out.items()}


# ---------------------------------------------------------- diagnostics


def ljung_box_pvalue(resid: np.ndarray, lags: int = LJUNG_BOX_LAGS, model_df: int = 0) -> float:
    """Ljung-Box p-value that the residuals hold no autocorrelation up to `lags`.

    Written out because statsmodels' version returns nan on any missing
    residual, and closed days leave gaps. Autocorrelations use only pairs
    where both days are present.
    """
    n = int((~np.isnan(resid)).sum())
    if n <= lags + 1:
        return float("nan")
    r = acf(resid, nlags=lags, missing="conservative", fft=False)[1:]
    q = n * (n + 2) * np.sum(r**2 / (n - np.arange(1, lags + 1)))
    return float(stats.chi2.sf(q, df=max(lags - model_df, 1)))


# ---------------------------------------------------------------- fits


def _build(kind: str, z: pd.Series, exog: pd.DataFrame | None, spec):
    if kind == "ets":
        # Concentrated initial states are solved for, not optimized: the
        # default estimated start fails (nan likelihood) when the window
        # opens with a long unrecorded stretch.
        return ExponentialSmoothing(
            z, trend=spec, damped_trend=spec, seasonal=SEASON_DAYS, initialization_method="concentrated"
        )
    order, trend = spec
    return SARIMAX(z, exog=exog, order=order, seasonal_order=SEASONAL_ORDER, trend=trend)


def _model_df(kind: str, spec) -> int:
    """Estimated dynamic parameters, the degrees of freedom Ljung-Box loses."""
    if kind == "ets":
        return 4 if spec else 2  # level and season smoothing, plus trend and damping
    (p, _, q), _ = spec
    return p + q + SEASONAL_ORDER[0] + SEASONAL_ORDER[2]


def fit_candidate(
    kind: str,
    y_values: np.ndarray,
    start: str,
    exog_train: np.ndarray | None,
    exog_future: np.ndarray | None,
    spec,
    transform: str,
    steps: int,
) -> dict | None:
    """Fit one candidate and forecast `steps` days; None if the fit fails.

    Inputs are plain arrays and a start date because the cache key is a
    hash of the arguments, and the hash of a pandas object can change after
    it is sent to a worker process, which would defeat the cache.

    Returns everything later steps need (forecast on the model scale, its
    variance, AIC on the sales scale, residual checks), not the fitted
    model, so cached results stay small.
    """
    y = pd.Series(y_values, index=pd.date_range(start, periods=len(y_values), freq="D"))
    z, scale = to_model_scale(y, transform)
    try:
        with warnings.catch_warnings():
            # Convergence is recorded below instead of printed.
            warnings.simplefilter("ignore")
            result = _build(kind, z, exog_train, spec).fit(disp=False, maxiter=MAX_ITER)
            forecast = result.get_forecast(steps, exog=exog_future)
    except (np.linalg.LinAlgError, ValueError):
        return None
    if not np.isfinite(result.aic):
        return None

    burn = result.loglikelihood_burn
    counted = y.iloc[burn:].dropna().to_numpy()
    resid = result.filter_results.standardized_forecasts_error[0].copy()
    resid[: max(burn, result.nobs_diffuse)] = np.nan  # diffuse start-up errors are not residuals
    return {
        "aic": sales_scale_aic(result.aic, counted, transform, scale),
        "converged": bool(result.mle_retvals.get("converged", True)),
        "mu": forecast.predicted_mean.to_numpy(),
        "var": forecast.var_pred_mean.to_numpy(),
        "scale": scale,
        "resid": resid.astype("float32"),
        "ljung_box_p": ljung_box_pvalue(resid, model_df=_model_df(kind, spec)),
    }


def _candidates(kind: str, transforms: list[str]) -> list[tuple]:
    specs = ETS_TRENDS if kind == "ets" else SARIMAX_ORDERS
    return [(spec, transform) for transform in transforms for spec in specs]


def _best(fits: list[tuple]) -> tuple | None:
    """Lowest AIC, preferring fits whose optimizer converged."""
    fits = [f for f in fits if f[2] is not None]
    converged = [f for f in fits if f[2]["converged"]]
    pool = converged or fits
    return min(pool, key=lambda f: f[2]["aic"]) if pool else None


def _spec_label(kind: str, spec) -> str:
    if kind == "ets":
        return "damped trend" if spec else "no trend"
    order, trend = spec
    return f"{order}x{SEASONAL_ORDER[:3]}_{SEASON_DAYS} trend={trend}"


def fit_series_fold(
    frame: pd.DataFrame, key: tuple, fold: pd.Series, cache_dir: Path | None = CACHE_DIR
) -> tuple[pd.DataFrame, list[dict], pd.DataFrame]:
    """All three models for one series on one fold.

    Returns forecast rows, one fit record per model and the residuals of
    each chosen fit (for diagnostics).
    """
    cached_fit = Memory(cache_dir, verbose=0).cache(fit_candidate)
    start = fold["cutoff"] - pd.Timedelta(days=TRAIN_DAYS - 1)
    train = frame.loc[start : fold["cutoff"]]
    future = frame.loc[fold["window_start"] : fold["window_end"]]
    steps = len(future)
    assert steps == data.HORIZON_DAYS and train.index[-1] == fold["cutoff"]

    y = train["y"]
    transforms = ["raw", "log1p"] if has_large_swings(y) else ["raw"]
    exog_columns = usable_exog(train[EXOG_COLUMNS])
    exog_train, exog_future = train[exog_columns].to_numpy(), future[exog_columns].to_numpy()

    def fit(kind, exog, future_exog, spec, transform):
        start = train.index[0].strftime("%Y-%m-%d")
        return cached_fit(kind, y.to_numpy(), start, exog, future_exog, spec, transform, steps)

    chosen = {}
    for kind, exog in [("ets", None), ("sarimax", exog_train)]:
        tried = [
            (spec, transform, fit(kind, exog, exog_future if exog is not None else None, spec, transform))
            for spec, transform in _candidates(kind, transforms)
        ]
        chosen[kind] = (kind, _best(tried), len(tried))
    if chosen["sarimax"][1] is not None:
        spec, transform, _ = chosen["sarimax"][1]
        chosen["sarima"] = ("sarimax", (spec, transform, fit("sarimax", None, None, spec, transform)), 1)
    else:
        chosen["sarima"] = ("sarimax", None, 0)

    rows, records, residuals = [], [], []
    for model, (kind, best, n_tried) in chosen.items():
        record = {"fold": int(fold["fold"]), "store_nbr": key[0], "family": key[1], "model": model}
        if best is None or best[2] is None:
            # Every candidate failed: fall back to the seasonal moving average.
            point = _fallback(y, future.index)
            values = {"forecast_median": point, "forecast_mean": point, "lower_80": np.nan, "upper_80": np.nan}
            record |= {"spec": "fallback seasonal_ma", "transform": "raw", "fallback": True}
        else:
            spec, transform, result = best
            values = to_sales_scale(result["mu"], result["var"], transform, result["scale"])
            record |= {
                "spec": _spec_label(kind, spec),
                "transform": transform,
                "fallback": False,
                "aic": result["aic"],
                "converged": result["converged"],
                "ljung_box_p": result["ljung_box_p"],
            }
            residuals.append(
                pd.DataFrame({"date": train.index, "resid": result["resid"]}).assign(
                    fold=record["fold"], store_nbr=key[0], family=key[1], model=model
                )
            )
        record |= {
            "candidates": n_tried,
            "large_swings": len(transforms) == 2,
            "exog_used": ",".join(exog_columns) if model == "sarimax" else "",
            "train_days_observed": int(y.notna().sum()),
        }
        records.append(record)
        rows.append(
            pd.DataFrame({"date": future.index, **values}).assign(
                store_nbr=key[0], family=key[1], fold=record["fold"], model=model
            )
        )
    residual_frame = pd.concat(residuals, ignore_index=True) if residuals else pd.DataFrame()
    return pd.concat(rows, ignore_index=True), records, residual_frame


def _fallback(y: pd.Series, window_dates: pd.DatetimeIndex) -> np.ndarray:
    history = y.to_frame("series")
    forecasts, _ = baselines.baseline_forecasts(history, window_dates)
    return forecasts["seasonal_ma"]["series"].to_numpy()


def run_stat_models(
    panel: pd.DataFrame,
    stat_series: pd.DataFrame,
    folds: pd.DataFrame,
    carnival: pd.DatetimeIndex,
    n_jobs: int = N_JOBS,
    cache_dir: Path | None = CACHE_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Every model on every chosen series and fold, in the shared table format.

    Returns the forecast table (with forecast_median and forecast_mean; the
    point forecast is chosen later by choose_point_forecast), one fit record
    per fold, series and model, and the residuals of the chosen fits.
    """
    frames = {
        key: series_frame(rows, carnival)
        for key, rows in panel.groupby(backtest.SERIES_KEY, observed=True)
    }
    keys = [tuple(k) for k in stat_series[backtest.SERIES_KEY].itertuples(index=False)]
    tasks = [(key, fold) for key in keys for _, fold in folds.iterrows()]
    # Each task gets only its own small series, so workers stay light. One
    # thread per worker: workers that each start a multithreaded linear
    # algebra library compete for the same cores and run slower.
    with parallel_config(backend="loky", inner_max_num_threads=1):
        # max_nbytes=None: the inputs are tiny, so no shared memory files are needed.
        results = Parallel(n_jobs=n_jobs, max_nbytes=None)(
            delayed(fit_series_fold)(frames[key], key, fold, cache_dir) for key, fold in tasks
        )

    forecasts = pd.concat([r[0] for r in results], ignore_index=True)
    actuals = pd.concat([backtest.window_actuals(panel, fold).assign(fold=int(fold["fold"])) for _, fold in folds.iterrows()])
    table = forecasts.merge(actuals, on=["date", *backtest.SERIES_KEY, "fold"], how="left", validate="many_to_one")
    table["family"] = table["family"].astype(str)
    fits = pd.DataFrame([record for r in results for record in r[1]])
    residuals = pd.concat([r[2] for r in results], ignore_index=True)
    return table, fits, residuals


# -------------------------------------------- point forecast of log1p fits


def bias_by_transform(table: pd.DataFrame, fits: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    """Relative bias of log1p and raw fits, per fold role, model and transform.

    Shows the median and the mean point forecast side by side; for raw fits
    they are equal.
    """
    keys = ["fold", "model", *backtest.SERIES_KEY]
    rows = table.merge(fits[[*keys, "transform"]], on=keys).merge(folds[["fold", "role"]], on="fold")
    out = rows.groupby(["role", "model", "transform"], observed=True).apply(
        lambda g: pd.Series(
            {
                "series_folds": g[["fold", *backtest.SERIES_KEY]].drop_duplicates().shape[0],
                "bias_median": metrics.bias(g["actual"], g["forecast_median"]),
                "bias_mean": metrics.bias(g["actual"], g["forecast_mean"]),
            }
        ),
        include_groups=False,
    )
    return out.reset_index()


LOG_BIAS_MARGIN = 0.02  # fixed before looking: log1p bias this far below raw bias is material


def log_bias_is_material(bias_table: pd.DataFrame) -> dict[str, bool]:
    """Per model: is the median bias of log1p fits material on the calibration folds?

    Material means the pooled relative bias of log1p fits (median forecast)
    is at least LOG_BIAS_MARGIN below that of the same model's raw fits.
    """
    calibration = bias_table[bias_table["role"] == "calibration"]
    pivot = calibration.pivot(index="model", columns="transform", values="bias_median")
    decision = {}
    for model in pivot.index:
        if "log1p" not in pivot.columns or pd.isna(pivot.loc[model, "log1p"]):
            decision[model] = False
            continue
        decision[model] = bool(pivot.loc[model, "log1p"] <= pivot.loc[model, "raw"] - LOG_BIAS_MARGIN)
    return decision


def choose_point_forecast(table: pd.DataFrame, use_mean: dict[str, bool]) -> pd.DataFrame:
    """Final shared table: `forecast` is the mean for models where the median
    bias was material, the median otherwise. Bounds are left unchanged.
    """
    mean_models = [model for model, flag in use_mean.items() if flag]
    use = table["model"].isin(mean_models)
    out = table.assign(forecast=np.where(use, table["forecast_mean"], table["forecast_median"]))
    columns = [*backtest.FORECAST_COLUMNS, "forecast_median", *backtest.INTERVAL_COLUMNS]
    out = out[columns].astype(
        {"forecast": "float32", "forecast_median": "float32", "actual": "float32", "lower_80": "float32", "upper_80": "float32", "fold": "int8"}
    )
    return out.assign(model=out["model"].astype("category"))


def plot_residual_diagnostics(residuals: pd.DataFrame, series: list[tuple], model: str, fold: int, lags: int = 28):
    """Per series: standardised residuals over time, their ACF and histogram."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from statsmodels.graphics.tsaplots import plot_acf

    fig, axes = plt.subplots(len(series), 3, figsize=(13, 3 * len(series)), squeeze=False)
    for row, (store, family) in zip(axes, series):
        rows = residuals[
            (residuals["model"] == model)
            & (residuals["fold"] == fold)
            & (residuals["store_nbr"] == store)
            & (residuals["family"] == family)
        ].set_index("date")["resid"].astype("float64")
        row[0].plot(rows.index, rows.to_numpy(), lw=0.6, color="#4c72b0")
        row[0].axhline(0, color="grey", lw=0.8)
        row[0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(row[0].xaxis.get_major_locator()))
        row[0].set_title(f"store {store} {family}: residuals")
        plot_acf(rows.to_numpy(), ax=row[1], lags=lags, missing="conservative", zero=False)
        row[1].set_title("residual ACF")
        row[2].hist(rows.dropna(), bins=40, color="#4c72b0")
        row[2].set_title("residual distribution")
        for ax in row:
            ax.grid(alpha=0.3)
    fig.suptitle(f"{model}, fold {fold}: standardised one-step residuals", y=1.0)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------- comparison


def baselines_on_series(baseline_table: pd.DataFrame, stat_series: pd.DataFrame) -> pd.DataFrame:
    """Baseline rows of the chosen series only, for a like-for-like comparison."""
    keys = stat_series[backtest.SERIES_KEY].astype({"family": str})
    rows = baseline_table.assign(family=baseline_table["family"].astype(str))
    return rows.merge(keys, on=backtest.SERIES_KEY, how="inner")


def compare_with_baselines(
    stat_table: pd.DataFrame, baseline_table: pd.DataFrame, stat_series: pd.DataFrame, scales: pd.DataFrame, folds: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-fold scores and per-series MASE of every model on the chosen series."""
    base = baselines_on_series(baseline_table, stat_series)
    columns = backtest.FORECAST_COLUMNS
    combined = pd.concat([base[columns], stat_table[columns]], ignore_index=True)
    combined = combined.astype({"model": str, "family": str})
    scales = scales.astype({"family": str})
    scores = metrics.score_by_fold(combined, scales).merge(folds[["fold", "role"]], on="fold")
    per_series = metrics.series_mase(combined, scales).merge(folds[["fold", "role"]], on="fold")
    return scores, per_series
