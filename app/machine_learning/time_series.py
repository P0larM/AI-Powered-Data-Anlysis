"""
Time-series forecasting.

The query supplies one row per period (date + value). The series is made
regular (missing periods are filled by interpolation when there are few),
the last stretch is held out, every requested model is fitted on the rest
and scored on that hold-out, and the best (or the requested) model is refit
on the full series to forecast ahead with 95% prediction intervals.

Models
    naive                  Next value = last value. The baseline every model must beat.
    seasonal_naive         Next value = value one season ago (e.g. same month last year).
    exponential_smoothing  ETS: weighted average of the past with more weight on recent
                           points; optional (damped) trend and seasonality, chosen by AIC.
    arima                  ARIMA / seasonal ARIMA: models autocorrelation in the series
                           (and its differences); orders chosen by AIC from a small grid.
    theta                  Theta method: smoothed level plus a linear trend, after removing
                           seasonality. Simple and a strong performer in forecasting contests.

Accuracy is reported as MAE, RMSE, MAPE (when the series has no zeros) and
MASE: the model's error divided by the in-sample error of the naive
(seasonal naive, if seasonal) forecast. MASE < 1 means the model beats the
naive method; MASE >= 1 means it doesn't.
"""
import itertools
import warnings as _warnings

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

MODELS = ("naive", "seasonal_naive", "exponential_smoothing", "arima", "theta")
MODEL_LABELS = {
    "naive": "Naive (last value)",
    "seasonal_naive": "Seasonal naive",
    "exponential_smoothing": "Exponential smoothing (ETS)",
    "arima": "ARIMA",
    "theta": "Theta",
}
FREQUENCIES = {          # name -> (pandas period alias, default seasonal period)
    "hour": ("h", 24),
    "day": ("D", 7),
    "week": ("W", 52),
    "month": ("M", 12),
    "quarter": ("Q", 4),
    "year": ("Y", 1),
}
MIN_OBSERVATIONS = 12
MAX_OBSERVATIONS = 2_000      # longer series keep only the most recent points
MAX_HORIZON = 100
MAX_MISSING_SHARE = 0.2
MAX_SEASONAL_ARIMA_PERIOD = 12   # seasonal ARIMA with longer seasons is too slow for a request
Z_95 = 1.959964


def _adf_p_value(values):
    """Augmented Dickey-Fuller p-value (small = the series is stationary)."""
    try:
        return float(adfuller(values, autolag="AIC", result_object=False)[1])
    except TypeError:   # statsmodels without result_object
        return float(adfuller(values, autolag="AIC")[1])


def _guess_frequency(index):
    gap_days = index.to_series().diff().dt.total_seconds().median() / 86_400
    for name, limit in (("hour", 0.06), ("day", 1.5), ("week", 8), ("month", 32), ("quarter", 95), ("year", 370)):
        if gap_days <= limit:
            return name
    raise ValueError("Could not work out the time step. Pass `frequency`.")


def prepare_series(df, date_column, value_column, frequency=None):
    """Parsed, sorted, regular series (PeriodIndex-backed timestamps) plus notes."""
    for column in (date_column, value_column):
        if column not in df.columns:
            raise ValueError(f"Column not found: {column}")

    dates = pd.to_datetime(df[date_column], errors="coerce", utc=False)
    values = pd.to_numeric(df[value_column], errors="coerce")
    data = pd.DataFrame({"date": dates, "value": values}).dropna(subset=["date"]).sort_values("date")
    if getattr(data["date"].dt, "tz", None) is not None:
        data["date"] = data["date"].dt.tz_localize(None)
    if len(data) < MIN_OBSERVATIONS:
        raise ValueError(f"Need at least {MIN_OBSERVATIONS} dated rows; got {len(data)}.")

    frequency = frequency or _guess_frequency(pd.DatetimeIndex(data["date"]))
    if frequency not in FREQUENCIES:
        raise ValueError(f"frequency must be one of {list(FREQUENCIES)}.")
    alias, default_period = FREQUENCIES[frequency]

    periods = data["date"].dt.to_period(alias)
    if periods.duplicated().any():
        raise ValueError(
            f"Several rows fall in the same {frequency}. Aggregate in SQL first, e.g. "
            f"SELECT date_trunc('{frequency}', date_col) AS period, SUM(value) ... GROUP BY 1 ORDER BY 1."
        )
    series = pd.Series(data["value"].to_numpy(), index=pd.PeriodIndex(periods))
    full_index = pd.period_range(series.index.min(), series.index.max(), freq=alias)
    series = series.reindex(full_index)

    notes = []
    missing = int(series.isna().sum())
    if missing:
        if missing / len(series) > MAX_MISSING_SHARE:
            raise ValueError(
                f"{missing} of {len(series)} {frequency}s have no value. Fill the gaps in SQL "
                "(e.g. treat missing periods as 0 with generate_series) or use a coarser frequency."
            )
        series = series.interpolate(limit_direction="both")
        notes.append(f"{missing} missing {frequency}(s) were filled by linear interpolation.")
    if len(series) > MAX_OBSERVATIONS:
        series = series.iloc[-MAX_OBSERVATIONS:]
        notes.append(f"Only the most recent {MAX_OBSERVATIONS} {frequency}s were used.")

    series.index = series.index.to_timestamp()
    return series, frequency, default_period, missing, notes


# ---------- individual models -------------------------------------------------
# Each returns (point forecast, lower, upper, residuals, details) as numpy arrays.

def _naive(y, h, m):
    last = y.iloc[-1]
    residuals = y.diff().dropna().to_numpy()
    sigma = residuals.std(ddof=1)
    steps = np.arange(1, h + 1)
    mean = np.full(h, last)
    width = Z_95 * sigma * np.sqrt(steps)
    return mean, mean - width, mean + width, residuals, {}


def _seasonal_naive(y, h, m):
    if m < 2 or len(y) < m + 2:
        raise ValueError("needs a seasonal period and at least one full season of data")
    values = y.to_numpy()
    mean = np.array([values[len(values) - m + (i % m)] for i in range(h)])
    residuals = (y - y.shift(m)).dropna().to_numpy()
    sigma = residuals.std(ddof=1)
    seasons_ahead = np.floor(np.arange(h) / m) + 1
    width = Z_95 * sigma * np.sqrt(seasons_ahead)
    return mean, mean - width, mean + width, residuals, {}


def _ets(y, h, m):
    seasonal_options = [None, "add"] if m >= 2 and len(y) >= 2 * m + 2 else [None]
    best = None
    for trend, damped, seasonal in itertools.product([None, "add"], [False, True], seasonal_options):
        if damped and trend is None:
            continue
        try:
            fit = ETSModel(y, error="add", trend=trend, damped_trend=damped, seasonal=seasonal,
                           seasonal_periods=m if seasonal else None).fit(disp=False, maxiter=500)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if np.isfinite(fit.aic) and (best is None or fit.aic < best[0].aic):
            best = (fit, {"trend": trend or "none", "damped": damped, "seasonal": seasonal or "none"})
    if best is None:
        raise ValueError("no exponential smoothing configuration could be fitted")
    fit, details = best
    frame = fit.get_prediction(start=len(y), end=len(y) + h - 1).summary_frame(alpha=0.05)
    return (frame["mean"].to_numpy(), frame["pi_lower"].to_numpy(), frame["pi_upper"].to_numpy(),
            np.asarray(fit.resid), details)


def _arima(y, h, m):
    try:
        d = 0 if _adf_p_value(y.to_numpy()) < 0.05 else 1
    except ValueError:
        d = 1
    seasonal_orders = [(0, 0, 0, 0)]
    if 2 <= m <= MAX_SEASONAL_ARIMA_PERIOD and len(y) >= 3 * m:
        seasonal_orders += [(1, 0, 0, m), (0, 1, 1, m)]
    best = None
    for p, q, seasonal in itertools.product(range(3), range(3), seasonal_orders):
        try:
            fit = SARIMAX(y, order=(p, d, q), seasonal_order=seasonal, trend="c" if d == 0 else "n",
                          enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if np.isfinite(fit.aic) and (best is None or fit.aic < best[0].aic):
            best = (fit, {"order": [p, d, q], "seasonal_order": list(seasonal)})
    if best is None:
        raise ValueError("no ARIMA configuration could be fitted")
    fit, details = best
    frame = fit.get_forecast(h).summary_frame(alpha=0.05)
    burn = max(details["order"][1] + details["seasonal_order"][1] * max(m, 1), 1)
    return (frame["mean"].to_numpy(), frame["mean_ci_lower"].to_numpy(), frame["mean_ci_upper"].to_numpy(),
            np.asarray(fit.resid)[burn:], details)


def _theta(y, h, m):
    seasonal = m >= 2 and len(y) >= 2 * m
    fit = ThetaModel(y, period=m if seasonal else None, deseasonalize=seasonal, method="additive").fit()
    mean = np.asarray(fit.forecast(h))
    intervals = fit.prediction_intervals(h, alpha=0.05)
    # statsmodels' Theta has no in-sample residuals, so the residual check is skipped for it.
    return (mean, intervals["lower"].to_numpy(), intervals["upper"].to_numpy(), np.array([]),
            {"deseasonalized": seasonal, "theta": 2})


_FITTERS = {
    "naive": _naive,
    "seasonal_naive": _seasonal_naive,
    "exponential_smoothing": _ets,
    "arima": _arima,
    "theta": _theta,
}


def _fit(name, y, h, m):
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")    # statsmodels convergence chatter
        return _FITTERS[name](y, h, m)


def _errors(actual, predicted, scale):
    error = actual - predicted
    scores = {
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt((error ** 2).mean())),
        "MAPE %": float(100 * np.abs(error / actual).mean()) if np.all(actual != 0) else None,
        "MASE": float(np.abs(error).mean() / scale) if scale > 0 else None,
    }
    return scores


def forecast(df, date_column, value_column, horizon=12, models=None, frequency=None,
             seasonal_period=None):
    """
    Compare forecasting models on a hold-out and forecast `horizon` periods ahead.

    Returns a dict with the comparison table ("models"), the chosen model,
    the forecast with 95% intervals, series diagnostics and notes.
    """
    models = list(dict.fromkeys(models or MODELS))
    unknown = [m for m in models if m not in MODELS]
    if unknown:
        raise ValueError(f"Unknown model(s) {unknown}. Choose from: {', '.join(MODELS)}.")
    horizon = int(horizon or 12)
    if not 1 <= horizon <= MAX_HORIZON:
        raise ValueError(f"horizon must be between 1 and {MAX_HORIZON}.")

    y, frequency, default_period, filled, notes = prepare_series(df, date_column, value_column, frequency)
    m = int(seasonal_period) if seasonal_period else default_period
    if m >= 2 and len(y) < 2 * m:
        notes.append(f"Less than two full seasons ({m} {frequency}s each); seasonal patterns can't be estimated.")
    n = len(y)

    holdout = min(horizon, max(1, int(round(0.2 * n))))
    train, test = y.iloc[:-holdout], y.iloc[-holdout:]
    if len(train) < MIN_OBSERVATIONS - 2:
        raise ValueError("The series is too short to hold out data for testing.")

    lag = m if m >= 2 and len(train) > m + 1 else 1
    scale = float(np.abs(train.diff(lag).dropna()).mean())

    rows, failed = [], []
    for name in models:
        try:
            predicted, *_rest, details = _fit(name, train, holdout, m)
        except ValueError as error:
            failed.append(f"{MODEL_LABELS[name]}: {error}")
            continue
        rows.append({"Model": MODEL_LABELS[name], "model_key": name,
                     **_errors(test.to_numpy(), predicted, scale), "Settings": details})
    if not rows:
        raise ValueError("No model could be fitted. " + "; ".join(failed))

    rows.sort(key=lambda r: (r["MASE"] if r["MASE"] is not None else r["RMSE"]))
    chosen = rows[0]["model_key"]

    mean, lower, upper, residuals, details = _fit(chosen, y, horizon, m)
    last_period = y.index[-1].to_period(FREQUENCIES[frequency][0])
    future_index = pd.PeriodIndex([last_period + i for i in range(1, horizon + 1)]).to_timestamp()
    forecast_table = pd.DataFrame({
        "period": [d.date().isoformat() if frequency != "hour" else d.isoformat() for d in future_index],
        "forecast": mean, "lower_95": lower, "upper_95": upper,
    })

    residuals = residuals[np.isfinite(residuals)]
    lags = min(10, max(1, len(residuals) // 5))
    ljung_box_p = (float(acorr_ljungbox(residuals, lags=[lags])["lb_pvalue"].iloc[0])
                   if len(residuals) > lags + 2 and np.std(residuals) > 0 else None)
    try:
        adf_p = _adf_p_value(y.to_numpy())
    except ValueError:
        adf_p = None

    naive_row = next((r for r in rows if r["model_key"] == "naive"), None)
    return {
        "date_column": date_column,
        "value_column": value_column,
        "frequency": frequency,
        "seasonal_period": m if m >= 2 else None,
        "observations": n,
        "first_period": y.index[0].date().isoformat(),
        "last_period": y.index[-1].date().isoformat(),
        "missing_periods_filled": filled,
        "holdout_periods": holdout,
        "horizon": horizon,
        "best_model": MODEL_LABELS[chosen],
        "best_model_key": chosen,
        "best_mase": rows[0]["MASE"],
        "naive_mase": naive_row["MASE"] if naive_row else None,
        "chosen_settings": details,
        "models": [{k: v for k, v in r.items() if k != "model_key"} for r in rows],
        "model_keys": [r["model_key"] for r in rows],
        "forecast": forecast_table,
        "last_value": float(y.iloc[-1]),
        "series_mean": float(y.mean()),
        "residual_ljung_box_p_value": ljung_box_p,
        "adf_p_value": adf_p,
        "warnings": notes + [f"Not fitted: {f}" for f in failed],
        "note": f"Models were scored on the last {holdout} {frequency}(s), then the best one was refit on "
                "all data. MASE < 1 beats the naive forecast. Intervals are 95% prediction intervals.",
    }
