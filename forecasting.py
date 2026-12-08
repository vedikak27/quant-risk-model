"""
Time-series projection of the optimised portfolio VALUE.

Models (all fitted on log(value) so forecasts stay positive and growth is multiplicative):
  1. ARIMA(1,1,1) with drift   <- primary model, gives model-based 95% CI
  2. Holt ETS (damped trend)   <- exponential smoothing
  3. Simple Moving Average     <- drift = mean of last 60 daily log-returns
  4. Monte-Carlo GBM (bonus)   <- 5,000 simulated paths -> fan chart

A 30-day hold-out test compares the models (RMSE, MAPE, CI coverage).
"""
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

import config

Z95 = 1.96
SMA_WINDOW = 60


def _arima(logv, h):
    try:
        res = ARIMA(logv, order=(1, 1, 1), trend="t").fit()
    except Exception:
        res = ARIMA(logv, order=(0, 1, 0), trend="t").fit()
    fc = res.get_forecast(h)
    ci = np.asarray(fc.conf_int(alpha=0.05))
    return np.exp(np.asarray(fc.predicted_mean)), np.exp(ci[:, 0]), np.exp(ci[:, 1])


def _ets(logv, h):
    res = ExponentialSmoothing(logv, trend="add", damped_trend=True,
                               initialization_method="estimated").fit()
    mean = np.asarray(res.forecast(h))
    sigma = np.std(res.resid, ddof=1)
    half = Z95 * sigma * np.sqrt(np.arange(1, h + 1))     # random-walk style fan-out
    return np.exp(mean), np.exp(mean - half), np.exp(mean + half)


def _sma(logv, h):
    r = np.diff(logv)
    drift = r[-SMA_WINDOW:].mean()
    steps = np.arange(1, h + 1)
    mean = logv[-1] + drift * steps
    half = Z95 * r.std(ddof=1) * np.sqrt(steps)
    return np.exp(mean), np.exp(mean - half), np.exp(mean + half)


def _monte_carlo(logv, h, n_sims=5000):
    rng = np.random.default_rng(config.RANDOM_SEED)
    r = np.diff(logv)
    sims = rng.normal(r.mean(), r.std(ddof=1), size=(h, n_sims)).cumsum(axis=0) + logv[-1]
    p = np.exp(np.percentile(sims, [2.5, 50, 97.5], axis=1))
    return p[1], p[0], p[2]


MODELS = {"ARIMA(1,1,1)": _arima, "ETS (Holt damped)": _ets,
          "Simple Moving Average": _sma, "Monte Carlo GBM": _monte_carlo}


def _run(fn, logv, h):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(logv, h)


def forecast_portfolio(value, horizon=config.FORECAST_HORIZON, holdout=config.HOLDOUT_DAYS):
    """value: pd.Series of portfolio value indexed by date."""
    logv = np.log(value.values)
    future_idx = pd.bdate_range(value.index[-1] + pd.Timedelta(days=1), periods=horizon)

    # ---- 1) hold-out evaluation ----
    train, actual = logv[:-holdout], value.values[-holdout:]
    hold_preds, rows = {}, []
    for name, fn in MODELS.items():
        mean, lo, hi = _run(fn, train, holdout)
        hold_preds[name] = (mean, lo, hi)
        rows.append({
            "model": name,
            "rmse": float(np.sqrt(np.mean((mean - actual) ** 2))),
            "mape": float(np.mean(np.abs(mean - actual) / actual)),
            "ci_coverage": float(np.mean((actual >= lo) & (actual <= hi))),
        })
    evaluation = pd.DataFrame(rows).set_index("model")

    # ---- 2) final forecast on full history ----
    forecasts = {}
    for name, fn in MODELS.items():
        mean, lo, hi = _run(fn, logv, horizon)
        forecasts[name] = pd.DataFrame({"forecast": mean, "lower_95": lo, "upper_95": hi},
                                       index=future_idx)

    # ---- 3) milestone table for the primary model ----
    last = float(value.iloc[-1])
    prim = forecasts["ARIMA(1,1,1)"]
    milestones = []
    for h in sorted({30, horizon}):
        if h <= horizon:
            row = prim.iloc[h - 1]
            milestones.append({"horizon_days": h,
                               "expected_value": row.forecast, "lower_95": row.lower_95,
                               "upper_95": row.upper_95,
                               "expected_return": row.forecast / last - 1,
                               "lower_return": row.lower_95 / last - 1,
                               "upper_return": row.upper_95 / last - 1})
    return {"forecasts": forecasts, "evaluation": evaluation,
            "holdout": {"index": value.index[-holdout:], "actual": actual, "preds": hold_preds},
            "milestones": pd.DataFrame(milestones), "last_value": last}
