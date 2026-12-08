"""
Risk & performance metrics.  Every function takes DAILY simple returns (pd.Series).
Annualisation uses 252 trading days. Risk-free rate comes from config (0 by default).
"""
import numpy as np
import pandas as pd
from scipy import stats

import config

TD = config.TRADING_DAYS
RF_D = config.RISK_FREE / TD            # daily risk-free

# metrics printed as plain numbers instead of percentages
RATIO_METRICS = {
    "Sharpe Ratio", "Sharpe Ratio (Benchmark)", "Sortino Ratio", "Sortino Ratio (Benchmark)",
    "Information Ratio", "Beta (Portfolio)", "Beta (General)", "R-squared",
    "Alpha Skewness", "Alpha Kurtosis", "Skewness", "Kurtosis",
}


# ---------- building blocks ----------
def cumulative(r):
    return (1 + r).cumprod()


def drawdown_series(r):
    c = cumulative(r)
    return c / c.cummax() - 1


def max_drawdown(r):
    return drawdown_series(r).min()


def ann_vol(r):
    return r.std() * np.sqrt(TD)


def sharpe(r):
    ex = r - RF_D
    sd = ex.std()
    return ex.mean() / sd * np.sqrt(TD) if sd > 0 else np.nan


def sortino(r):
    """Downside deviation uses only returns below the target (the risk-free rate)."""
    ex = r - RF_D
    dd = np.sqrt(np.mean(np.minimum(ex, 0) ** 2))
    return ex.mean() / dd * np.sqrt(TD) if dd > 0 else np.nan


def period_return(r, n_days):
    """Compounded return over the last n trading days."""
    if len(r) < n_days:
        return np.nan
    return (1 + r.iloc[-n_days:]).prod() - 1


def cagr(r, years):
    n = int(years * TD)
    if len(r) < n:
        return np.nan
    total = (1 + r.iloc[-n:]).prod()
    return total ** (1 / years) - 1


def var_cvar(r, conf=config.CONFIDENCE):
    """Historical (non-parametric) VaR / CVaR. Both returned as NEGATIVE returns (losses)."""
    q = np.quantile(r, 1 - conf)
    return q, r[r <= q].mean()


def beta(r, b):
    return r.cov(b) / b.var()


def alpha_series(r, b):
    """Daily Jensen's alpha series: (r - rf) - beta * (b - rf)."""
    bt = beta(r, b)
    return (r - RF_D) - bt * (b - RF_D)


def tracking_error(r, b):
    return (r - b).std() * np.sqrt(TD)


def information_ratio(r, b):
    active = r - b
    sd = active.std()
    return active.mean() / sd * np.sqrt(TD) if sd > 0 else np.nan


def rolling_vol(r, window=config.ROLLING_WINDOW):
    return r.rolling(window).std() * np.sqrt(TD)


# ---------- the full metric table ----------
def full_metrics(r, b):
    """All metrics from the assignment for return series r vs benchmark b."""
    r, b = r.align(b, join="inner")
    a = alpha_series(r, b)
    stress = b <= np.quantile(b, config.STRESS_QUANTILE)
    var95, cvar95 = var_cvar(r)
    reg = stats.linregress(b, r)                      # OLS: r = alpha + beta * b + e
    m = {
        # ratios
        "Sharpe Ratio": sharpe(r),
        "Sharpe Ratio (Benchmark)": sharpe(b),
        "Sortino Ratio": sortino(r),
        "Sortino Ratio (Benchmark)": sortino(b),
        "Information Ratio": information_ratio(r, b),
        # drawdowns
        "Maximum Drawdown (Portfolio)": max_drawdown(r),
        "Maximum Drawdown (Benchmark)": max_drawdown(b),
        # returns
        "1-Day Return": period_return(r, 1),
        "5-Day Return": period_return(r, 5),
        "1 Month Return": period_return(r, 21),
        "3 Month Return": period_return(r, 63),
        "6 Month Return": period_return(r, 126),
        "1Y CAGR": cagr(r, 1),
        "3Y CAGR": cagr(r, 3),
        "5Y CAGR": cagr(r, 5),
        # benchmark returns
        "Benchmark 1D Return": period_return(b, 1),
        "Benchmark 5D Return": period_return(b, 5),
        "Benchmark 1M Return": period_return(b, 21),
        "Benchmark 3M Return": period_return(b, 63),
        "Benchmark 6M Return": period_return(b, 126),
        "Benchmark 1Y CAGR": cagr(b, 1),
        "Benchmark 3Y CAGR": cagr(b, 3),
        "Benchmark 5Y CAGR": cagr(b, 5),
        # volatility & tracking
        "Standard Deviation (Portfolio)": ann_vol(r),
        "Standard Deviation (Benchmark)": ann_vol(b),
        "Tracking Error": tracking_error(r, b),
        "Rolling Standard Deviation (30d, latest)": rolling_vol(r).iloc[-1],
        # sensitivity
        "Beta (Portfolio)": beta(r, b),            # covariance method: Cov(r,b)/Var(b)
        "Beta (General)": reg.slope,               # OLS regression slope (cross-check)
        # alpha & related
        "Jensen's Alpha (Daily)": a.mean(),
        "R-squared": reg.rvalue ** 2,
        "Alpha Skewness": stats.skew(a),
        "Alpha Kurtosis": stats.kurtosis(a),       # excess kurtosis
        "Mean Alpha on Stress Days": a[stress].mean(),
        # VaR / CVaR
        "1-Day VaR (95%)": var95,
        "1-Day CVaR (95%)": cvar95,
        "Annualized VaR (95%, approx)": var95 * np.sqrt(TD),
        "Annualized CVaR (95%, approx)": cvar95 * np.sqrt(TD),
        # distribution
        "Skewness": stats.skew(r),
        "Kurtosis": stats.kurtosis(r),
    }
    return {k: float(v) for k, v in m.items()}


def fmt(name, value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    if name in RATIO_METRICS:
        return f"{value:.2f}"
    if name == "Jensen's Alpha (Daily)":
        return f"{value * 100:.4f}%"
    return f"{value * 100:.2f}%"
