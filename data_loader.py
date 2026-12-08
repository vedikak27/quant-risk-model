"""
Data Loader
-----------
Fetch daily adjusted close prices from Yahoo Finance (yfinance), clean them,
and cache to CSV. If the internet / Yahoo is unavailable, it falls back to a
clearly-labelled SYNTHETIC dataset so the pipeline can still be demonstrated.
"""
import time
import numpy as np
import pandas as pd

import config


def _download(tickers, years):
    import yfinance as yf  # imported lazily so offline mode works without it

    end = pd.Timestamp.today().normalize()
    start = end - pd.DateOffset(years=years)
    raw = yf.download(tickers, start=start, end=end + pd.Timedelta(days=1),
                      auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned no data")
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    return close


def _clean(prices, tickers):
    prices = prices.copy()
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices = prices.sort_index()
    missing = [t for t in tickers if t not in prices.columns or prices[t].isna().all()]
    if missing:
        raise RuntimeError(f"No data returned for: {missing}")
    prices = prices[tickers]
    prices = prices.ffill(limit=3).dropna()      # fill short holiday gaps, drop the rest
    return prices


def _synthetic(tickers, years):
    """Single-factor market model with fat tails (Student-t). FOR DEMO ONLY."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    n = years * config.TRADING_DAYS
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    stock_tickers = [t for t in tickers if t != config.BENCHMARK]
    mkt_mu, mkt_sig = 0.12, 0.15
    betas = np.linspace(0.8, 1.15, len(stock_tickers))
    idio_sig = np.array([0.18, 0.17, 0.20, 0.21, 0.19])[: len(stock_tickers)]
    alphas = np.array([0.02, 0.01, 0.00, -0.01, 0.06])[: len(stock_tickers)]

    def t_noise(size):  # unit-variance Student-t, df=5
        return rng.standard_t(5, size) / np.sqrt(5 / 3)

    mkt = mkt_mu / 252 + mkt_sig / np.sqrt(252) * t_noise(n)
    out = {config.BENCHMARK: 18000 * np.cumprod(1 + mkt)}
    for i, t in enumerate(stock_tickers):
        r = (alphas[i] + betas[i] * mkt_mu) / 252 + betas[i] * (mkt - mkt_mu / 252) \
            + idio_sig[i] / np.sqrt(252) * t_noise(n)
        out[t] = 1000 * np.cumprod(1 + r)
    return pd.DataFrame(out, index=dates)[tickers]


def load_prices(use_cache=True, offline=False):
    """Return (prices_df, source_label). Columns = 5 stocks + benchmark."""
    tickers = config.TICKERS + [config.BENCHMARK]
    config.DATA_DIR.mkdir(exist_ok=True)
    cache = config.DATA_DIR / "prices_cache.csv"

    if offline:
        return _synthetic(tickers, config.YEARS), "SYNTHETIC (offline mode)"

    if use_cache and cache.exists() and time.time() - cache.stat().st_mtime < 86400:
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
        return df, "Yahoo Finance (cached today)"

    try:
        prices = _clean(_download(tickers, config.YEARS), tickers)
        prices.to_csv(cache)
        return prices, "Yahoo Finance (live)"
    except Exception as exc:  # network blocked, rate-limited, etc.
        print(f"[WARN] Could not fetch live data ({exc}). Using SYNTHETIC data instead.")
        return _synthetic(tickers, config.YEARS), "SYNTHETIC (fetch failed)"


def to_returns(prices):
    """Simple daily returns."""
    return prices.pct_change().dropna()
