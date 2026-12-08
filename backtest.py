"""
Simple out-of-sample backtest: optimised portfolio vs equal-weight vs benchmark.
Weights are fitted ONLY on the training window and then frozen for the test window
(daily-rebalanced to constant weights - a simplifying assumption, no transaction costs).
"""
import numpy as np
import pandas as pd

import config
from src import metrics, optimizer


def run_backtest(asset_rets, bench_rets):
    split = int(len(asset_rets) * config.TRAIN_FRACTION)
    train, test = asset_rets.iloc[:split], asset_rets.iloc[split:]
    mu, cov = train.mean() * config.TRADING_DAYS, train.cov() * config.TRADING_DAYS
    w_opt = optimizer.max_sharpe(mu, cov)
    w_eq = np.full(asset_rets.shape[1], 1 / asset_rets.shape[1])

    series = {
        "Optimized (trained on past)": test @ w_opt,
        "Equal Weight": test @ w_eq,
        "Benchmark (Nifty 50)": bench_rets.loc[test.index],
    }
    rows = {}
    for name, r in series.items():
        rows[name] = {
            "Total Return": (1 + r).prod() - 1,
            "Annualized Return": (1 + r).prod() ** (config.TRADING_DAYS / len(r)) - 1,
            "Annualized Volatility": metrics.ann_vol(r),
            "Sharpe Ratio": metrics.sharpe(r),
            "Max Drawdown": metrics.max_drawdown(r),
        }
    table = pd.DataFrame(rows).T
    return {"table": table, "series": series, "weights": pd.Series(w_opt, index=asset_rets.columns),
            "train_end": train.index[-1], "test_start": test.index[0], "test_end": test.index[-1]}
