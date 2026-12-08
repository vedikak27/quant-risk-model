"""
Quant Risk & Portfolio Optimisation - run the whole pipeline:
    python main.py              # live Yahoo Finance data
    python main.py --offline    # synthetic demo data (no internet needed)
    python main.py --refresh    # ignore today's cached prices
"""
import argparse
import warnings

import numpy as np
import pandas as pd

import config
from src import backtest, data_loader, database, forecasting, metrics, optimizer, report, visualize as viz

warnings.filterwarnings("ignore")
short = lambda t: t.replace(".NS", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="use synthetic data")
    ap.add_argument("--refresh", action="store_true", help="ignore cached prices")
    args = ap.parse_args()
    TD = config.TRADING_DAYS

    # ---------- 1. DATA ----------
    print("[1/7] Loading data ...")
    prices, source = data_loader.load_prices(use_cache=not args.refresh, offline=args.offline)
    rets = data_loader.to_returns(prices)
    asset_rets, bench = rets[config.TICKERS], rets[config.BENCHMARK]
    print(f"      source: {source} | {prices.index[0].date()} -> {prices.index[-1].date()} | {len(rets)} daily returns")

    # ---------- 2. OPTIMISE ----------
    print("[2/7] Optimising (max Sharpe, long-only) ...")
    mu, cov = asset_rets.mean() * TD, asset_rets.cov() * TD
    w_opt = pd.Series(optimizer.max_sharpe(mu, cov), index=config.TICKERS)
    w_eq = pd.Series(1 / len(config.TICKERS), index=config.TICKERS)
    w_min = pd.Series(optimizer.min_variance(mu, cov), index=config.TICKERS)
    weights = {"Max Sharpe": w_opt, "Equal Weight": w_eq, "Min Variance": w_min}
    summaries = {}
    for name, w in weights.items():
        r_, v_ = optimizer.perf(w.values, mu.values, cov.values)
        summaries[name] = (r_, v_, (r_ - config.RISK_FREE) / v_)

    port = {"Max Sharpe": asset_rets @ w_opt, "Equal Weight": asset_rets @ w_eq, "Min Variance": asset_rets @ w_min}

    # ---------- 3. METRICS ----------
    print("[3/7] Computing risk metrics for assets and portfolios ...")
    asset_metrics = {t: metrics.full_metrics(asset_rets[t], bench) for t in config.TICKERS}
    portfolio_metrics = {name: metrics.full_metrics(r, bench) for name, r in port.items()}
    portfolio_metrics["Benchmark (Nifty 50)"] = metrics.full_metrics(bench, bench)
    # sanity check: portfolio beta must equal the weight-averaged asset betas
    b_check = sum(w_opt[t] * asset_metrics[t]["Beta (Portfolio)"] for t in config.TICKERS)
    assert abs(b_check - portfolio_metrics["Max Sharpe"]["Beta (Portfolio)"]) < 1e-6, "beta mismatch"
    corr = asset_rets.corr()
    rolling = pd.DataFrame({"portfolio": metrics.rolling_vol(port["Max Sharpe"]),
                            "benchmark": metrics.rolling_vol(bench)})

    # ---------- 4. BACKTEST ----------
    print("[4/7] Out-of-sample backtest ...")
    bt = backtest.run_backtest(asset_rets, bench)

    # ---------- 5. FORECAST ----------
    print("[5/7] Forecasting portfolio value (ARIMA / ETS / SMA / Monte Carlo) ...")
    value = (1 + port["Max Sharpe"]).cumprod() * config.INITIAL_VALUE
    fc = forecasting.forecast_portfolio(value)

    # ---------- 6. PLOTS ----------
    print("[6/7] Saving plots ...")
    opt = port["Max Sharpe"]
    var95, cvar95 = metrics.var_cvar(opt)
    viz.plot_normalized_prices(prices)
    viz.plot_correlation_heatmap(corr)
    viz.plot_asset_return_distributions(asset_rets)
    viz.plot_return_distribution_var(opt, var95, cvar95, "Max-Sharpe portfolio: daily return distribution")
    viz.plot_rolling_vol(rolling.dropna())
    viz.plot_drawdowns(opt, bench)
    viz.plot_risk_return(asset_rets, [("Max Sharpe", opt, viz.C_OPT, "*"), ("Equal Weight", port["Equal Weight"], viz.C_EQ, "s")], bench)
    viz.plot_asset_ratios(asset_metrics)
    viz.plot_beta_bars(asset_metrics, portfolio_metrics["Max Sharpe"]["Beta (Portfolio)"])
    cloud = optimizer.random_portfolios(mu, cov)
    frontier = optimizer.efficient_frontier(mu, cov)
    pts = {"Max Sharpe": (*summaries["Max Sharpe"][1::-1], "red", "*"),
           "Min Variance": (*summaries["Min Variance"][1::-1], "cyan", "P"),
           "Equal Weight": (*summaries["Equal Weight"][1::-1], "orange", "s")}
    viz.plot_efficient_frontier(cloud, frontier, pts)
    viz.plot_weights(w_opt)
    viz.plot_cumulative({"Max-Sharpe portfolio": opt, "Equal weight": port["Equal Weight"], "Nifty 50": bench},
                        "Growth of INR 1,00,000 (full sample, in-sample weights)", "performance", "01_cumulative_growth.png")
    viz.plot_cumulative(bt["series"], "Out-of-sample backtest (weights fitted on training period only)",
                        "backtest", "01_out_of_sample.png")
    for name, df in fc["forecasts"].items():
        if name == "Monte Carlo GBM":
            viz.plot_fan(value, df)
        else:
            viz.plot_forecast(value, df, name, config.FORECAST_HORIZON)
    viz.plot_model_comparison(value, fc["holdout"])
    viz.plot_return_projection(fc["milestones"])

    # ---------- 7. DATABASE + REPORT ----------
    print("[7/7] Writing database and report ...")
    conn = database.connect()
    run_id = database.create_run(conn, source, prices)
    database.save_all(conn, run_id, asset_metrics={short(t): m for t, m in asset_metrics.items()},
                      portfolio_metrics=portfolio_metrics, corr=corr.rename(index=short, columns=short),
                      weights={k: v.rename(index=short) for k, v in weights.items()}, summaries=summaries,
                      rolling=rolling, backtest_table=bt["table"], forecast_out=fc, plot_log=viz.PLOT_LOG)
    conn.close()
    md = report.build_report(source=source, prices=prices, weights=weights, summaries=summaries,
                             asset_metrics=asset_metrics, portfolio_metrics=portfolio_metrics,
                             corr=corr, backtest=bt, forecast_out=fc)
    config.REPORT_PATH.write_text(md, encoding="utf-8")

    # ---------- console summary ----------
    P = portfolio_metrics["Max Sharpe"]
    print("\n" + "=" * 62)
    print(" RESULTS")
    print("=" * 62)
    print("Optimal weights (max Sharpe):")
    for t, w in w_opt.sort_values(ascending=False).items():
        print(f"   {short(t):<10} {w:6.1%}")
    print(f"\nSharpe {P['Sharpe Ratio']:.2f} (Nifty {P['Sharpe Ratio (Benchmark)']:.2f}) | "
          f"Sortino {P['Sortino Ratio']:.2f} | Beta {P['Beta (Portfolio)']:.2f} | "
          f"MaxDD {P['Maximum Drawdown (Portfolio)']:.1%}")
    print(f"1-day VaR95 {P['1-Day VaR (95%)']:.2%} | CVaR95 {P['1-Day CVaR (95%)']:.2%}")
    print("\nBacktest (out of sample):\n", bt["table"].round(3))
    print("\nForecast milestones (ARIMA):\n", fc["milestones"].round(3).to_string(index=False))
    print(f"\nSaved: {config.DB_PATH.relative_to(config.ROOT)} | {config.REPORT_PATH.relative_to(config.ROOT)} "
          f"| {len(viz.PLOT_LOG)} plots in {config.PLOTS_DIR.relative_to(config.ROOT)}/")


if __name__ == "__main__":
    main()
