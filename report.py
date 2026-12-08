"""Auto-generates outputs/report.md with numbers + plain-English interpretation."""
from datetime import date

import numpy as np
import pandas as pd

import config
from src import metrics

short = lambda t: t.replace(".NS", "")


def _table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |",
             "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [str(v) for v in row]) + " |")
    return "\n".join(lines)


def build_report(*, source, prices, weights, summaries, asset_metrics, portfolio_metrics,
                 corr, backtest, forecast_out):
    P, B = portfolio_metrics["Max Sharpe"], portfolio_metrics["Benchmark (Nifty 50)"]
    E = portfolio_metrics["Equal Weight"]
    f = metrics.fmt
    w = weights["Max Sharpe"].sort_values(ascending=False)
    off = corr.where(~np.eye(len(corr), dtype=bool))
    pair = off.stack().idxmax(), off.stack().max()
    low = off.stack().idxmin(), off.stack().min()

    # --- interpretation helpers ---
    beta = P["Beta (Portfolio)"]
    beta_txt = ("more aggressive than the market" if beta > 1.05 else
                "defensive relative to the market" if beta < 0.95 else "roughly market-like")
    sharpe_txt = "beats" if P["Sharpe Ratio"] > B["Sharpe Ratio"] else "does not beat"
    kurt = P["Kurtosis"]
    tail_txt = ("fat tails (extreme days are more frequent than a normal distribution implies), so VaR "
                "likely understates crash risk" if kurt > 1 else "tails close to normal")

    out = []
    out.append(f"# Quant Risk & Portfolio Optimisation - Summary Report\n")
    out.append(f"*Generated {date.today()}  |  Data source: **{source}**  |  "
               f"{prices.index[0].date()} to {prices.index[-1].date()} ({len(prices)} trading days)*\n")
    if "SYNTHETIC" in source:
        out.append("> **WARNING: this run used SYNTHETIC data (no internet / Yahoo unavailable). "
                   "Numbers are for demonstration only. Re-run with internet access for real Indian market results.**\n")

    out.append("## 1. Approach\n")
    out.append(f"- Universe: {', '.join(short(t) for t in config.TICKERS)}; benchmark Nifty 50 (^NSEI); risk-free = {config.RISK_FREE:.0%}.\n"
               "- Daily adjusted closes -> simple daily returns; 252-day annualisation.\n"
               f"- Max-Sharpe mean-variance optimisation (SLSQP), long-only, fully invested, **max {config.MAX_WEIGHT:.0%} per stock** "
               "to avoid corner solutions caused by noisy expected-return estimates.\n"
               "- 40+ risk metrics computed for every asset and for the portfolios; stored in SQLite; charts saved by category.\n")

    out.append("## 2. Optimal weights (Max Sharpe)\n")
    out.append("| Stock | Weight |\n|---|---|\n" + "\n".join(f"| {short(t)} | {v:.1%} |" for t, v in w.items()) + "\n")
    s = summaries["Max Sharpe"]
    out.append(f"Expected return **{s[0]:.1%}** p.a., volatility **{s[1]:.1%}**, in-sample Sharpe **{s[2]:.2f}**.\n")

    out.append("## 3. Portfolio risk dashboard\n")
    keys = ["Sharpe Ratio", "Sortino Ratio", "Information Ratio", "Maximum Drawdown (Portfolio)",
            "Standard Deviation (Portfolio)", "Tracking Error", "Beta (Portfolio)", "R-squared",
            "Jensen's Alpha (Daily)", "1-Day VaR (95%)", "1-Day CVaR (95%)", "Annualized VaR (95%, approx)",
            "Annualized CVaR (95%, approx)", "Skewness", "Kurtosis", "1Y CAGR", "3Y CAGR", "5Y CAGR"]
    bench_map = {"Sharpe Ratio": "Sharpe Ratio (Benchmark)", "Sortino Ratio": "Sortino Ratio (Benchmark)",
                 "Maximum Drawdown (Portfolio)": "Maximum Drawdown (Benchmark)",
                 "Standard Deviation (Portfolio)": "Standard Deviation (Benchmark)",
                 "1Y CAGR": "Benchmark 1Y CAGR", "3Y CAGR": "Benchmark 3Y CAGR", "5Y CAGR": "Benchmark 5Y CAGR"}
    rows = {}
    for k in keys:
        rows[k] = {"Max-Sharpe portfolio": f(k, P[k]), "Equal weight": f(k, E[k]),
                   "Nifty 50": f(k, B[bench_map[k]]) if k in bench_map else f(k, B[k])}
    df = pd.DataFrame(rows).T
    df.index.name = "Metric"
    out.append(_table(df) + "\n")

    out.append("### Interpretation\n")
    out.append(
        f"- **Risk-adjusted return:** Sharpe {P['Sharpe Ratio']:.2f} vs Nifty {B['Sharpe Ratio (Benchmark)']:.2f} - the portfolio "
        f"{sharpe_txt} the index on a return-per-unit-of-risk basis (in-sample; see backtest for the honest test).\n"
        f"- **Downside:** Sortino {P['Sortino Ratio']:.2f} penalises only losing days; a Sortino above Sharpe means upside volatility dominates. "
        f"Max drawdown {f('m', P['Maximum Drawdown (Portfolio)'])} vs {f('m', P['Maximum Drawdown (Benchmark)'])} for Nifty.\n"
        f"- **Market sensitivity:** beta {beta:.2f} -> {beta_txt}; R-squared {P['R-squared']:.2f} means {P['R-squared']:.0%} of daily variance is explained by the market, "
        f"the rest is stock-specific risk.\n"
        f"- **Alpha / tracking:** daily Jensen's alpha {P["Jensen's Alpha (Daily)"]*100:.4f}%; tracking error {f('t', P['Tracking Error'])}; "
        f"information ratio {P['Information Ratio']:.2f}.\n"
        f"- **Tail risk:** on 95% of days the portfolio should not lose more than {f('v', -P['1-Day VaR (95%)'])}; when it does, "
        f"the average loss (CVaR) is {f('c', -P['1-Day CVaR (95%)'])}. Excess kurtosis {kurt:.2f} indicates {tail_txt}.\n"
        f"- **Diversification:** most correlated pair {short(pair[0][0])}/{short(pair[0][1])} ({pair[1]:.2f}); "
        f"least correlated {short(low[0][0])}/{short(low[0][1])} ({low[1]:.2f}). Lower correlation lets the optimiser cut portfolio volatility below the weighted average of the stocks.\n")

    out.append("## 4. Out-of-sample backtest (train 70% / test 30%)\n")
    bt = backtest["table"].copy()
    bt = bt.apply(lambda c: c.map(lambda v: f"{v:.2f}" if c.name == "Sharpe Ratio" else f"{v:.1%}"))
    bt.index.name = "Strategy"
    out.append(f"Weights fitted on data up to {backtest['train_end'].date()}, tested {backtest['test_start'].date()} -> {backtest['test_end'].date()}.\n\n")
    out.append(_table(bt) + "\n")
    out.append("> Mean-variance weights are sensitive to noisy return estimates; the optimised portfolio will not always beat 1/N out of sample. "
               "That is a well-known property (estimation error), and the reason for the per-stock cap.\n")

    out.append("## 5. Time-series projection (portfolio value)\n")
    m = forecast_out["milestones"]
    out.append(f"Starting value INR {forecast_out['last_value']:,.0f}. Primary model: ARIMA(1,1,1) with drift on log-value.\n")
    mt = pd.DataFrame({"Horizon": [f"{h} days" for h in m.horizon_days],
                       "Expected value (INR)": [f"{v:,.0f}" for v in m.expected_value],
                       "95% CI (INR)": [f"{a:,.0f} - {b:,.0f}" for a, b in zip(m.lower_95, m.upper_95)],
                       "Expected return": [f"{v:.1%}" for v in m.expected_return],
                       "95% CI return": [f"{a:.1%} to {b:.1%}" for a, b in zip(m.lower_return, m.upper_return)]}).set_index("Horizon")
    out.append(_table(mt) + "\n")
    ev = forecast_out["evaluation"].copy()
    ev = pd.DataFrame({"RMSE (INR)": ev.rmse.map("{:,.0f}".format), "MAPE": ev.mape.map("{:.2%}".format),
                       "CI coverage": ev.ci_coverage.map("{:.0%}".format)})
    ev.index.name = "Model (30-day hold-out)"
    out.append(_table(ev) + "\n")
    out.append("> **Caveat:** price series are close to a random walk, so ARIMA/ETS mostly extrapolate recent drift; the *width* of the confidence band "
                "(growing with the square-root of time) is more informative than the central line.\n")

    out.append("## 6. Limitations\n"
               "- Historical returns do not guarantee future results; expected returns are the weakest input to Markowitz.\n"
               "- Historical VaR assumes the future looks like the sample; no transaction costs, taxes or slippage in the backtest.\n"
               "- Weights assumed rebalanced daily to constants in the backtest (simplification).\n")
    return "\n".join(out)
