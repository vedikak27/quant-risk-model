"""
All charts. Each function saves a PNG into outputs/plots/<category>/ and logs it
so the database can record where every plot lives.
Folders: eda/ risk/ optimization/ performance/ backtest/ forecast/
"""
import matplotlib
matplotlib.use("Agg")                      # no GUI needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from src import metrics

try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    pass
plt.rcParams.update({"figure.dpi": 100, "axes.titleweight": "bold", "axes.titlesize": 12})

PLOT_LOG = []          # (category, filename, relative_path)
short = lambda t: t.replace(".NS", "").replace("^NSEI", "NIFTY50")
C_OPT, C_EQ, C_BM = "#1f77b4", "#ff7f0e", "#7f7f7f"


def _save(fig, category, name):
    folder = config.PLOTS_DIR / category
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    PLOT_LOG.append((category, name, str(path.relative_to(config.ROOT)).replace("\\", "/")))


# ---------------- EDA ----------------
def plot_normalized_prices(prices):
    fig, ax = plt.subplots(figsize=(10, 5))
    (prices / prices.iloc[0] * 100).rename(columns=short).plot(ax=ax, lw=1.4)
    ax.set(title="Price performance (rebased to 100)", ylabel="Index level", xlabel="")
    _save(fig, "eda", "01_normalized_prices.png")


def plot_correlation_heatmap(corr):
    c = corr.rename(index=short, columns=short)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(c, cmap="RdYlGn_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(c))); ax.set_xticklabels(c.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(c))); ax.set_yticklabels(c.index)
    for i in range(len(c)):
        for j in range(len(c)):
            ax.text(j, i, f"{c.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Pairwise correlation of daily returns")
    _save(fig, "eda", "02_correlation_heatmap.png")


def plot_asset_return_distributions(asset_rets):
    fig, axes = plt.subplots(1, len(asset_rets.columns), figsize=(14, 3), sharey=True)
    for ax, t in zip(axes, asset_rets.columns):
        ax.hist(asset_rets[t] * 100, bins=50, color=C_OPT, alpha=.8)
        ax.set_title(short(t)); ax.set_xlabel("Daily return (%)")
    _save(fig, "eda", "03_asset_return_distributions.png")


# ---------------- RISK ----------------
def plot_return_distribution_var(r, var95, cvar95, title):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(r * 100, bins=70, color=C_OPT, alpha=.75, density=True)
    ax.axvline(var95 * 100, color="red", ls="--", label=f"VaR 95% = {var95*100:.2f}%")
    ax.axvline(cvar95 * 100, color="darkred", ls=":", lw=2, label=f"CVaR 95% = {cvar95*100:.2f}%")
    ax.set(title=title, xlabel="Daily return (%)", ylabel="Density")
    ax.legend()
    _save(fig, "risk", "01_portfolio_var_cvar.png")


def plot_rolling_vol(rolling):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(rolling.index, rolling.portfolio * 100, color=C_OPT, label="Optimized portfolio")
    ax.plot(rolling.index, rolling.benchmark * 100, color=C_BM, label="Nifty 50")
    ax.set(title=f"Rolling {config.ROLLING_WINDOW}-day annualised volatility", ylabel="Volatility (%)")
    ax.legend()
    _save(fig, "risk", "02_rolling_volatility.png")


def plot_drawdowns(p, b):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    dp, db = metrics.drawdown_series(p) * 100, metrics.drawdown_series(b) * 100
    ax.fill_between(dp.index, dp, 0, color=C_OPT, alpha=.45, label=f"Portfolio (max {dp.min():.1f}%)")
    ax.plot(db.index, db, color=C_BM, lw=1.2, label=f"Nifty 50 (max {db.min():.1f}%)")
    ax.set(title="Drawdown (underwater) chart", ylabel="Drawdown (%)")
    ax.legend(loc="lower left")
    _save(fig, "risk", "03_drawdowns.png")


def plot_risk_return(asset_rets, portfolios, bench):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for t in asset_rets.columns:
        r = asset_rets[t]
        ax.scatter(metrics.ann_vol(r) * 100, r.mean() * 252 * 100, s=70)
        ax.annotate(short(t), (metrics.ann_vol(r) * 100, r.mean() * 252 * 100), xytext=(5, 5),
                    textcoords="offset points")
    for name, r, c, m in portfolios:
        ax.scatter(metrics.ann_vol(r) * 100, r.mean() * 252 * 100, s=160, c=c, marker=m, label=name, zorder=5)
    ax.scatter(metrics.ann_vol(bench) * 100, bench.mean() * 252 * 100, s=120, c=C_BM, marker="D", label="Nifty 50")
    ax.set(title="Risk vs return (annualised)", xlabel="Volatility (%)", ylabel="Mean return (%)")
    ax.legend()
    _save(fig, "risk", "04_risk_return_scatter.png")


def plot_asset_ratios(asset_metrics):
    df = pd.DataFrame({short(t): {"Sharpe": m["Sharpe Ratio"], "Sortino": m["Sortino Ratio"]}
                       for t, m in asset_metrics.items()}).T
    fig, ax = plt.subplots(figsize=(8, 4.5))
    df.plot.bar(ax=ax, rot=0, color=[C_OPT, C_EQ])
    ax.set(title="Risk-adjusted performance by asset", ylabel="Ratio")
    _save(fig, "risk", "05_asset_sharpe_sortino.png")


def plot_beta_bars(asset_metrics, port_beta):
    labels = [short(t) for t in asset_metrics] + ["Optimized"]
    vals = [m["Beta (Portfolio)"] for m in asset_metrics.values()] + [port_beta]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(labels, vals, color=[C_OPT] * len(asset_metrics) + [C_EQ])
    ax.axhline(1, color="k", ls="--", lw=1)
    ax.set(title="Beta vs Nifty 50 (1.0 = moves with the market)", ylabel="Beta")
    _save(fig, "risk", "06_beta_by_asset.png")


# ---------------- OPTIMIZATION ----------------
def plot_efficient_frontier(cloud, frontier, points):
    vols, rets, sharpes = cloud
    fig, ax = plt.subplots(figsize=(9, 6))
    sc = ax.scatter(vols * 100, rets * 100, c=sharpes, cmap="viridis", s=5, alpha=.6)
    fig.colorbar(sc, label="Sharpe ratio")
    ax.plot(frontier[0] * 100, frontier[1] * 100, "r-", lw=2, label="Efficient frontier")
    for name, (v, r, c, m) in points.items():
        ax.scatter(v * 100, r * 100, s=220, c=c, marker=m, edgecolor="k", zorder=5, label=name)
    ax.set(title=f"Efficient frontier (long-only, max {config.MAX_WEIGHT:.0%} per stock)",
           xlabel="Volatility (% p.a.)", ylabel="Expected return (% p.a.)")
    ax.legend()
    _save(fig, "optimization", "01_efficient_frontier.png")


def plot_weights(weights):
    w = weights[weights > 1e-4]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar([short(t) for t in weights.index], weights.values * 100, color=C_OPT)
    axes[0].set(title="Max-Sharpe weights", ylabel="Weight (%)")
    for i, v in enumerate(weights.values):
        axes[0].text(i, v * 100 + .5, f"{v*100:.1f}%", ha="center")
    axes[1].pie(w.values, labels=[short(t) for t in w.index], autopct="%1.1f%%", startangle=90)
    axes[1].set_title("Allocation")
    _save(fig, "optimization", "02_optimal_weights.png")


# ---------------- PERFORMANCE / BACKTEST ----------------
def plot_cumulative(series, title, category, name, split=None):
    fig, ax = plt.subplots(figsize=(10, 5))
    cols = [C_OPT, C_EQ, C_BM]
    for (label, r), c in zip(series.items(), cols):
        ax.plot(r.index, (1 + r).cumprod() * config.INITIAL_VALUE, label=label, color=c, lw=1.6)
    if split is not None:
        ax.axvline(split, color="k", ls="--", lw=1)
    ax.set(title=title, ylabel="Portfolio value (INR)")
    ax.legend()
    _save(fig, category, name)


# ---------------- FORECAST ----------------
def plot_forecast(value, fc, model, horizon):
    hist = value.iloc[-252:]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(hist.index, hist, color=C_OPT, label="History (last 1Y)")
    ax.plot(fc.index, fc.forecast, color="crimson", lw=2, label=f"{model} forecast")
    ax.fill_between(fc.index, fc.lower_95, fc.upper_95, color="crimson", alpha=.2, label="95% confidence interval")
    ax.set(title=f"Optimized portfolio value - {horizon}-day projection ({model})", ylabel="Value (INR)")
    ax.legend(loc="upper left")
    _save(fig, "forecast", f"01_forecast_{model.split('(')[0].strip().replace(' ', '_').lower()}_{horizon}d.png")


def plot_model_comparison(value, holdout):
    fig, ax = plt.subplots(figsize=(11, 5))
    hist = value.iloc[-(config.HOLDOUT_DAYS + 90):]
    ax.plot(hist.index, hist, color="k", lw=2, label="Actual")
    for (name, (m, lo, hi)), c in zip(holdout["preds"].items(), ["crimson", "green", "purple", "orange"]):
        ax.plot(holdout["index"], m, color=c, ls="--", label=name)
    ax.axvline(holdout["index"][0], color="grey", ls=":")
    ax.set(title=f"Model back-test: last {config.HOLDOUT_DAYS} days held out", ylabel="Value (INR)")
    ax.legend()
    _save(fig, "forecast", "02_model_holdout_comparison.png")


def plot_fan(value, fc):
    hist = value.iloc[-252:]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(hist.index, hist, color=C_OPT, label="History")
    ax.plot(fc.index, fc.forecast, color="green", lw=2, label="Monte Carlo median")
    ax.fill_between(fc.index, fc.lower_95, fc.upper_95, color="green", alpha=.2, label="2.5-97.5 percentile")
    ax.set(title="Monte Carlo GBM fan chart (5,000 simulated paths)", ylabel="Value (INR)")
    ax.legend(loc="upper left")
    _save(fig, "forecast", "03_monte_carlo_fan.png")


def plot_return_projection(milestones):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = [f"{h}d" for h in milestones.horizon_days]
    ax.bar(x, milestones.expected_return * 100, color=C_OPT, alpha=.8,
           yerr=[(milestones.expected_return - milestones.lower_return) * 100,
                 (milestones.upper_return - milestones.expected_return) * 100], capsize=8)
    ax.axhline(0, color="k", lw=1)
    ax.set(title="Projected cumulative return (ARIMA, 95% CI)", ylabel="Return (%)")
    _save(fig, "forecast", "04_projected_returns.png")
