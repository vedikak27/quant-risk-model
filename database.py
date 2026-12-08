"""
SQLite storage layer. Every run gets a run_id so you can compare runs over time.
Tables: runs, asset_metrics, portfolio_metrics, correlations, optimization_weights,
optimization_summary, rolling_volatility, backtest_results, forecasts,
forecast_evaluation, plots.
"""
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(
    run_id INTEGER PRIMARY KEY AUTOINCREMENT, run_timestamp TEXT, data_source TEXT,
    start_date TEXT, end_date TEXT, n_observations INTEGER, tickers TEXT,
    benchmark TEXT, risk_free_rate REAL);
CREATE TABLE IF NOT EXISTS asset_metrics(
    run_id INTEGER, ticker TEXT, metric TEXT, value REAL);
CREATE TABLE IF NOT EXISTS portfolio_metrics(
    run_id INTEGER, portfolio TEXT, metric TEXT, value REAL);
CREATE TABLE IF NOT EXISTS correlations(
    run_id INTEGER, asset_a TEXT, asset_b TEXT, correlation REAL);
CREATE TABLE IF NOT EXISTS optimization_weights(
    run_id INTEGER, strategy TEXT, ticker TEXT, weight REAL);
CREATE TABLE IF NOT EXISTS optimization_summary(
    run_id INTEGER, strategy TEXT, expected_return REAL, volatility REAL, sharpe REAL);
CREATE TABLE IF NOT EXISTS rolling_volatility(
    run_id INTEGER, date TEXT, portfolio_vol REAL, benchmark_vol REAL);
CREATE TABLE IF NOT EXISTS backtest_results(
    run_id INTEGER, strategy TEXT, metric TEXT, value REAL);
CREATE TABLE IF NOT EXISTS forecasts(
    run_id INTEGER, model TEXT, forecast_date TEXT, horizon_step INTEGER,
    forecast_value REAL, lower_95 REAL, upper_95 REAL);
CREATE TABLE IF NOT EXISTS forecast_evaluation(
    run_id INTEGER, model TEXT, rmse REAL, mape REAL, ci_coverage REAL);
CREATE TABLE IF NOT EXISTS plots(
    run_id INTEGER, category TEXT, filename TEXT, path TEXT);
"""


def connect():
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH)
    conn.executescript(SCHEMA)
    return conn


def _clean(v):
    """numpy -> python, NaN -> None so SQLite stores NULL."""
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    return v


def _insert(conn, table, rows):
    if not rows:
        return
    n = len(rows[0])
    conn.executemany(f"INSERT INTO {table} VALUES ({','.join('?' * n)})",
                     [tuple(_clean(v) for v in r) for r in rows])


def create_run(conn, source, prices):
    cur = conn.execute(
        "INSERT INTO runs(run_timestamp,data_source,start_date,end_date,n_observations,"
        "tickers,benchmark,risk_free_rate) VALUES (?,?,?,?,?,?,?,?)",
        (datetime.now().isoformat(timespec="seconds"), source, str(prices.index[0].date()),
         str(prices.index[-1].date()), len(prices), ",".join(config.TICKERS),
         config.BENCHMARK, config.RISK_FREE))
    return cur.lastrowid


def save_all(conn, run_id, *, asset_metrics, portfolio_metrics, corr, weights, summaries,
             rolling, backtest_table, forecast_out, plot_log):
    _insert(conn, "asset_metrics",
            [(run_id, t, k, v) for t, d in asset_metrics.items() for k, v in d.items()])
    _insert(conn, "portfolio_metrics",
            [(run_id, p, k, v) for p, d in portfolio_metrics.items() for k, v in d.items()])
    _insert(conn, "correlations",
            [(run_id, a, b, corr.loc[a, b]) for a in corr.index for b in corr.columns])
    _insert(conn, "optimization_weights",
            [(run_id, s, t, w) for s, ws in weights.items() for t, w in ws.items()])
    _insert(conn, "optimization_summary",
            [(run_id, s, *vals) for s, vals in summaries.items()])
    _insert(conn, "rolling_volatility",
            [(run_id, str(d.date()), r.portfolio, r.benchmark) for d, r in rolling.dropna().iterrows()])
    _insert(conn, "backtest_results",
            [(run_id, s, m, v) for s, row in backtest_table.iterrows() for m, v in row.items()])
    rows = []
    for model, df in forecast_out["forecasts"].items():
        for step, (d, r) in enumerate(df.iterrows(), 1):
            rows.append((run_id, model, str(d.date()), step, r.forecast, r.lower_95, r.upper_95))
    _insert(conn, "forecasts", rows)
    _insert(conn, "forecast_evaluation",
            [(run_id, m, r.rmse, r.mape, r.ci_coverage) for m, r in forecast_out["evaluation"].iterrows()])
    _insert(conn, "plots", [(run_id, c, f, p) for c, f, p in plot_log])
    conn.commit()
