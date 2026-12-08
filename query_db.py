"""Quick look inside the SQLite database:  python query_db.py"""
import sqlite3
import pandas as pd
import config

pd.set_option("display.width", 160, "display.max_columns", 20, "display.max_rows", 60)
conn = sqlite3.connect(config.DB_PATH)
run_id = conn.execute("SELECT MAX(run_id) FROM runs").fetchone()[0]
print(f"\n=== Latest run_id = {run_id} ===")
print(pd.read_sql("SELECT * FROM runs WHERE run_id=?", conn, params=(run_id,)).T)

print("\n=== Optimal weights (max Sharpe) ===")
print(pd.read_sql("SELECT ticker, ROUND(weight,4) AS weight FROM optimization_weights "
                  "WHERE run_id=? AND strategy='Max Sharpe' ORDER BY weight DESC", conn, params=(run_id,)))

print("\n=== Key portfolio metrics (pivoted) ===")
df = pd.read_sql("SELECT portfolio, metric, value FROM portfolio_metrics WHERE run_id=? AND metric IN "
                 "('Sharpe Ratio','Sortino Ratio','Maximum Drawdown (Portfolio)','Beta (Portfolio)',"
                 "'1-Day VaR (95%)','1-Day CVaR (95%)')", conn, params=(run_id,))
print(df.pivot(index="metric", columns="portfolio", values="value").round(4))

print("\n=== Forecast evaluation (30-day hold-out) ===")
print(pd.read_sql("SELECT model, ROUND(rmse,0) rmse, ROUND(mape*100,2) mape_pct, ROUND(ci_coverage,2) ci_cov "
                  "FROM forecast_evaluation WHERE run_id=?", conn, params=(run_id,)))

print("\n=== Example SQL: assets ranked by Sharpe ===")
print(pd.read_sql("SELECT ticker, ROUND(value,3) sharpe FROM asset_metrics "
                  "WHERE run_id=? AND metric='Sharpe Ratio' ORDER BY value DESC", conn, params=(run_id,)))
conn.close()
