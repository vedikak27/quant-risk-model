"""
Central configuration. Change things HERE, not inside the code.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
PLOTS_DIR = OUTPUT_DIR / "plots"
DB_PATH = OUTPUT_DIR / "db" / "quant_risk.db"
REPORT_PATH = OUTPUT_DIR / "report.md"

# --- Universe: 5 large-cap Indian stocks from different sectors (diversification) ---
TICKERS = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ITC.NS"]
BENCHMARK = "^NSEI"          # Nifty 50 index
YEARS = 6                    # need >5 years of data for the 5Y CAGR

# --- Finance assumptions ---
RISK_FREE = 0.0              # annual, as the assignment says
TRADING_DAYS = 252
CONFIDENCE = 0.95            # VaR / CVaR level
ROLLING_WINDOW = 30          # rolling std window (trading days)
STRESS_QUANTILE = 0.05       # "stress day" = worst 5% benchmark days

# --- Optimizer ---
MAX_WEIGHT = 0.40            # concentration cap per stock (long-only, fully invested)

# --- Backtest ---
TRAIN_FRACTION = 0.70        # optimise on first 70%, test on last 30%

# --- Forecast ---
FORECAST_HORIZON = 90        # business days (30-day view is reported too)
HOLDOUT_DAYS = 30            # used to compare forecasting models
INITIAL_VALUE = 100_000      # starting portfolio value in INR
RANDOM_SEED = 42
