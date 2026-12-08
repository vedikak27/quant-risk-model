# 📈 Quant Risk & Portfolio Optimisation

A comprehensive quantitative finance project that performs risk analytics, portfolio optimization, backtesting, and time-series forecasting on Indian equity markets.

This project analyzes five Indian large-cap stocks (RELIANCE, TCS, HDFCBANK, INFY, and ITC) against the Nifty 50 benchmark to identify an optimal risk-adjusted portfolio using Modern Portfolio Theory and quantitative risk management techniques.

## 🚀 Project Overview

The objective of this project is to:

- Analyze historical stock performance.
- Measure portfolio and individual asset risk.
- Construct an optimal portfolio using Mean-Variance Optimization.
- Compare performance against the Nifty 50 benchmark.
- Evaluate out-of-sample portfolio robustness.
- Forecast future portfolio value using statistical time-series models.
- Store all results in a queryable SQLite database.

## 📊 Key Features

### Market Data Analysis
- Historical equity data processing
- Return and volatility analysis
- Correlation analysis
- Benchmark comparison with Nifty 50

### Risk Analytics
- Sharpe Ratio
- Sortino Ratio
- Maximum Drawdown
- Beta
- Jensen's Alpha
- R-Squared
- Tracking Error
- Information Ratio
- Value at Risk (VaR)
- Conditional Value at Risk (CVaR)
- Skewness & Kurtosis

### Portfolio Optimization
- Mean-Variance Optimization
- Maximum Sharpe Ratio Portfolio
- Minimum Variance Portfolio
- Long-only constraints
- Maximum 40% allocation per stock
- Efficient Frontier Generation

### Backtesting
- Train/Test Split Evaluation
- Out-of-Sample Performance Testing
- Benchmark Comparison
- Risk-Adjusted Performance Measurement

### Time-Series Forecasting
- ARIMA Forecasting
- Holt Exponential Smoothing (ETS)
- Moving Average Models
- Monte Carlo Simulation (GBM)
- Confidence Interval Analysis

## 🛠️ Technology Stack

- Python
- Pandas
- NumPy
- SciPy
- Statsmodels
- Matplotlib
- SQLite
- yFinance

## 📂 Project Structure

```text
quant-risk-analysis/
│
├── src/
│   ├── data_loader.py
│   ├── optimizer.py
│   ├── metrics.py
│   ├── backtest.py
│   ├── forecasting.py
│   ├── visualize.py
│   └── database.py
│
├── outputs/
│   ├── charts/
│   ├── reports/
│   └── db/
│
├── data/
├── requirements.txt
├── main.py
├── query_db.py
└── README.md
```

## 📈 Methodology

### 1. Data Collection
Historical price data is collected and cleaned for selected Indian equities and benchmark index.

### 2. Risk Analysis
Multiple portfolio and asset-level risk metrics are calculated to evaluate return distribution, volatility, downside risk, and market exposure.

### 3. Portfolio Optimization
The optimizer maximizes the Sharpe Ratio under practical investment constraints while ensuring diversification.

### 4. Backtesting
Portfolio weights are trained on historical data and tested on unseen periods to evaluate real-world robustness.

### 5. Forecasting
Future portfolio values are projected using statistical and probabilistic forecasting models.

## 📉 Example Results

### Optimal Portfolio Allocation

- RELIANCE: 40%
- ITC: 40%
- HDFCBANK: 20%
- INFY: 0%
- TCS: 0%

### Portfolio Performance

- Expected Return: 18.1% p.a.
- Volatility: 18.4%
- Sharpe Ratio: 0.98
- Beta: 0.97
- Maximum Drawdown: -17.18%
- 95% VaR: -1.82%
- 95% CVaR: -2.45%

### Out-of-Sample Results

The optimized portfolio achieved a Sharpe Ratio of 0.30 compared to:

- Equal Weight Portfolio: -0.53
- Nifty 50 Benchmark: -0.66

demonstrating improved risk-adjusted performance on unseen data.

## 📷 Sample Analysis

The project generates:

- Correlation Heatmaps
- Efficient Frontier Visualizations
- Portfolio Allocation Charts
- Rolling Volatility Analysis
- Drawdown Charts
- Return Distribution Analysis
- Forecasting and Monte Carlo Simulation Charts

For example, the report includes correlation analysis and optimized portfolio visualizations.

## 💾 Database Storage

Results are automatically stored in SQLite, including
