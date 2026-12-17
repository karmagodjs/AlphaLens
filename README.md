# AlphaLens — ML-Based Quantitative Trading Research

AlphaLens is a quantitative research platform that explores machine learning-based stock direction prediction, quantitative feature engineering, walk-forward backtesting, and portfolio risk analysis.

The project uses historical data from **RELIANCE.NS** to investigate whether ML models can generate useful directional signals compared with simple trading baselines.

> **Research disclaimer:** AlphaLens is an experimental research project, not a production trading system. Its current results do not establish a reliable predictive edge.

## Key Features

- Historical stock market data collection and daily updates.
- Quantitative feature engineering.
- Logistic Regression, Random Forest and XGBoost models.
- Chronological model evaluation.
- Walk-forward backtesting.
- Transaction-cost-aware strategy simulation.
- Comparison against Buy & Hold, Previous Day Direction and Always Cash.
- Risk analytics including Sharpe ratio, volatility and maximum drawdown.
- Interactive Streamlit research dashboard.
- Latest prediction reporting and CSV exports.

## Technology Stack

- **Language:** Python
- **Data:** Pandas, NumPy, yfinance
- **Machine Learning:** Scikit-learn, XGBoost
- **Visualization:** Matplotlib, Plotly
- **Dashboard:** Streamlit
- **Model Persistence:** Joblib

## Project Architecture

```text
AlphaLens/
│
├── data/
│   └── processed/
│
├── models/
│
├── reports/
│
├── src/
│   ├── update_data.py
│   ├── feature_engineering.py
│   ├── prepare_dataset.py
│   ├── model_training.py
│   ├── backtesting.py
│   ├── daily_prediction.py
│   ├── threshold_analysis.py
│   ├── baseline_analysis.py
│   ├── strategy_baselines.py
│   ├── final_strategy_comparison.py
│   └── equity_curve.py
│
├── app.py
├── requirements.txt
└── README.md
```

## Methodology

### 1. Data Collection

Historical daily OHLCV data is collected for RELIANCE.NS using Yahoo Finance.

### 2. Feature Engineering

The research pipeline calculates:

- Daily and multi-day returns
- Momentum indicators
- RSI
- MACD and signal line
- Rolling volatility
- Volume change and volume ratio
- High-low range
- Close-open return

### 3. Prediction Target

The target is based on the next-session-open to following-session-open return.

A signal generated after the close of session T assumes entry at the next session's open and exit at the subsequent session's open.

### 4. Machine Learning

Three classification models are evaluated:

- Logistic Regression
- Random Forest
- XGBoost

Chronological training, validation and test splits are used.

### 5. Walk-Forward Backtesting

The backtesting process evaluates predictions over successive historical periods and periodically retrains the model.

The strategy uses a probability threshold and simulates long-or-cash exposure.

### 6. Transaction Costs

The backtest assumes a 0.10% one-way transaction cost for each position change.

Slippage, market impact, taxes and liquidity constraints are not fully modeled.

## Historical Strategy Results

Results from the current walk-forward evaluation:

| Strategy | Total Return | Sharpe Ratio | Maximum Drawdown |
|---|---:|---:|---:|
| AlphaLens | -15.37% | -1.03 | -16.56% |
| Buy & Hold | -14.87% | -0.37 | -26.91% |
| Previous Day Direction | -37.43% | -2.07 | -39.66% |
| Always Cash | 0.00% | 0.00 | 0.00% |

### Interpretation

AlphaLens achieved lower historical volatility and maximum drawdown than Buy & Hold in the evaluated period.

However, it underperformed Buy & Hold in total return and Sharpe ratio. The current experiment does not demonstrate positive alpha or a reliable predictive advantage.

## Installation

The project dependencies are listed in `requirements.txt`.

## Dashboard

AlphaLens provides an interactive Streamlit dashboard featuring:

- Latest stock prediction and probability.
- Walk-forward equity curve.
- ML model performance comparison.
- Historical prediction signals.
- Strategy comparison.
- Risk and drawdown analytics.
- XGBoost feature importance.
- Downloadable research reports.

## Research Limitations

- The current experiment focuses on one stock.
- Historical predictive performance is weak.
- Results depend on the selected historical period and modeling assumptions.
- Transaction costs are simplified.
- Slippage and market impact are not fully simulated.
- Historical backtest results do not guarantee future performance.
- The system has not been validated for live trading.

## Future Improvements

- Expand evaluation across multiple stocks and market regimes.
- Introduce stronger statistical baselines.
- Evaluate probability calibration.
- Perform robustness and sensitivity analysis.
- Add slippage and liquidity-aware execution assumptions.
- Investigate regime detection and portfolio-level risk management.

## Author

**Dhruv Kumar**

GitHub: [@karmagodjs](https://github.com/karmagodjs)

Portfolio: [dhruvkumar.in](https://dhruvkumar-dev.vercel.app/)

---

*AlphaLens is an independent quantitative research and machine learning project developed for experimentation and educational purposes.*
