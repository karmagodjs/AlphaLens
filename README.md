# AlphaLens — ML-Based Quantitative Trading Research

AlphaLens is an experimental quantitative research platform that explores machine learning-based stock direction prediction, quantitative feature engineering, walk-forward backtesting, and portfolio risk analysis.

The project uses historical market data from **RELIANCE.NS** to investigate whether machine learning models can generate useful directional signals compared with simple trading baselines.

**Research Disclaimer:** AlphaLens is an experimental research project, not a production trading system. Its current results do not establish a reliable predictive edge or demonstrate profitability.

## Key Features

- Historical stock market data collection and automated daily updates.
- Quantitative feature engineering using technical and statistical indicators.
- Logistic Regression, Random Forest, and XGBoost model evaluation.
- Chronological training, validation, and test splits.
- Walk-forward backtesting with periodic model retraining.
- Transaction-cost-aware strategy simulation.
- Comparison against Buy & Hold, Previous Day Direction, and Always Cash baselines.
- Portfolio risk analytics, including Sharpe ratio, volatility, and maximum drawdown.
- Interactive Streamlit research dashboard.
- Latest prediction reporting and downloadable CSV reports.
- GitHub Actions workflow for scheduled data updates and predictions.

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Data Processing | Pandas, NumPy |
| Market Data | yfinance |
| Machine Learning | Scikit-learn, XGBoost |
| Visualization | Matplotlib, Plotly |
| Dashboard | Streamlit |
| Model Persistence | Joblib |
| Automation | GitHub Actions |

## Project Architecture

```text
AlphaLens/
│
├── data/
│   └── processed/
│
├── models/
│   └── production_model.joblib
│
├── reports/
│   ├── latest_prediction.csv
│   ├── backtest_results.csv
│   ├── backtest_comparison.csv
│   ├── portfolio_daily_returns.csv
│   ├── validation_model_comparison.csv
│   ├── final_test_metrics.csv
│   └── model_metadata.json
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
├── .github/
│   └── workflows/
│       └── daily_update.yml
│
├── app.py
├── requirements.txt
└── README.md
```

## Methodology

### 1. Data Collection

Historical daily OHLCV data is collected for RELIANCE.NS using Yahoo Finance.

### 2. Feature Engineering

The research pipeline calculates 22 input features, including:

- Daily, 5-day, and 10-day returns.
- Momentum indicators.
- RSI (14).
- MACD, signal line, and histogram.
- Rolling volatility.
- Volume change and volume ratio.
- High-low range.
- Close-open return.

### 3. Prediction Target

The target is based on the return between the next session's open and the following session's open.

A signal generated after the close of session T assumes entry at the next session's open and exit at the subsequent session's open.

### 4. Model Training and Evaluation

Three classification models are evaluated:

- Logistic Regression
- Random Forest
- XGBoost

The dataset is divided chronologically into training, validation, and test sets, with a two-row purge gap between splits.

The model with the highest validation ROC-AUC is selected. The selected model architecture is subsequently refitted on all available labeled data for production predictions.

**Selected Model:** Logistic Regression

#### Validation Results

| Model | Validation ROC-AUC |
|---|---:|
| Logistic Regression | 0.5367 |
| Random Forest | 0.4882 |
| XGBoost | 0.4975 |

#### Final Test Results

| Metric | Score |
|---|---:|
| Accuracy | 56.04% |
| Precision | 52.17% |
| Recall | 29.27% |
| F1 Score | 0.3750 |
| ROC-AUC | 0.5287 |

The results indicate weak predictive performance and do not establish a dependable trading signal.

### 5. Walk-Forward Backtesting

The backtesting framework evaluates predictions over successive historical periods and periodically retrains the Logistic Regression model.

The strategy uses a probability threshold of 0.55 and simulates long-or-cash exposure.

### 6. Transaction Costs

The backtest assumes a 0.10% one-way transaction cost for each position change.

Slippage, market impact, taxes, and liquidity constraints are not fully modeled.

## Historical Strategy Results

Current walk-forward evaluation period: **June 26, 2025 – December 17, 2026**

| Strategy | Total Return | Sharpe Ratio | Maximum Drawdown |
|---|---:|---:|---:|
| AlphaLens | -1.51% | -0.11 | -6.49% |
| Buy & Hold | -14.96% | -0.37 | -26.91% |
| Previous Day Direction | -46.46% | -2.77 | -47.17% |
| Always Cash | 0.00% | — | 0.00% |

### Interpretation

In this historical sample, AlphaLens experienced lower volatility and maximum drawdown than the benchmark strategies.

However, its total return and Sharpe ratio were negative. These results do not establish positive alpha, a reliable predictive advantage, or future profitability.

**Backtesting caveat:** The model-selection validation period overlaps the walk-forward evaluation period. Consequently, the backtest is exploratory and should not be interpreted as a fully independent out-of-sample evaluation.

## Installation and Usage

Clone the repository:

```bash
git clone https://github.com/karmagodjs/AlphaLens.git
cd AlphaLens
```

Install dependencies:

```bash
pip install -r requirements.txt
```
## Live Dashboard

Explore the deployed AlphaLens research dashboard:

**[Open AlphaLens Dashboard](https://alphalens-ml-quantitative.streamlit.app/)**

Dashboard features include:

- Latest stock prediction and probability.
- Historical prediction signals.
- Walk-forward equity curve.
- Model validation comparison.
- Strategy performance comparison.
- Risk and drawdown analytics.
- Logistic Regression coefficient-based feature analysis.
- Downloadable research reports.

## Automated Updates

AlphaLens uses GitHub Actions to schedule weekday market-data updates and generate new predictions.

The workflow:

1. Updates historical market data.
2. Recalculates technical features.
3. Generates the latest prediction using the saved production model.
4. Commits updated data and prediction reports.

**Note:** The scheduled workflow updates data and predictions; it does not automatically retrain the production model.

## Research Limitations

- The current experiment focuses on a single stock.
- Historical predictive performance is weak.
- Model selection and walk-forward evaluation periods overlap.
- Results depend on the selected historical period and modeling assumptions.
- Transaction costs are simplified.
- Slippage, market impact, and liquidity constraints are not fully simulated.
- Historical backtest results do not guarantee future performance.
- The system has not been validated for live trading.

## Future Improvements

- Expand evaluation across multiple stocks and market regimes.
- Introduce stronger statistical baselines.
- Evaluate probability calibration.
- Perform robustness and sensitivity analysis.
- Add slippage and liquidity-aware execution assumptions.
- Investigate regime detection and portfolio-level risk management.
- Improve out-of-sample validation methodology.

## Author

**Dhruv Kumar**

- GitHub: [@karmagodjs](https://github.com/karmagodjs)
- Portfolio: [dhruvkumar-dev.vercel.app](https://dhruvkumar-dev.vercel.app/)

---

*AlphaLens is an independent quantitative research and machine learning project developed for experimentation and educational purposes.*