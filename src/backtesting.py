
import numpy as np
import pandas as pd

from pathlib import Path
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data/processed/RELIANCE_ml_dataset.csv"
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

INITIAL_TRAIN_RATIO = 0.70
RETRAIN_INTERVAL = 63
BUY_THRESHOLD = 0.55
TRADING_COST = 0.001  # 0.10% per one-way transaction

df = pd.read_csv(DATA_PATH)
df["Date"] = pd.to_datetime(df["Date"])

excluded = ["Date", "target", "future_return"]
feature_columns = [c for c in df.columns if c not in excluded]

X = df[feature_columns]
y = df["target"]

initial_train_size = int(len(df) * INITIAL_TRAIN_RATIO)

predictions = []

for start in range(initial_train_size, len(df), RETRAIN_INTERVAL):

    end = min(start + RETRAIN_INTERVAL, len(df))

    # Exclude labels whose future outcome is not yet known.
    # For prediction at row 'start', last usable training
    # label belongs to row 'start - 2'.
    train_end = start - 1

    X_train = X.iloc[:train_end]
    y_train = y.iloc[:train_end]

    X_test = X.iloc[start:end]

    model = XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]

    fold = pd.DataFrame({
        "Date": df["Date"].iloc[start:end].values,
        "Entry_Date": df["Date"].shift(-1).iloc[start:end].values,
        "Exit_Date": df["Date"].shift(-2).iloc[start:end].values,
        "future_return": df["future_return"].iloc[start:end].values,
        "probability": probabilities
    })

    predictions.append(fold)

    print(
        f"Trained through {df['Date'].iloc[train_end - 1].date()} | "
        f"Predicted {len(fold)} observations"
    )

if not predictions:
    raise ValueError("Not enough data for walk-forward backtesting.")

results = pd.concat(predictions, ignore_index=True)

# Long or cash strategy
results["position"] = (
    results["probability"] >= BUY_THRESHOLD
).astype(int)

# Transaction costs on entry and exit
results["turnover"] = results["position"].diff().abs()
results.loc[0, "turnover"] = abs(results.loc[0, "position"])

results["trading_cost"] = (
    results["turnover"] * TRADING_COST
)

results["strategy_return"] = (
    results["position"] * results["future_return"]
    - results["trading_cost"]
)

results["buy_hold_return"] = results["future_return"]


def calculate_metrics(returns):

    returns = returns.dropna()

    equity = (1 + returns).cumprod()

    total_return = equity.iloc[-1] - 1

    annualized_return = (
        equity.iloc[-1] ** (252 / len(returns)) - 1
    )

    annualized_volatility = (
        returns.std(ddof=1) * np.sqrt(252)
    )

    # Standard annualized Sharpe ratio.
    # Assumes zero risk-free rate.
    daily_sharpe = (
        returns.mean() / returns.std(ddof=1)
        if returns.std(ddof=1) > 0 else np.nan
    )

    sharpe = daily_sharpe * np.sqrt(252)

    # Include initial capital as the starting peak.
    running_peak = np.maximum.accumulate(
        np.insert(equity.to_numpy(), 0, 1.0)
    )[1:]

    drawdown = equity.to_numpy() / running_peak - 1
    max_drawdown = drawdown.min()

    return {
        "Total Return": total_return,
        "Annualized Return": annualized_return,
        "Annualized Volatility": annualized_volatility,
        "Sharpe Ratio": sharpe,
        "Maximum Drawdown": max_drawdown
    }


strategy_metrics = calculate_metrics(results["strategy_return"])
benchmark_metrics = calculate_metrics(results["buy_hold_return"])

comparison = pd.DataFrame({
    "AlphaLens Strategy": strategy_metrics,
    "Buy & Hold": benchmark_metrics
})

print("\nPERFORMANCE COMPARISON")
print(comparison.round(4))

results.to_csv(
    REPORT_DIR / "backtest_results.csv",
    index=False
)

comparison.to_csv(
    REPORT_DIR / "backtest_comparison.csv"
)

print("\nBacktesting completed!")
print("Reports saved inside reports/")
