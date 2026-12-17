
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data/processed/RELIANCE_ml_dataset.csv"
OUTPUT_PATH = ROOT / "reports/strategy_baselines.csv"

TRANSACTION_COST = 0.001  # 0.10% per one-way transaction

df = pd.read_csv(DATA_PATH)
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# Use the same test period as model evaluation
n = len(df)
test_start = int(n * 0.85)
test = df.iloc[test_start:].copy().reset_index(drop=True)

# Target return: next session open to following session open
returns = test["future_return"].fillna(0).to_numpy()

# Previous day's close direction
previous_direction = (
    df["Close"].pct_change().shift(1)
    .iloc[test_start:]
    .fillna(0)
    .to_numpy()
)

strategies = {
    "Always Cash": np.zeros(len(test)),
    "Buy & Hold": np.ones(len(test)),
    "Previous Day Direction": (previous_direction > 0).astype(int)
}

# Load AlphaLens test predictions if available
prediction_path = ROOT / "reports/backtest_results.csv"

if prediction_path.exists():
    print(
        "Note: backtest_results.csv contains performance metrics, "
        "not necessarily daily predictions."
    )
    print("AlphaLens daily signals will be added after checking its schema.")

def evaluate_strategy(name, positions, returns):
    positions = np.asarray(positions, dtype=float)

    # Charge cost on entry/exit or position change
    turnover = np.abs(np.diff(positions, prepend=0))

    strategy_returns = (
        positions * returns - turnover * TRANSACTION_COST
    )

    equity = np.cumprod(1 + strategy_returns)

    total_return = equity[-1] - 1

    annualized_return = (
        equity[-1] ** (252 / len(strategy_returns)) - 1
        if equity[-1] > 0 else -1
    )

    volatility = np.std(strategy_returns, ddof=1) * np.sqrt(252)

    sharpe = (
        np.mean(strategy_returns) / np.std(strategy_returns, ddof=1)
        * np.sqrt(252)
        if np.std(strategy_returns, ddof=1) > 0 else 0
    )

    running_peak = np.maximum.accumulate(
        np.concatenate(([1.0], equity))
    )[1:]

    drawdown = equity / running_peak - 1
    max_drawdown = drawdown.min()

    return {
        "Strategy": name,
        "Total Return": total_return,
        "Annualized Return": annualized_return,
        "Annualized Volatility": volatility,
        "Sharpe Ratio": sharpe,
        "Maximum Drawdown": max_drawdown,
        "Number of Trades": int(np.sum(turnover > 0))
    }

results = []

for name, positions in strategies.items():
    results.append(
        evaluate_strategy(name, positions, returns)
    )

result_df = pd.DataFrame(results)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
result_df.to_csv(OUTPUT_PATH, index=False)

print("\nSTRATEGY BASELINE COMPARISON")
print(result_df.round(4).to_string(index=False))

print("\nSaved:", OUTPUT_PATH)
