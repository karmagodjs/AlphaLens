
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BACKTEST_PATH = ROOT / "reports/backtest_results.csv"
OUTPUT_PATH = ROOT / "reports/final_strategy_comparison.csv"

COST = 0.001

# Load actual walk-forward predictions
df = pd.read_csv(BACKTEST_PATH)
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# Use the actual backtest period
data_path = ROOT / "data/processed/RELIANCE_ml_dataset.csv"
market = pd.read_csv(data_path)
market["Date"] = pd.to_datetime(market["Date"])
market = market.sort_values("Date").reset_index(drop=True)

# Align market data to actual backtest signal dates
df = df.merge(
    market[["Date", "Close"]],
    on="Date",
    how="left",
    validate="one_to_one"
)

if df["Close"].isna().any():
    raise ValueError("Some backtest dates could not be aligned.")

returns = df["future_return"].to_numpy()

# Reconstruct previous-day direction using data available at signal date
previous_direction = (
    market.set_index("Date")["Close"]
    .pct_change()
    .shift(1)
)

df["previous_signal"] = (
    df["Date"].map(previous_direction).fillna(0) > 0
).astype(int)

strategies = {
    "Always Cash": np.zeros(len(df)),
    "Buy & Hold": np.ones(len(df)),
    "Previous Day Direction": df["previous_signal"].to_numpy(),
    "AlphaLens": df["position"].to_numpy()
}

def evaluate(name, positions):
    positions = np.asarray(positions, dtype=float)

    turnover = np.abs(np.diff(positions, prepend=0))
    strategy_returns = positions * returns - turnover * COST

    equity = np.cumprod(1 + strategy_returns)

    total_return = equity[-1] - 1

    annual_return = (
        equity[-1] ** (252 / len(strategy_returns)) - 1
        if equity[-1] > 0 else -1
    )

    daily_std = np.std(strategy_returns, ddof=1)
    volatility = daily_std * np.sqrt(252)

    sharpe = (
        np.mean(strategy_returns) / daily_std * np.sqrt(252)
        if daily_std > 0 else 0
    )

    peak = np.maximum.accumulate(
        np.concatenate(([1.0], equity))
    )[1:]

    drawdown = equity / peak - 1

    return {
        "Strategy": name,
        "Total Return": total_return,
        "Annualized Return": annual_return,
        "Annualized Volatility": volatility,
        "Sharpe Ratio": sharpe,
        "Maximum Drawdown": drawdown.min(),
        "Position Changes": int(turnover.sum())
    }

results = [
    evaluate(name, positions)
    for name, positions in strategies.items()
]

result_df = pd.DataFrame(results)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
result_df.to_csv(OUTPUT_PATH, index=False)

print("\nFINAL STRATEGY COMPARISON")
print(result_df.round(4).to_string(index=False))

print("\nSaved:", OUTPUT_PATH)
