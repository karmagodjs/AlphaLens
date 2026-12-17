
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(ROOT / "reports/backtest_results.csv")
market = pd.read_csv(ROOT / "data/processed/RELIANCE_ml_dataset.csv")

df["Date"] = pd.to_datetime(df["Date"])
market["Date"] = pd.to_datetime(market["Date"])

market = market.sort_values("Date").set_index("Date")

previous_direction = (
    market["Close"].pct_change().shift(1)
)

df = df.sort_values("Date").reset_index(drop=True)

df["previous_position"] = (
    df["Date"].map(previous_direction).fillna(0) > 0
).astype(int)

cost = 0.001
returns = df["future_return"].to_numpy()

positions = {
    "AlphaLens": df["position"].to_numpy(),
    "Buy & Hold": np.ones(len(df)),
    "Previous Day Direction": df["previous_position"].to_numpy(),
    "Always Cash": np.zeros(len(df))
}

plt.figure(figsize=(12, 6))

for name, position in positions.items():
    turnover = np.abs(np.diff(position, prepend=0))
    strategy_returns = position * returns - turnover * cost

    equity = np.cumprod(1 + strategy_returns)

    plt.plot(df["Date"], equity, label=name)

plt.axhline(1, linestyle="--", linewidth=1)
plt.title("AlphaLens — Walk-Forward Equity Curve")
plt.xlabel("Date")
plt.ylabel("Portfolio Growth (Initial Capital = 1)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

output = ROOT / "reports/equity_curve.png"
output.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(output, dpi=300)
plt.show()

print("Saved:", output)
