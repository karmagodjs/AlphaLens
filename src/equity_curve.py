
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = ROOT / "reports/portfolio_daily_returns.csv"
OUTPUT_PATH = ROOT / "reports/equity_curve.png"

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        "Portfolio returns missing. Run src/backtesting.py first."
    )

df = pd.read_csv(INPUT_PATH)

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

strategies = [
    "AlphaLens",
    "Buy & Hold",
    "Previous Day Direction",
    "Always Cash"
]

plt.figure(figsize=(13, 7))

for name in strategies:
    returns = df[name].fillna(0)
    equity = (1 + returns).cumprod()

    plt.plot(
        df["Date"],
        equity,
        label=name,
        linewidth=2
    )

plt.axhline(1, linestyle="--", linewidth=1)

plt.title(
    "AlphaLens - Single Position Walk-Forward Equity Curve"
)

plt.xlabel("Date")
plt.ylabel("Portfolio Value (Initial Capital = 1)")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(OUTPUT_PATH, dpi=300)
plt.show()

print("Equity curve saved:", OUTPUT_PATH)
