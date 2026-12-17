
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

files = [
    "reports/backtest_results.csv",
    "reports/backtest_comparison.csv",
    "reports/latest_prediction.csv"
]

for file in files:
    path = ROOT / file

    print("\n" + "=" * 60)
    print(file)

    if path.exists():
        df = pd.read_csv(path)
        print("Columns:", df.columns.tolist())
        print(df.head(5).to_string(index=False))
    else:
        print("File not found")
