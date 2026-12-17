
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data/processed/RELIANCE_ml_dataset.csv"

df = pd.read_csv(DATA_PATH)

n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

test = df.iloc[val_end:].copy()

y_true = test["target"]

# Baseline 1: Always predict the majority class
majority_class = int(
    df.iloc[:train_end]["target"].mode()[0]
)

majority_predictions = np.full(
    len(test), majority_class
)

# Baseline 2: Previous day's direction
# Uses only information available before the signal date.
previous_direction = (
    df["Close"].pct_change().shift(1)
)

previous_predictions = (
    previous_direction.iloc[val_end:].fillna(0).values > 0
).astype(int)


def evaluate(name, predictions):
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, zero_division=0
        )
    }


results = [
    evaluate("Majority Class", majority_predictions),
    evaluate("Previous Day Direction", previous_predictions)
]

result_df = pd.DataFrame(results)

print("\nBASELINE COMPARISON")
print(result_df.round(4).to_string(index=False))

output_path = ROOT / "reports/baseline_comparison.csv"
output_path.parent.mkdir(exist_ok=True, parents=True)

result_df.to_csv(output_path, index=False)

print("\nSaved:", output_path)
