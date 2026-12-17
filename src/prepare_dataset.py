
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = ROOT / "data/processed/RELIANCE_features.csv"
OUTPUT_PATH = ROOT / "data/processed/RELIANCE_ml_dataset.csv"

df = pd.read_csv(INPUT_PATH)
df["Date"] = pd.to_datetime(df["Date"])

# Signal generated after close on day T.
# Entry: next trading day's Open.
# Exit: following trading day's Open.
df["future_return"] = (
    df["Open"].shift(-2) / df["Open"].shift(-1) - 1
)

# Binary classification target
df["target"] = (df["future_return"] > 0).astype(int)

# Last two rows have unknown future returns
df = df.iloc[:-2].copy()

# Remove invalid values
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna().reset_index(drop=True)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

print("ML dataset prepared successfully!")
print("Shape:", df.shape)
print("\nTarget distribution:")
print(df["target"].value_counts())
print("\nTarget percentages:")
print(df["target"].value_counts(normalize=True) * 100)
print("\nSaved:", OUTPUT_PATH)
