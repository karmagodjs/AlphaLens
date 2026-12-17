
import pandas as pd
import numpy as np
from pathlib import Path

# Project root directory
ROOT = Path(__file__).resolve().parent.parent

# Input and output paths
input_path = ROOT / "data" / "raw" / "RELIANCE_NS.csv"
output_dir = ROOT / "data" / "processed"
output_path = output_dir / "RELIANCE_cleaned.csv"

# Load raw data
df = pd.read_csv(input_path)

print("Original shape:", df.shape)

# Handle Date column
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df.dropna(subset=["Date"])

# Remove duplicate dates
df = df.drop_duplicates(subset=["Date"])

# Convert numeric columns
columns = ["Open", "High", "Low", "Close", "Volume"]

for col in columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove invalid price and volume records
invalid = (
    (df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
    | (df["High"] < df["Low"])
    | (df["Volume"] < 0)
)

print("Invalid rows:", invalid.sum())

df = df.loc[~invalid].copy()

# Sort chronologically
df = df.sort_values("Date").reset_index(drop=True)

# Create processed directory
output_dir.mkdir(parents=True, exist_ok=True)

# Save cleaned data
df.to_csv(output_path, index=False)

print("\nCleaning completed!")
print("Final shape:", df.shape)
print("Missing values:\n", df.isnull().sum())
print("\nSaved to:", output_path)
