
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data/processed/RELIANCE_ml_dataset.csv"
MODEL_PATH = ROOT / "models/logistic_regression.joblib"

df = pd.read_csv(DATA_PATH)

excluded = ["Date", "target", "future_return"]
features = [c for c in df.columns if c not in excluded]

X = df[features]
y = df["target"]

n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

X_train = X.iloc[:train_end]
y_train = y.iloc[:train_end]

X_val = X.iloc[train_end:val_end]
y_val = y.iloc[train_end:val_end]

# Fit only on training data
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

model.fit(X_train, y_train)

probabilities = model.predict_proba(X_val)[:, 1]

print("Validation ROC-AUC:", round(
    roc_auc_score(y_val, probabilities), 4
))

results = []

for threshold in np.arange(0.50, 0.66, 0.01):

    predictions = (probabilities >= threshold).astype(int)

    coverage = predictions.mean()
    precision = (
        y_val[predictions == 1].mean()
        if predictions.sum() > 0 else np.nan
    )

    results.append({
        "Threshold": round(threshold, 2),
        "Signals": int(predictions.sum()),
        "Signal_Coverage": round(coverage, 4),
        "Precision": round(precision, 4)
    })

result_df = pd.DataFrame(results)

print("\nVALIDATION THRESHOLD ANALYSIS")
print(result_df.to_string(index=False))

output_path = ROOT / "reports/threshold_analysis.csv"
output_path.parent.mkdir(exist_ok=True, parents=True)

result_df.to_csv(output_path, index=False)

print("\nSaved:", output_path)
