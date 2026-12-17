
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

FEATURES_PATH = Path("data/processed/RELIANCE_features.csv")
MODEL_PATH = Path("models/xgboost.joblib")
OUTPUT_PATH = Path("reports/latest_prediction.csv")


def generate_prediction():

    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            "Feature file missing. Run feature_engineering.py first."
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained XGBoost model not found. Train the model first."
        )

    # Load latest features and trained model
    df = pd.read_csv(FEATURES_PATH)
    model = joblib.load(MODEL_PATH)

    # Remove columns not used during training
    excluded = ["Date", "target", "future_return"]
    X = df.drop(columns=excluded, errors="ignore")

    # Match the exact training feature names and order
    if hasattr(model, "feature_names_in_"):
        expected_features = list(model.feature_names_in_)

        missing = set(expected_features) - set(X.columns)

        if missing:
            raise ValueError(
                f"Missing model features: {sorted(missing)}"
            )

        X = X[expected_features]

    # Select latest row with valid features
    valid = X.replace([np.inf, -np.inf], np.nan).notna().all(axis=1)
    valid_indices = X.index[valid]

    if len(valid_indices) == 0:
        raise ValueError("No valid feature row available.")

    latest_index = valid_indices[-1]
    latest_X = X.loc[[latest_index]]

    # Generate prediction
    prediction = int(model.predict(latest_X)[0])
    probability = float(model.predict_proba(latest_X)[0][1])

    result = pd.DataFrame([{
        "Date": df.loc[latest_index, "Date"],
        "Ticker": "RELIANCE.NS",
        "Prediction": "UP" if prediction == 1 else "DOWN",
        "Probability_UP": round(probability, 4),
        "Model": "XGBoost",
        "Model_Retrained": False
    }])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False)

    print("\nLatest AlphaLens Prediction")
    print(result.to_string(index=False))
    print(f"\nSaved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    generate_prediction()
