
from pathlib import Path

import json
import joblib
import numpy as np
import pandas as pd


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

FEATURES_PATH = ROOT / "data/processed/RELIANCE_features.csv"
MODEL_PATH = ROOT / "models/production_model.joblib"
METADATA_PATH = ROOT / "reports/model_metadata.json"
OUTPUT_PATH = ROOT / "reports/latest_prediction.csv"


# --------------------------------------------------
# GENERATE LATEST PREDICTION
# --------------------------------------------------

def generate_prediction():

    # Check required files

    for path in [FEATURES_PATH, MODEL_PATH, METADATA_PATH]:

        if not path.exists():
            raise FileNotFoundError(
                f"Required file missing: {path}"
            )

    # Load data, model and metadata

    df = pd.read_csv(FEATURES_PATH)

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r") as file:
        metadata = json.load(file)

    selected_model = metadata["selected_model"]
    expected_features = metadata["features"]

    # Prepare features in the exact training order

    missing_features = [
        col for col in expected_features
        if col not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    X = df[expected_features].copy()

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Find latest valid feature row

    valid_rows = X.notna().all(axis=1)

    valid_indices = X.index[valid_rows]

    if len(valid_indices) == 0:
        raise ValueError(
            "No valid feature row available."
        )

    latest_index = valid_indices[-1]

    latest_X = X.loc[[latest_index]]

    # Generate prediction

    prediction = int(model.predict(latest_X)[0])

    probabilities = model.predict_proba(latest_X)[0]

    positive_class_index = list(model.classes_).index(1)

    probability_up = float(
        probabilities[positive_class_index]
    )

    # Create output

    result = pd.DataFrame([{

        "Date": df.loc[latest_index, "Date"],

        "Ticker": "RELIANCE.NS",

        "Prediction": (
            "UP" if prediction == 1 else "DOWN"
        ),

        "Probability_UP": round(probability_up, 4),

        "Model": selected_model,

        "Model_Retrained": False

    }])

    # Save result

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(
        OUTPUT_PATH,
        index=False
    )

    # Display result

    print("\nLATEST ALPHALENS PREDICTION")

    print(result.to_string(index=False))

    print("\nProduction Model:", selected_model)

    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    generate_prediction()
