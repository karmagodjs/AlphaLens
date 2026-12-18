
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

from xgboost import XGBClassifier


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data/processed/RELIANCE_ml_dataset.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

# Target uses Open prices at t+1 and t+2.
# Purge two observations at each split boundary.
PURGE_GAP = 2

RANDOM_STATE = 42


# --------------------------------------------------
# LOAD AND VALIDATE DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

if df["Date"].duplicated().any():
    raise ValueError("Duplicate dates found in dataset.")

if df.isna().any().any():
    raise ValueError("Missing values found. Check dataset preparation.")

excluded = ["Date", "target", "future_return"]

feature_columns = [
    col for col in df.columns
    if col not in excluded
]

X = df[feature_columns]
y = df["target"].astype(int)

if not set(y.unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")

n = len(df)

train_end = int(n * TRAIN_RATIO)
val_end = int(n * (TRAIN_RATIO + VALIDATION_RATIO))

# Purged chronological splits
train_stop = train_end - PURGE_GAP
val_start = train_end
val_stop = val_end - PURGE_GAP
test_start = val_end

X_train = X.iloc[:train_stop]
y_train = y.iloc[:train_stop]

X_val = X.iloc[val_start:val_stop]
y_val = y.iloc[val_start:val_stop]

X_test = X.iloc[test_start:]
y_test = y.iloc[test_start:]

if min(len(X_train), len(X_val), len(X_test)) == 0:
    raise ValueError("Insufficient data for chronological splits.")

if y_train.nunique() < 2 or y_val.nunique() < 2:
    raise ValueError("Training and validation sets need both target classes.")

print("\nDATA SPLIT")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

print("\nDATE RANGES")
print("Train:", df["Date"].iloc[0], "to", df["Date"].iloc[train_stop - 1])
print("Validation:", df["Date"].iloc[val_start], "to", df["Date"].iloc[val_stop - 1])
print("Test:", df["Date"].iloc[test_start], "to", df["Date"].iloc[-1])


# --------------------------------------------------
# MODEL CANDIDATES
# --------------------------------------------------

def create_models():

    return {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            ))
        ]),

        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=300,
                max_depth=6,
                min_samples_leaf=10,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ]),

        "XGBoost": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", XGBClassifier(
                n_estimators=300,
                max_depth=3,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=RANDOM_STATE
            ))
        ])
    }


# --------------------------------------------------
# VALIDATION-BASED MODEL SELECTION
# --------------------------------------------------

models = create_models()

validation_results = []
fitted_models = {}

for name, model in models.items():

    print(f"\nTraining candidate: {name}")

    model.fit(X_train, y_train)

    val_prob = model.predict_proba(X_val)[:, 1]
    val_pred = (val_prob >= 0.5).astype(int)

    val_auc = roc_auc_score(y_val, val_prob)

    validation_results.append({
        "Model": name,
        "Validation_AUC": val_auc,
        "Validation_F1": f1_score(
            y_val, val_pred, zero_division=0
        ),
        "Validation_Accuracy": accuracy_score(
            y_val, val_pred
        )
    })

    fitted_models[name] = model

    print("Validation AUC:", round(val_auc, 4))


validation_df = pd.DataFrame(validation_results)

validation_df = validation_df.sort_values(
    "Validation_AUC",
    ascending=False
).reset_index(drop=True)

selected_name = validation_df.iloc[0]["Model"]

print("\nVALIDATION MODEL COMPARISON")
print(validation_df.to_string(index=False))

print("\nSelected model:", selected_name)


# --------------------------------------------------
# FINAL TEST: SELECTED MODEL ONLY
# --------------------------------------------------

selected_model = fitted_models[selected_name]

test_prob = selected_model.predict_proba(X_test)[:, 1]
test_pred = (test_prob >= 0.5).astype(int)

test_auc = (
    roc_auc_score(y_test, test_prob)
    if y_test.nunique() == 2 else np.nan
)

test_metrics = {
    "Selected_Model": selected_name,
    "Accuracy": accuracy_score(y_test, test_pred),
    "Precision": precision_score(
        y_test, test_pred, zero_division=0
    ),
    "Recall": recall_score(
        y_test, test_pred, zero_division=0
    ),
    "F1": f1_score(
        y_test, test_pred, zero_division=0
    ),
    "ROC_AUC": test_auc
}

print("\nFINAL TEST RESULTS")
print(pd.Series(test_metrics).to_string())

print("\nClassification Report")
print(classification_report(
    y_test,
    test_pred,
    zero_division=0
))


# --------------------------------------------------
# SAVE REPORTS
# --------------------------------------------------

validation_df.to_csv(
    REPORT_DIR / "validation_model_comparison.csv",
    index=False
)

pd.DataFrame([test_metrics]).to_csv(
    REPORT_DIR / "final_test_metrics.csv",
    index=False
)


# --------------------------------------------------
# REFIT SELECTED MODEL ON ALL AVAILABLE LABELED DATA
# --------------------------------------------------

production_model = create_models()[selected_name]

production_model.fit(X, y)

MODEL_PATH = MODEL_DIR / "production_model.joblib"

joblib.dump(production_model, MODEL_PATH)

metadata = {
    "selected_model": selected_name,
    "selection_metric": "Validation ROC-AUC",
    "validation_auc": float(
        validation_df.iloc[0]["Validation_AUC"]
    ),
    "test_metrics": {
        key: (
            float(value) if pd.notna(value) else None
        )
        for key, value in test_metrics.items()
        if key != "Selected_Model"
    },
    "training_rows": len(X),
    "features": feature_columns,
    "production_model_refit_on_all_data": True
}

with open(
    REPORT_DIR / "model_metadata.json",
    "w"
) as file:
    json.dump(metadata, file, indent=4)


print("\nMODEL TRAINING COMPLETED")
print("Selected model:", selected_name)
print("Production model saved:", MODEL_PATH)
print("Reports saved:", REPORT_DIR)
