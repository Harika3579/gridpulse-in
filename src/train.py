
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from xgboost import XGBRegressor


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_FILE = Path("data/processed/gridpulse_supervised.parquet")
RAW_FILE = Path("data/processed/grid_demand_clean.csv")

MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("\nGRIDPULSE-IN | MODEL TRAINING")
print("=" * 60)

df = pd.read_parquet(DATA_FILE)

raw = pd.read_csv(
    RAW_FILE,
    parse_dates=["Timestamp"]
)

print("Dataset shape:", df.shape)


# --------------------------------------------------
# CHRONOLOGICAL SPLITTING
# --------------------------------------------------

origins = np.sort(
    df["origin_timestamp"].unique()
)

n = len(origins)

train_cut = origins[int(n * 0.70)]
val_cut = origins[int(n * 0.85)]

# 24-hour embargo prevents overlapping targets
embargo = np.timedelta64(24, "h")

train_mask = df["origin_timestamp"] < train_cut

val_mask = (
    (df["origin_timestamp"] >= train_cut + embargo)
    & (df["origin_timestamp"] < val_cut)
)

test_mask = (
    df["origin_timestamp"] >= val_cut + embargo
)

train_df = df.loc[train_mask].copy()
val_df = df.loc[val_mask].copy()
test_df = df.loc[test_mask].copy()

print("\nCHRONOLOGICAL SPLIT")
print("-" * 60)

for name, subset in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df)
]:
    print(
        f"{name}: {len(subset)} samples | "
        f"{subset['origin_timestamp'].min()} to "
        f"{subset['origin_timestamp'].max()}"
    )


# --------------------------------------------------
# SELECT FEATURES
# --------------------------------------------------

EXCLUDED_COLUMNS = [
    "origin_timestamp",
    "forecast_timestamp",
    "target"
]

FEATURE_COLUMNS = [
    col for col in df.columns
    if col not in EXCLUDED_COLUMNS
]

X_train = train_df[FEATURE_COLUMNS]
y_train = train_df["target"]

X_val = val_df[FEATURE_COLUMNS]
y_val = val_df["target"]

X_test = test_df[FEATURE_COLUMNS]
y_test = test_df["target"]

print("\nNumber of features:", len(FEATURE_COLUMNS))


# --------------------------------------------------
# EVALUATION FUNCTION
# --------------------------------------------------

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    mape = np.mean(
        np.abs((actual - predicted) / actual)
    ) * 100

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MAPE": float(mape)
    }


def evaluate_by_horizon(name, subset, predictions):

    results = []

    for horizon in range(1, 25):

        mask = (
            subset["horizon"].to_numpy() == horizon
        )

        metrics = calculate_metrics(
            subset["target"].to_numpy()[mask],
            predictions[mask]
        )

        results.append({
            "Model": name,
            "Horizon": horizon,
            **metrics
        })

    return results


# --------------------------------------------------
# SEASONAL NAIVE BASELINE
# --------------------------------------------------

print("\nTRAINING BASELINE...")
print("-" * 60)

demand_lookup = raw.set_index(
    "Timestamp"
)["Demand (MW)"]

def seasonal_naive_predictions(subset):

    previous_day = (
        subset["forecast_timestamp"]
        - pd.Timedelta(hours=24)
    )

    predictions = previous_day.map(demand_lookup)

    if predictions.isna().any():
        raise ValueError(
            "Baseline contains missing historical demand."
        )

    return predictions.to_numpy()


baseline_val = seasonal_naive_predictions(val_df)
baseline_test = seasonal_naive_predictions(test_df)

print(
    "Baseline validation:",
    calculate_metrics(y_val, baseline_val)
)


# --------------------------------------------------
# LIGHTGBM
# --------------------------------------------------

print("\nTRAINING LIGHTGBM...")
print("-" * 60)

lgb_model = LGBMRegressor(
    n_estimators=1000,
    learning_rate=0.04,
    num_leaves=31,
    max_depth=-1,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbosity=-1
)

lgb_model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    eval_metric="l1",
    callbacks=[
        early_stopping(50),
        log_evaluation(100)
    ]
)

lgb_val = lgb_model.predict(X_val)
lgb_test = lgb_model.predict(X_test)

joblib.dump(
    lgb_model,
    MODEL_DIR / "lightgbm_model.joblib"
)

print(
    "LightGBM validation:",
    calculate_metrics(y_val, lgb_val)
)


# --------------------------------------------------
# XGBOOST
# --------------------------------------------------

print("\nTRAINING XGBOOST...")
print("-" * 60)

xgb_model = XGBRegressor(
    n_estimators=1000,
    learning_rate=0.04,
    max_depth=8,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    objective="reg:squarederror",
    eval_metric="mae",
    tree_method="hist",
    early_stopping_rounds=50,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

xgb_model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    verbose=100
)

xgb_val = xgb_model.predict(X_val)
xgb_test = xgb_model.predict(X_test)

joblib.dump(
    xgb_model,
    MODEL_DIR / "xgboost_model.joblib"
)

print(
    "XGBoost validation:",
    calculate_metrics(y_val, xgb_val)
)


# --------------------------------------------------
# VALIDATION MODEL SELECTION
# --------------------------------------------------

validation_scores = {
    "Seasonal Naive": calculate_metrics(y_val, baseline_val),
    "LightGBM": calculate_metrics(y_val, lgb_val),
    "XGBoost": calculate_metrics(y_val, xgb_val)
}

best_model_name = min(
    validation_scores,
    key=lambda name: validation_scores[name]["MAE"]
)

print("\nVALIDATION MODEL COMPARISON")
print("-" * 60)

for name, metrics in validation_scores.items():
    print(name, metrics)

print("\nSelected model:", best_model_name)


# --------------------------------------------------
# FINAL TEST EVALUATION
# --------------------------------------------------

test_predictions = {
    "Seasonal Naive": baseline_test,
    "LightGBM": lgb_test,
    "XGBoost": xgb_test
}

test_scores = {}

all_horizon_results = []

for name, predictions in test_predictions.items():

    test_scores[name] = calculate_metrics(
        y_test,
        predictions
    )

    all_horizon_results.extend(
        evaluate_by_horizon(
            name,
            test_df,
            predictions
        )
    )

print("\nFINAL TEST RESULTS")
print("=" * 60)

for name, metrics in test_scores.items():
    print(name, metrics)


# --------------------------------------------------
# SAVE REPORTS
# --------------------------------------------------

horizon_df = pd.DataFrame(all_horizon_results)

horizon_df.to_csv(
    REPORT_DIR / "horizon_metrics.csv",
    index=False
)

summary = {
    "validation_scores": validation_scores,
    "selected_model": best_model_name,
    "test_scores": test_scores,
    "training_samples": len(train_df),
    "validation_samples": len(val_df),
    "test_samples": len(test_df),
    "features": FEATURE_COLUMNS
}

with open(
    REPORT_DIR / "model_results.json",
    "w"
) as file:
    json.dump(summary, file, indent=4)

print("\nReports saved in:", REPORT_DIR)
print("Models saved in:", MODEL_DIR)

print("\nMODEL TRAINING COMPLETED")
