
import json
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA = Path("data/processed/gridpulse_supervised.parquet")
RAW = Path("data/processed/grid_demand_clean.csv")

df = pd.read_parquet(DATA)
raw = pd.read_csv(RAW, parse_dates=["Timestamp"])

# Chronological split with a 24-hour embargo
origins = pd.DatetimeIndex(df["origin_timestamp"].drop_duplicates()).sort_values()
n = len(origins)

train_cut = origins[int(n * 0.70)]
val_cut = origins[int(n * 0.85)]
embargo = pd.Timedelta(24, unit="h")

train = df[df["origin_timestamp"] < train_cut].copy()

validation = df[
    (df["origin_timestamp"] >= train_cut + embargo)
    & (df["origin_timestamp"] < val_cut)
].copy()

# Seasonal-naive forecast: demand at the same hour on the previous day
demand_lookup = raw.set_index("Timestamp")["Demand (MW)"]

def add_baseline(data):
    data = data.copy()
    baseline_timestamps = (
        data["forecast_timestamp"] - pd.Timedelta(24, unit="h")
    )
    data["seasonal_naive"] = baseline_timestamps.map(demand_lookup)

    if data["seasonal_naive"].isna().any():
        raise ValueError("Missing seasonal-naive baseline values.")

    return data

train = add_baseline(train)
validation = add_baseline(validation)

# Learn the correction to the seasonal-naive forecast
train["residual_target"] = train["target"] - train["seasonal_naive"]
validation["residual_target"] = (
    validation["target"] - validation["seasonal_naive"]
)

excluded = [
    "origin_timestamp",
    "forecast_timestamp",
    "target",
    "residual_target",
    "seasonal_naive",
]

features = [col for col in train.columns if col not in excluded]

X_train = train[features]
y_train = train["residual_target"]

X_val = validation[features]
y_val = validation["residual_target"]

print("Training samples:", len(train))
print("Validation samples:", len(validation))
print("Features:", len(features))

# Train residual correction model

model = lgb.LGBMRegressor(
    objective="regression",
    n_estimators=1000,
    learning_rate=0.02,
    num_leaves=15,
    max_depth=8,
    min_child_samples=60,
    subsample=0.9,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=5.0,
    random_state=42,
    n_jobs=-1,
    verbosity=-1,
)


model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    eval_metric="l1",
    callbacks=[
        lgb.early_stopping(100),
        lgb.log_evaluation(100),
    ],
)

# Final forecast = baseline + predicted correction
baseline_predictions = validation["seasonal_naive"].to_numpy()
residual_predictions = model.predict(X_val)
final_predictions = baseline_predictions + residual_predictions

actual = validation["target"].to_numpy()

def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "MAPE": np.mean(np.abs((actual - predicted) / actual)) * 100,
    }

baseline_metrics = calculate_metrics(actual, baseline_predictions)
residual_metrics = calculate_metrics(actual, final_predictions)

print("\nVALIDATION RESULTS")
print("=" * 55)

print("\nSeasonal Naive:")
for metric, value in baseline_metrics.items():
    print(f"{metric}: {value:.2f}")

print("\nLightGBM Residual Model:")
for metric, value in residual_metrics.items():
    print(f"{metric}: {value:.2f}")

improvement = (
    (baseline_metrics["MAE"] - residual_metrics["MAE"])
    / baseline_metrics["MAE"]
) * 100

print(f"\nMAE improvement: {improvement:.2f}%")

# Horizon-wise validation comparison
results = []

for horizon in range(1, 25):
    mask = validation["horizon"].to_numpy() == horizon

    baseline_mae = mean_absolute_error(
        actual[mask],
        baseline_predictions[mask],
    )

    residual_mae = mean_absolute_error(
        actual[mask],
        final_predictions[mask],
    )

    results.append({
        "Horizon": horizon,
        "Seasonal_Naive_MAE": baseline_mae,
        "Residual_Model_MAE": residual_mae,
        "Improvement_MW": baseline_mae - residual_mae,
    })

horizon_results = pd.DataFrame(results)

Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

joblib.dump(model, "models/lightgbm_residual_model.joblib")

horizon_results.to_csv(
    "reports/residual_horizon_metrics.csv",
    index=False,
)

with open("reports/residual_model_results.json", "w") as file:
    json.dump({
        "baseline": baseline_metrics,
        "residual_model": residual_metrics,
        "mae_improvement_percent": improvement,
        "best_iteration": model.best_iteration_,
    }, file, indent=4)

print("\nHORIZON-WISE RESULTS")
print("=" * 70)
print(horizon_results.round(2).to_string(index=False))

print("\nResidual model saved successfully.")
