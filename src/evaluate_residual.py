
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA = Path("data/processed/gridpulse_supervised.parquet")
RAW = Path("data/processed/grid_demand_clean.csv")

df = pd.read_parquet(DATA)
raw = pd.read_csv(RAW, parse_dates=["Timestamp"])

# Reconstruct the original chronological split
origins = pd.DatetimeIndex(
    df["origin_timestamp"].drop_duplicates()
).sort_values()

n = len(origins)
train_cut = origins[int(n * 0.70)]
val_cut = origins[int(n * 0.85)]
embargo = pd.Timedelta(24, unit="h")

test = df[
    df["origin_timestamp"] >= val_cut + embargo
].copy()

# Load the validation-selected residual model
model = joblib.load("models/lightgbm_residual_model.joblib")

# Reconstruct seasonal-naive forecasts
demand_lookup = raw.set_index("Timestamp")["Demand (MW)"]

baseline_timestamps = (
    test["forecast_timestamp"] - pd.Timedelta(24, unit="h")
)

test["seasonal_naive"] = baseline_timestamps.map(demand_lookup)

if test["seasonal_naive"].isna().any():
    raise ValueError("Missing seasonal-naive baseline values.")
excluded = [
    "origin_timestamp",
    "forecast_timestamp",
    "target",
    "residual_target",
    "seasonal_naive",
]

features = [col for col in test.columns if col not in excluded]

X_test = test[features]
expected_features = model.booster_.feature_name()

if list(X_test.columns) != expected_features:
    raise ValueError(
        f"Feature mismatch!\n"
        f"Expected: {expected_features}\n"
        f"Received: {list(X_test.columns)}"
    )
actual = test["target"].to_numpy()

baseline_predictions = test["seasonal_naive"].to_numpy()
residual_predictions = model.predict(X_test)
final_predictions = baseline_predictions + residual_predictions


def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "MAPE": np.mean(
            np.abs((actual - predicted) / actual)
        ) * 100,
    }


baseline_metrics = calculate_metrics(
    actual, baseline_predictions
)

residual_metrics = calculate_metrics(
    actual, final_predictions
)

improvement = (
    (baseline_metrics["MAE"] - residual_metrics["MAE"])
    / baseline_metrics["MAE"]
) * 100

print("\nFINAL TEST RESULTS")
print("=" * 55)

print("\nSeasonal Naive:")
for metric, value in baseline_metrics.items():
    print(f"{metric}: {value:.2f}")

print("\nResidual LightGBM:")
for metric, value in residual_metrics.items():
    print(f"{metric}: {value:.2f}")

print(f"\nMAE improvement: {improvement:.2f}%")

# Evaluate each forecast horizon
horizon_results = []

for horizon in range(1, 25):
    mask = test["horizon"].to_numpy() == horizon

    baseline_mae = mean_absolute_error(
        actual[mask],
        baseline_predictions[mask],
    )

    residual_mae = mean_absolute_error(
        actual[mask],
        final_predictions[mask],
    )

    horizon_results.append({
        "Horizon": horizon,
        "Seasonal_Naive_MAE": baseline_mae,
        "Residual_LightGBM_MAE": residual_mae,
        "Improvement_MW": baseline_mae - residual_mae,
    })

horizon_df = pd.DataFrame(horizon_results)

Path("reports").mkdir(exist_ok=True)

horizon_df.to_csv(
    "reports/final_test_horizon_metrics.csv",
    index=False,
)


# Save timestamped test predictions for dashboard visualization
predictions_df = pd.DataFrame({
    "origin_timestamp": test["origin_timestamp"].to_numpy(),
    "forecast_timestamp": test["forecast_timestamp"].to_numpy(),
    "horizon": test["horizon"].to_numpy(),
    "actual_demand": actual,
    "seasonal_naive_prediction": baseline_predictions,
    "residual_lightgbm_prediction": final_predictions,
})

predictions_df = predictions_df.sort_values(
    "forecast_timestamp"
)

predictions_df.to_csv(
    "reports/test_predictions.csv",
    index=False,
)

print("\nSaved test predictions:")
print("reports/test_predictions.csv")
print("Rows:", len(predictions_df))

print("\nTEST HORIZON RESULTS")
print("=" * 70)
print(horizon_df.round(2).to_string(index=False))

print(
    "\nResidual model wins:",
    (horizon_df["Improvement_MW"] > 0).sum(),
    "/ 24 horizons",
)

print("\nTest evaluation completed.")
