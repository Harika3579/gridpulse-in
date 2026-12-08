
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA = Path("data/processed/gridpulse_supervised.parquet")
RAW = Path("data/processed/grid_demand_clean.csv")
MODELS = Path("models")

df = pd.read_parquet(DATA)
raw = pd.read_csv(RAW, parse_dates=["Timestamp"])

origins = np.sort(df["origin_timestamp"].unique())

n = len(origins)
train_cut = origins[int(n * 0.70)]
val_cut = origins[int(n * 0.85)]

embargo = np.timedelta64(24, "h")

splits = {
    "Training": df[df["origin_timestamp"] < train_cut].copy(),

    "Validation": df[
        (df["origin_timestamp"] >= train_cut + embargo)
        & (df["origin_timestamp"] < val_cut)
    ].copy(),

    "Testing": df[
        df["origin_timestamp"] >= val_cut + embargo
    ].copy()
}

# Load trained models
models = {
    "LightGBM": joblib.load(
        MODELS / "lightgbm_model.joblib"
    ),
    "XGBoost": joblib.load(
        MODELS / "xgboost_model.joblib"
    )
}

excluded = [
    "origin_timestamp",
    "forecast_timestamp",
    "target"
]

features = [
    col for col in df.columns
    if col not in excluded
]

demand_lookup = raw.set_index(
    "Timestamp"
)["Demand (MW)"]


def get_metrics(actual, predicted):

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "MAPE": np.mean(
            np.abs((actual - predicted) / actual)
        ) * 100
    }


# -----------------------------------------
# 1. DEMAND DISTRIBUTION
# -----------------------------------------

print("\nDEMAND DISTRIBUTION BY PERIOD")
print("=" * 65)

for name, subset in splits.items():

    actual = (
        subset[
            ["forecast_timestamp", "target"]
        ]
        .drop_duplicates("forecast_timestamp")
        ["target"]
    )

    print(f"\n{name}")
    print(actual.describe().round(2).to_string())


# -----------------------------------------
# 2. HORIZON-WISE EVALUATION
# -----------------------------------------

results = []

for split_name in ["Validation", "Testing"]:

    subset = splits[split_name]

    X = subset[features]
    y = subset["target"].to_numpy()

    predictions = {
        "Seasonal Naive": (
            subset["forecast_timestamp"]
            - pd.Timedelta(hours=24)
        ).map(demand_lookup).to_numpy()
    }

    for model_name, model in models.items():
        predictions[model_name] = model.predict(X)

    for model_name, pred in predictions.items():

        for horizon in range(1, 25):

            mask = (
                subset["horizon"].to_numpy() == horizon
            )

            metrics = get_metrics(
                y[mask],
                pred[mask]
            )

            results.append({
                "Split": split_name,
                "Model": model_name,
                "Horizon": horizon,
                **metrics
            })


results_df = pd.DataFrame(results)

results_df.to_csv(
    "reports/horizon_diagnostics.csv",
    index=False
)


# -----------------------------------------
# 3. HORIZON COMPARISON
# -----------------------------------------

for split_name in ["Validation", "Testing"]:

    print(f"\n{split_name.upper()} HORIZON RESULTS")
    print("=" * 65)

    pivot = results_df[
        results_df["Split"] == split_name
    ].pivot(
        index="Horizon",
        columns="Model",
        values="MAE"
    )

    pivot["LGBM_vs_Baseline"] = (
        pivot["LightGBM"] - pivot["Seasonal Naive"]
    )

    print(pivot.round(2).to_string())

    wins = (
        pivot["LGBM_vs_Baseline"] < 0
    ).sum()

    print(
        "\nLightGBM wins:",
        wins,
        "/ 24 horizons"
    )

print("\nDIAGNOSTICS COMPLETED")
