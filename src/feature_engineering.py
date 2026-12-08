
import pandas as pd
import numpy as np
from pathlib import Path

INPUT_FILE = Path("data/processed/grid_demand_clean.csv")
OUTPUT_FILE = Path("data/processed/gridpulse_supervised.parquet")

TARGET = "Demand (MW)"

LAG_HOURS = [1, 2, 3, 24, 48, 72, 168, 336]
ROLLING_WINDOWS = [24, 168]
FORECAST_HORIZONS = range(1, 25)


def create_features():

    print("\nGRIDPULSE-IN | FEATURE ENGINEERING")
    print("=" * 60)

    # Load cleaned data
    df = pd.read_csv(INPUT_FILE, parse_dates=["Timestamp"])

    df = df.sort_values("Timestamp").reset_index(drop=True)

    demand = df[TARGET]
    timestamps = df["Timestamp"]

    # Validate hourly frequency
    if not timestamps.diff().dropna().eq(
        pd.Timedelta(1, unit="h")
    ).all():
        raise ValueError("Dataset is not continuous hourly data.")

    if demand.isna().any():
        raise ValueError("Missing demand values detected.")

    # Create historical demand features
    features = pd.DataFrame(index=df.index)

    # Demand at forecast origin
    features["demand_at_origin"] = demand

    # Lag features
    for lag in LAG_HOURS:
        features[f"demand_lag_{lag}h"] = demand.shift(lag)

    # Rolling statistics
    for window in ROLLING_WINDOWS:

        features[f"rolling_mean_{window}h"] = (
            demand.rolling(window=window).mean()
        )

    features["rolling_std_24h"] = (
        demand.rolling(window=24).std()
    )

    # Generate 24 forecast horizons
    datasets = []

    for horizon in FORECAST_HORIZONS:

        future_timestamp = (
            timestamps + pd.Timedelta(horizon, unit="h")
        )

        # Calendar features describe the target hour
        hour = future_timestamp.dt.hour
        day_of_week = future_timestamp.dt.dayofweek
        day_of_year = future_timestamp.dt.dayofyear

        future_features = features.copy()

        future_features["origin_timestamp"] = timestamps
        future_features["forecast_timestamp"] = future_timestamp

        future_features["horizon"] = horizon

        future_features["hour"] = hour
        future_features["day_of_week"] = day_of_week
        future_features["day_of_month"] = future_timestamp.dt.day
        future_features["month"] = future_timestamp.dt.month

        future_features["is_weekend"] = (
            day_of_week >= 5
        ).astype(int)

        # Cyclical calendar encoding
        future_features["hour_sin"] = np.sin(
            2 * np.pi * hour / 24
        )

        future_features["hour_cos"] = np.cos(
            2 * np.pi * hour / 24
        )

        future_features["day_sin"] = np.sin(
            2 * np.pi * day_of_week / 7
        )

        future_features["day_cos"] = np.cos(
            2 * np.pi * day_of_week / 7
        )

        future_features["year_sin"] = np.sin(
            2 * np.pi * (day_of_year - 1) / 365.25
        )

        future_features["year_cos"] = np.cos(
            2 * np.pi * (day_of_year - 1) / 365.25
        )

        # Actual demand at the future timestamp
        future_features["target"] = demand.shift(-horizon)

        datasets.append(future_features)

    # Combine all forecast horizons
    supervised_df = pd.concat(
        datasets,
        ignore_index=True
    )

    # Remove rows without sufficient historical or future data
    supervised_df = supervised_df.dropna().reset_index(drop=True)

    # Save dataset
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    supervised_df.to_parquet(
        OUTPUT_FILE,
        index=False
    )

    # Summary
    print("\nFEATURE ENGINEERING SUMMARY")
    print("-" * 60)

    print("Original observations:", len(df))
    print("Forecast horizons:", len(FORECAST_HORIZONS))
    print("Total supervised samples:", len(supervised_df))

    print("\nFeature columns:")
    print([
        col for col in supervised_df.columns
        if col not in [
            "origin_timestamp",
            "forecast_timestamp",
            "target"
        ]
    ])

    print("\nHorizon distribution:")
    print(supervised_df["horizon"].value_counts().sort_index())

    print("\nFinal dataset shape:", supervised_df.shape)

    print("\nSample records:")
    print(supervised_df.head(5).to_string(index=False))

    print("\nSaved:", OUTPUT_FILE)
    print("\nFEATURE ENGINEERING COMPLETED")

    return supervised_df


if __name__ == "__main__":
    create_features()
