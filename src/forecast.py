
import joblib
import numpy as np
import pandas as pd

from pathlib import Path


RAW = Path("data/processed/grid_demand_clean.csv")
MODEL_PATH = Path("models/lightgbm_residual_model.joblib")
OUTPUT = Path("reports/next_24h_forecast.csv")

FEATURE_COLUMNS = [
    "demand_at_origin",
    "demand_lag_1h",
    "demand_lag_2h",
    "demand_lag_3h",
    "demand_lag_24h",
    "demand_lag_48h",
    "demand_lag_72h",
    "demand_lag_168h",
    "demand_lag_336h",
    "rolling_mean_24h",
    "rolling_mean_168h",
    "rolling_std_24h",
    "horizon",
    "hour",
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "year_sin",
    "year_cos",
    "seasonal_naive",
]


def generate_forecast(df, model):
    """Generate 24 hourly forecasts using the trained residual model."""

    required_columns = ["Timestamp", "Demand (MW)"]

    if not all(col in df.columns for col in required_columns):
        raise ValueError("Input data must contain Timestamp and Demand (MW).")

    df = df.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df["Demand (MW)"] = pd.to_numeric(df["Demand (MW)"], errors="coerce")

    if df[required_columns].isna().any().any():
        raise ValueError("Invalid timestamps or missing demand values.")

    df = df.sort_values("Timestamp").reset_index(drop=True)

    if df["Timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps found.")

    if len(df) < 337:
        raise ValueError("At least 337 hourly observations are required.")

    timestamps = pd.DatetimeIndex(df["Timestamp"])
    demand = pd.Series(
        df["Demand (MW)"].to_numpy(dtype=float),
        index=timestamps,
    )

    if not timestamps.is_monotonic_increasing:
        raise ValueError("Timestamps must be chronological.")

    if not (
        timestamps.to_series().diff().dropna()
        == pd.Timedelta(1, unit="h")
    ).all():
        raise ValueError("Historical data must have continuous hourly timestamps.")

    origin = timestamps[-1]
    history = demand.loc[:origin]

    features = {
        "demand_at_origin": history.iloc[-1],
        "demand_lag_1h": history.iloc[-2],
        "demand_lag_2h": history.iloc[-3],
        "demand_lag_3h": history.iloc[-4],
        "demand_lag_24h": history.iloc[-25],
        "demand_lag_48h": history.iloc[-49],
        "demand_lag_72h": history.iloc[-73],
        "demand_lag_168h": history.iloc[-169],
        "demand_lag_336h": history.iloc[-337],
        "rolling_mean_24h": history.iloc[-24:].mean(),
        "rolling_mean_168h": history.iloc[-168:].mean(),
        "rolling_std_24h": history.iloc[-24:].std(),
    }

    forecast_rows = []

    for horizon in range(1, 25):
        forecast_timestamp = origin + pd.Timedelta(horizon, unit="h")
        baseline_timestamp = forecast_timestamp - pd.Timedelta(24, unit="h")

        seasonal_naive = demand.get(baseline_timestamp)

        if pd.isna(seasonal_naive):
            raise ValueError(
                f"Missing baseline demand at {baseline_timestamp}"
            )

        hour = forecast_timestamp.hour
        day_of_week = forecast_timestamp.dayofweek
        day_of_year = forecast_timestamp.dayofyear

        row = {
            **features,
            "horizon": horizon,
            "hour": hour,
            "day_of_week": day_of_week,
            "day_of_month": forecast_timestamp.day,
            "month": forecast_timestamp.month,
            "is_weekend": int(day_of_week >= 5),
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
            "day_sin": np.sin(2 * np.pi * day_of_week / 7),
            "day_cos": np.cos(2 * np.pi * day_of_week / 7),
            "year_sin": np.sin(2 * np.pi * (day_of_year - 1) / 365.25),
            "year_cos": np.cos(2 * np.pi * (day_of_year - 1) / 365.25),
            "seasonal_naive": seasonal_naive,
        }

        forecast_rows.append({
            "origin_timestamp": origin,
            "forecast_timestamp": forecast_timestamp,
            "horizon": horizon,
            **row,
        })

    forecast_df = pd.DataFrame(forecast_rows)

    feature_names = model.feature_name_
    X_forecast = forecast_df[feature_names]

    if X_forecast.isna().any().any():
        raise ValueError("Missing values found in forecast features.")

    predicted_residual = model.predict(X_forecast)

    forecast_df["predicted_residual_mw"] = predicted_residual
    forecast_df["forecast_demand_mw"] = (
        forecast_df["seasonal_naive"] + predicted_residual
    )

    return forecast_df


def save_forecast(forecast_df, output_file=OUTPUT):
    """Save the forecast results to CSV."""

    output_file.parent.mkdir(parents=True, exist_ok=True)

    output_columns = [
        "origin_timestamp",
        "forecast_timestamp",
        "horizon",
        "seasonal_naive",
        "predicted_residual_mw",
        "forecast_demand_mw",
    ]

    forecast_df[output_columns].to_csv(output_file, index=False)


def main():
    df = pd.read_csv(RAW, parse_dates=["Timestamp"])
    model = joblib.load(MODEL_PATH)

    forecast_df = generate_forecast(df, model)
    save_forecast(forecast_df)

    output_columns = [
        "origin_timestamp",
        "forecast_timestamp",
        "horizon",
        "seasonal_naive",
        "predicted_residual_mw",
        "forecast_demand_mw",
    ]

    origin = forecast_df["origin_timestamp"].iloc[0]

    print("\nGRIDPULSE-IN: NEXT 24-HOUR DEMAND FORECAST")
    print("=" * 75)
    print("Forecast origin:", origin)
    print(
        "Forecast period:",
        forecast_df["forecast_timestamp"].min(),
        "to",
        forecast_df["forecast_timestamp"].max(),
    )

    print("\nFORECAST RESULTS")
    print("=" * 75)
    print(forecast_df[output_columns].round(2).to_string(index=False))

    peak = forecast_df.loc[forecast_df["forecast_demand_mw"].idxmax()]

    print("\nPEAK DEMAND")
    print("=" * 75)
    print("Expected peak:", round(peak["forecast_demand_mw"], 2), "MW")
    print("Expected time:", peak["forecast_timestamp"])
    print("\nSaved forecast to:", OUTPUT)


if __name__ == "__main__":
    main()
