
import numpy as np
import pandas as pd
import lightgbm as lgb

from sklearn.metrics import mean_absolute_error, mean_squared_error


LAG_HOURS = [1, 2, 3, 24, 48, 72, 168, 336]
MIN_HISTORY = 1000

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


def validate_dataset(df, timestamp_column, demand_column):
    """Validate and standardize an uploaded hourly demand dataset."""

    if timestamp_column == demand_column:
        raise ValueError("Timestamp and demand columns must be different.")

    missing = [
        col for col in [timestamp_column, demand_column]
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing selected columns: {missing}")

    data = df[[timestamp_column, demand_column]].copy()
    data.columns = ["Timestamp", "Demand (MW)"]

    data["Timestamp"] = pd.to_datetime(
        data["Timestamp"], errors="coerce"
    )
    data["Demand (MW)"] = pd.to_numeric(
        data["Demand (MW)"], errors="coerce"
    )

    if data.isna().any().any():
        raise ValueError(
            "Invalid timestamps or missing/non-numeric demand values found."
        )

    if not np.isfinite(data["Demand (MW)"]).all():
        raise ValueError("Demand values must be finite numbers.")

    if (data["Demand (MW)"] <= 0).any():
        raise ValueError("Electricity demand must be greater than zero.")

    data = data.sort_values("Timestamp").reset_index(drop=True)

    if data["Timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps found.")

    timestamps = pd.DatetimeIndex(data["Timestamp"])

    if not (
        timestamps.to_series().diff().dropna()
        == pd.Timedelta(hours=1)
    ).all():
        raise ValueError(
            "Data must contain continuous hourly timestamps. "
            "Missing or irregular hours are not supported."
        )

    if len(data) < MIN_HISTORY:
        raise ValueError(
            f"At least {MIN_HISTORY} hourly observations are required "
            f"for training and evaluation. Your dataset has {len(data)}."
        )

    return data


def create_supervised_data(data):
    """Create 24-horizon training data using historical demand features."""

    timestamps = pd.DatetimeIndex(data["Timestamp"])
    demand = data["Demand (MW)"].to_numpy(dtype=float)

    rows = []

    for origin_idx in range(336, len(data) - 24):
        origin = timestamps[origin_idx]

        history = demand[:origin_idx + 1]

        common_features = {
            "demand_at_origin": history[-1],
            "demand_lag_1h": history[-2],
            "demand_lag_2h": history[-3],
            "demand_lag_3h": history[-4],
            "demand_lag_24h": history[-25],
            "demand_lag_48h": history[-49],
            "demand_lag_72h": history[-73],
            "demand_lag_168h": history[-169],
            "demand_lag_336h": history[-337],
            "rolling_mean_24h": history[-24:].mean(),
            "rolling_mean_168h": history[-168:].mean(),
            "rolling_std_24h": history[-24:].std(),
        }

        for horizon in range(1, 25):
            target_idx = origin_idx + horizon
            forecast_timestamp = timestamps[target_idx]
            baseline_idx = target_idx - 24

            day_of_week = forecast_timestamp.dayofweek
            hour = forecast_timestamp.hour
            day_of_year = forecast_timestamp.dayofyear

            row = {
                **common_features,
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
                "year_sin": np.sin(
                    2 * np.pi * (day_of_year - 1) / 365.25
                ),
                "year_cos": np.cos(
                    2 * np.pi * (day_of_year - 1) / 365.25
                ),
                "seasonal_naive": demand[baseline_idx],
                "origin_timestamp": origin,
                "forecast_timestamp": forecast_timestamp,
                "target": demand[target_idx],
            }

            rows.append(row)

    supervised = pd.DataFrame(rows)

    if supervised.empty:
        raise ValueError("Not enough data to create training samples.")

    return supervised


def calculate_metrics(actual, predicted):
    """Calculate regression metrics."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAPE": float(
            np.mean(np.abs((actual - predicted) / actual)) * 100
        ),
    }


def train_custom_model(supervised):
    """Train, evaluate, and refit a dataset-specific residual model."""

    origins = (
        pd.DatetimeIndex(supervised["origin_timestamp"])
        .drop_duplicates()
        .sort_values()
    )

    if len(origins) < 100:
        raise ValueError(
            "Not enough training origins after feature engineering. "
            "Upload a longer dataset."
        )

    train_cut = origins[int(len(origins) * 0.70)]
    validation_cut = origins[int(len(origins) * 0.85)]
    embargo = pd.Timedelta(hours=24)

    train = supervised[
        supervised["origin_timestamp"] < train_cut
    ].copy()

    validation = supervised[
        (supervised["origin_timestamp"] >= train_cut + embargo)
        & (supervised["origin_timestamp"] < validation_cut)
    ].copy()

    test = supervised[
        supervised["origin_timestamp"] >= validation_cut + embargo
    ].copy()

    if train.empty or validation.empty or test.empty:
        raise ValueError(
            "The dataset is too short for chronological "
            "training, validation, and testing."
        )

    excluded = [
        "origin_timestamp",
        "forecast_timestamp",
        "target",
        "residual_target",
    ]

    features = [
        col for col in supervised.columns
        if col not in excluded
    ]

    for frame in [train, validation, test]:
        frame["residual_target"] = (
            frame["target"] - frame["seasonal_naive"]
        )

    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=1000,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )

    model.fit(
        train[features],
        train["residual_target"],
        eval_set=[
            (validation[features], validation["residual_target"])
        ],
        eval_metric="l1",
        callbacks=[
            lgb.early_stopping(100, verbose=False),
        ],
    )

    # Evaluate on untouched chronological test data.
    test_baseline = test["seasonal_naive"].to_numpy()
    test_actual = test["target"].to_numpy()

    test_residual = model.predict(test[features])
    test_prediction = test_baseline + test_residual

    baseline_metrics = calculate_metrics(
        test_actual, test_baseline
    )
    model_metrics = calculate_metrics(
        test_actual, test_prediction
    )

    improvement = (
        (baseline_metrics["MAE"] - model_metrics["MAE"])
        / baseline_metrics["MAE"]
    ) * 100

    # Refit a final model on all labelled observations.
    # Test metrics above remain based on the untouched test period.
    final_estimators = model.best_iteration_ or 1000

    final_model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=final_estimators,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )

    all_residuals = (
        supervised["target"] - supervised["seasonal_naive"]
    )

    final_model.fit(
        supervised[features],
        all_residuals,
    )

    metrics = {
        "baseline": baseline_metrics,
        "model": model_metrics,
        "mae_improvement_percent": float(improvement),
        "test_samples": int(len(test)),
        "training_samples": int(len(train)),
        "validation_samples": int(len(validation)),
        "best_iteration": int(final_estimators),
        "test_period_start": pd.Timestamp(
            test["forecast_timestamp"].min()
        ).isoformat(),
        "test_period_end": pd.Timestamp(
            test["forecast_timestamp"].max()
        ).isoformat(),
    }

    return final_model, metrics


def generate_custom_forecast(data, model):
    """Generate the next 24 hourly forecasts for an uploaded dataset."""

    timestamps = pd.DatetimeIndex(data["Timestamp"])
    demand = data["Demand (MW)"].to_numpy(dtype=float)

    origin = timestamps[-1]
    history = demand

    common_features = {
        "demand_at_origin": history[-1],
        "demand_lag_1h": history[-2],
        "demand_lag_2h": history[-3],
        "demand_lag_3h": history[-4],
        "demand_lag_24h": history[-25],
        "demand_lag_48h": history[-49],
        "demand_lag_72h": history[-73],
        "demand_lag_168h": history[-169],
        "demand_lag_336h": history[-337],
        "rolling_mean_24h": history[-24:].mean(),
        "rolling_mean_168h": history[-168:].mean(),
        "rolling_std_24h": history[-24:].std(),
    }

    rows = []

    for horizon in range(1, 25):
        forecast_timestamp = origin + pd.Timedelta(hours=horizon)
        baseline_timestamp = forecast_timestamp - pd.Timedelta(hours=24)

        baseline_idx = timestamps.get_indexer([baseline_timestamp])[0]

        if baseline_idx < 0:
            raise ValueError(
                f"Missing seasonal baseline at {baseline_timestamp}."
            )

        hour = forecast_timestamp.hour
        day_of_week = forecast_timestamp.dayofweek
        day_of_year = forecast_timestamp.dayofyear

        rows.append({
            **common_features,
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
            "year_sin": np.sin(
                2 * np.pi * (day_of_year - 1) / 365.25
            ),
            "year_cos": np.cos(
                2 * np.pi * (day_of_year - 1) / 365.25
            ),
            "seasonal_naive": demand[baseline_idx],
            "origin_timestamp": origin,
            "forecast_timestamp": forecast_timestamp,
        })

    forecast = pd.DataFrame(rows)
    X_forecast = forecast[FEATURE_COLUMNS]

    predicted_residual = model.predict(X_forecast)

    forecast["predicted_residual_mw"] = predicted_residual
    forecast["forecast_demand_mw"] = (
        forecast["seasonal_naive"] + predicted_residual
    )

    return forecast
