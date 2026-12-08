
import numpy as np
import pandas as pd
import pytest

from src import feature_engineering


@pytest.fixture
def sample_demand_data():
    """Generate 400 continuous hourly demand observations."""
    timestamps = pd.date_range(
        start="2024-01-01 00:00:00",
        periods=400,
        freq="h"
    )

    demand = 100000 + np.arange(400) * 10

    return pd.DataFrame({
        "Timestamp": timestamps,
        "Demand (MW)": demand
    })


def run_feature_engineering(data, tmp_path, monkeypatch):
    input_file = tmp_path / "grid_demand_clean.csv"
    output_file = tmp_path / "gridpulse_supervised.parquet"

    data.to_csv(input_file, index=False)

    monkeypatch.setattr(
        feature_engineering,
        "INPUT_FILE",
        input_file
    )

    monkeypatch.setattr(
        feature_engineering,
        "OUTPUT_FILE",
        output_file
    )

    result = feature_engineering.create_features()

    return result, output_file


def test_feature_engineering_creates_24_horizons(
    tmp_path, monkeypatch, sample_demand_data
):
    result, output_file = run_feature_engineering(
        sample_demand_data,
        tmp_path,
        monkeypatch
    )

    assert set(result["horizon"].unique()) == set(range(1, 25))
    assert result["target"].notna().all()

    assert len(result.columns) == 27
    assert output_file.exists()


def test_lag_and_target_features_are_correct(
    tmp_path, monkeypatch, sample_demand_data
):
    result, _ = run_feature_engineering(
        sample_demand_data,
        tmp_path,
        monkeypatch
    )

    # First valid origin is at index 336 because
    # the model requires a 336-hour historical lag.
    row = result[
        (result["horizon"] == 1) &
        (result["origin_timestamp"] == pd.Timestamp("2024-01-15 00:00:00"))
    ].iloc[0]

    assert row["demand_at_origin"] == 103360
    assert row["demand_lag_1h"] == 103350
    assert row["target"] == 103370

    assert row["forecast_timestamp"] == pd.Timestamp(
        "2024-01-15 01:00:00"
    )


def test_feature_engineering_maps_24_hour_target_correctly(
    tmp_path, monkeypatch, sample_demand_data
):
    result, _ = run_feature_engineering(
        sample_demand_data,
        tmp_path,
        monkeypatch
    )

    row = result[
        (result["horizon"] == 24) &
        (result["origin_timestamp"] == pd.Timestamp("2024-01-15 00:00:00"))
    ].iloc[0]

    assert row["target"] == 103600
    assert row["forecast_timestamp"] == pd.Timestamp(
        "2024-01-16 00:00:00"
    )


def test_feature_engineering_rejects_missing_hour(
    tmp_path, monkeypatch, sample_demand_data
):
    broken_data = sample_demand_data.drop(index=100)

    input_file = tmp_path / "grid_demand_clean.csv"
    broken_data.to_csv(input_file, index=False)

    monkeypatch.setattr(
        feature_engineering,
        "INPUT_FILE",
        input_file
    )

    monkeypatch.setattr(
        feature_engineering,
        "OUTPUT_FILE",
        tmp_path / "output.parquet"
    )

    with pytest.raises(ValueError, match="not continuous hourly"):
        feature_engineering.create_features()


def test_feature_engineering_rejects_missing_demand(
    tmp_path, monkeypatch, sample_demand_data
):
    broken_data = sample_demand_data.copy()
    broken_data.loc[200, "Demand (MW)"] = np.nan

    input_file = tmp_path / "grid_demand_clean.csv"
    broken_data.to_csv(input_file, index=False)

    monkeypatch.setattr(
        feature_engineering,
        "INPUT_FILE",
        input_file
    )

    monkeypatch.setattr(
        feature_engineering,
        "OUTPUT_FILE",
        tmp_path / "output.parquet"
    )

    with pytest.raises(ValueError, match="Missing demand values"):
        feature_engineering.create_features()
