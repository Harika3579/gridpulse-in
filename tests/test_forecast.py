
import numpy as np
import pandas as pd
import pytest

from src.forecast import generate_forecast, FEATURE_COLUMNS


class FakeModel:
    """A lightweight model substitute for testing."""

    feature_name_ = FEATURE_COLUMNS

    def predict(self, X):
        assert list(X.columns) == self.feature_name_
        return np.zeros(len(X))


@pytest.fixture
def historical_data():
    timestamps = pd.date_range(
        start="2025-01-01 00:00:00",
        periods=400,
        freq="h",
    )

    return pd.DataFrame({
        "Timestamp": timestamps,
        "Demand (MW)": np.arange(1000, 1400, dtype=float),
    })


@pytest.fixture
def fake_model():
    return FakeModel()


def test_forecast_generates_24_hours(historical_data, fake_model):
    result = generate_forecast(historical_data, fake_model)

    assert len(result) == 24
    assert result["horizon"].tolist() == list(range(1, 25))


def test_forecast_timestamps_are_hourly(historical_data, fake_model):
    result = generate_forecast(historical_data, fake_model)

    differences = result["forecast_timestamp"].diff().dropna()

    assert (differences == pd.Timedelta(1, unit="h")).all()


def test_forecast_origin_is_last_observation(historical_data, fake_model):
    result = generate_forecast(historical_data, fake_model)

    expected_origin = historical_data["Timestamp"].max()

    assert (result["origin_timestamp"] == expected_origin).all()


def test_seasonal_naive_baseline_is_correct(historical_data, fake_model):
    result = generate_forecast(historical_data, fake_model)

    last_timestamp = historical_data["Timestamp"].max()
    expected_baseline = historical_data.set_index("Timestamp")["Demand (MW)"]

    for _, row in result.iterrows():
        expected_timestamp = row["forecast_timestamp"] - pd.Timedelta(24, unit="h")

        assert row["seasonal_naive"] == expected_baseline.loc[expected_timestamp]


def test_zero_residual_keeps_seasonal_baseline(
    historical_data, fake_model
):
    result = generate_forecast(historical_data, fake_model)

    assert np.allclose(result["predicted_residual_mw"], 0)
    assert np.allclose(
        result["forecast_demand_mw"],
        result["seasonal_naive"],
    )


def test_forecast_rejects_insufficient_history(fake_model):
    timestamps = pd.date_range(
        "2025-01-01",
        periods=336,
        freq="h",
    )

    df = pd.DataFrame({
        "Timestamp": timestamps,
        "Demand (MW)": np.ones(336),
    })

    with pytest.raises(ValueError, match="337"):
        generate_forecast(df, fake_model)


def test_forecast_rejects_duplicate_timestamps(
    historical_data, fake_model
):
    df = pd.concat(
        [historical_data, historical_data.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="Duplicate"):
        generate_forecast(df, fake_model)


def test_forecast_rejects_missing_hour(historical_data, fake_model):
    df = historical_data.drop(index=100)

    with pytest.raises(ValueError, match="continuous hourly"):
        generate_forecast(df, fake_model)


def test_forecast_rejects_missing_demand(historical_data, fake_model):
    df = historical_data.copy()
    df.loc[200, "Demand (MW)"] = np.nan

    with pytest.raises(ValueError, match="missing demand"):
        generate_forecast(df, fake_model)


def test_forecast_rejects_missing_required_column(fake_model):
    df = pd.DataFrame({
        "Timestamp": pd.date_range(
            "2025-01-01",
            periods=400,
            freq="h",
        )
    })

    with pytest.raises(ValueError, match="Timestamp and Demand"):
        generate_forecast(df, fake_model)
