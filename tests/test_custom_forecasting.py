
import numpy as np
import pandas as pd
import pytest

from src.custom_forecasting import validate_dataset


@pytest.fixture
def valid_dataset():
    timestamps = pd.date_range(
        "2025-01-01",
        periods=1200,
        freq="h",
    )

    demand = 10000 + np.arange(1200) * 0.5

    return pd.DataFrame({
        "timestamp": timestamps,
        "demand": demand,
    })


def test_valid_dataset_is_accepted(valid_dataset):
    result = validate_dataset(
        valid_dataset,
        "timestamp",
        "demand",
    )

    assert len(result) == 1200
    assert list(result.columns) == [
        "Timestamp",
        "Demand (MW)",
    ]


def test_missing_hour_is_rejected(valid_dataset):
    invalid = valid_dataset.drop(index=100)

    with pytest.raises(ValueError, match="continuous hourly"):
        validate_dataset(invalid, "timestamp", "demand")


def test_duplicate_timestamp_is_rejected(valid_dataset):
    invalid = valid_dataset.copy()
    invalid.loc[1, "timestamp"] = invalid.loc[0, "timestamp"]

    with pytest.raises(ValueError, match="Duplicate timestamps"):
        validate_dataset(invalid, "timestamp", "demand")


def test_non_numeric_demand_is_rejected(valid_dataset):
    invalid = valid_dataset.copy()
    invalid["demand"] = invalid["demand"].astype(object)
    invalid.loc[10, "demand"] = "invalid"

    with pytest.raises(ValueError, match="Invalid timestamps"):
        validate_dataset(invalid, "timestamp", "demand")


def test_zero_demand_is_rejected(valid_dataset):
    invalid = valid_dataset.copy()
    invalid.loc[10, "demand"] = 0

    with pytest.raises(ValueError, match="greater than zero"):
        validate_dataset(invalid, "timestamp", "demand")


def test_insufficient_history_is_rejected(valid_dataset):
    invalid = valid_dataset.iloc[:500].copy()

    with pytest.raises(ValueError, match="At least 1000"):
        validate_dataset(invalid, "timestamp", "demand")
