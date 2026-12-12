
import pandas as pd
import pytest

from src.dashboard_metrics import calculate_test_metrics


def test_test_metrics_are_calculated_correctly():
    predictions = pd.DataFrame({
        "actual_demand": [100, 200, 300],
        "seasonal_naive_prediction": [110, 220, 330],
        "residual_lightgbm_prediction": [105, 210, 315],
    })

    metrics = calculate_test_metrics(predictions)

    assert metrics["baseline_mae"] == pytest.approx(20)
    assert metrics["model_mae"] == pytest.approx(10)
    assert metrics["mae_improvement_percent"] == pytest.approx(50)


def test_missing_prediction_column_is_rejected():
    predictions = pd.DataFrame({
        "actual_demand": [100, 200],
        "seasonal_naive_prediction": [110, 220],
    })

    with pytest.raises(ValueError, match="Missing columns"):
        calculate_test_metrics(predictions)


def test_zero_actual_demand_is_rejected():
    predictions = pd.DataFrame({
        "actual_demand": [0, 200],
        "seasonal_naive_prediction": [10, 220],
        "residual_lightgbm_prediction": [5, 210],
    })

    with pytest.raises(ValueError, match="cannot contain zero"):
        calculate_test_metrics(predictions)
