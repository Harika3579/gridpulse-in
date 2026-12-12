
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def calculate_test_metrics(test_predictions):
    required = [
        "actual_demand",
        "seasonal_naive_prediction",
        "residual_lightgbm_prediction",
    ]

    missing = set(required) - set(test_predictions.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    actual = test_predictions["actual_demand"]

    if (actual == 0).any():
        raise ValueError("Actual demand cannot contain zero for MAPE.")

    baseline = test_predictions["seasonal_naive_prediction"]
    predicted = test_predictions["residual_lightgbm_prediction"]

    baseline_mae = mean_absolute_error(actual, baseline)
    model_mae = mean_absolute_error(actual, predicted)

    baseline_rmse = np.sqrt(mean_squared_error(actual, baseline))
    model_rmse = np.sqrt(mean_squared_error(actual, predicted))

    baseline_mape = np.mean(np.abs((actual - baseline) / actual)) * 100
    model_mape = np.mean(np.abs((actual - predicted) / actual)) * 100

    improvement = ((baseline_mae - model_mae) / baseline_mae) * 100

    return {
        "baseline_mae": baseline_mae,
        "model_mae": model_mae,
        "baseline_rmse": baseline_rmse,
        "model_rmse": model_rmse,
        "baseline_mape": baseline_mape,
        "model_mape": model_mape,
        "mae_improvement_percent": improvement,
    }
