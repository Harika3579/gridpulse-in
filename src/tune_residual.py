
import json
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit, ParameterSampler
from sklearn.metrics import mean_absolute_error


DATA = Path("data/processed/gridpulse_supervised.parquet")
RAW = Path("data/processed/grid_demand_clean.csv")

RESULTS_CSV = Path("reports/hyperparameter_search.csv")
RESULTS_JSON = Path("reports/best_hyperparameters.json")

RANDOM_STATE = 42
N_ITER = 12
N_SPLITS = 3


def main():

    print("\nGRIDPULSE-IN | LIGHTGBM HYPERPARAMETER TUNING")
    print("=" * 60)

    df = pd.read_parquet(DATA)
    raw = pd.read_csv(RAW, parse_dates=["Timestamp"])

    # Reconstruct the original chronological training period
    origins = pd.DatetimeIndex(
        df["origin_timestamp"].drop_duplicates()
    ).sort_values()

    train_cut = origins[int(len(origins) * 0.70)]

    train = df[
        df["origin_timestamp"] < train_cut
    ].copy()

    # Construct the seasonal-naive baseline
    demand_lookup = raw.set_index("Timestamp")["Demand (MW)"]

    baseline_timestamps = (
        train["forecast_timestamp"] - pd.Timedelta(24,unit = "h")
    )

    train["seasonal_naive"] = baseline_timestamps.map(
        demand_lookup
    )

    if train["seasonal_naive"].isna().any():
        raise ValueError("Missing seasonal-naive baseline values.")

    # LightGBM learns the correction to the baseline
    train["residual_target"] = (
        train["target"] - train["seasonal_naive"]
    )

    excluded = [
        "origin_timestamp",
        "forecast_timestamp",
        "target",
        "residual_target",
        "seasonal_naive",
    ]

    features = [
        col for col in train.columns
        if col not in excluded
    ]

    unique_origins = pd.DatetimeIndex(
        train["origin_timestamp"].drop_duplicates()
    ).sort_values()

    # Search space
    param_distributions = {
        "n_estimators": [400, 700, 1000],
        "learning_rate": [0.02, 0.03, 0.05],
        "num_leaves": [15, 31, 47],
        "max_depth": [-1, 8, 12],
        "min_child_samples": [20, 40, 60],
        "subsample": [0.8, 0.9, 1.0],
        "colsample_bytree": [0.8, 0.9, 1.0],
        "reg_lambda": [0.5, 1.0, 5.0],
    }

    candidates = list(
        ParameterSampler(
            param_distributions,
            n_iter=N_ITER,
            random_state=RANDOM_STATE,
        )
    )

    # Keep all 24 horizons from an origin in the same fold.
    # A 24-origin gap prevents overlap across forecast windows.
    splitter = TimeSeriesSplit(
        n_splits=N_SPLITS,
        gap=24,
    )

    results = []

    print("Training rows:", len(train))
    print("Features:", len(features))
    print("Parameter combinations:", N_ITER)
    print("Time-series folds:", N_SPLITS)

    for candidate_number, params in enumerate(candidates, 1):

        fold_scores = []

        print(
            f"\nCombination {candidate_number}/{N_ITER}: "
            f"{params}"
        )

        for fold_number, (train_idx, val_idx) in enumerate(
            splitter.split(unique_origins), 1
        ):

            fold_train_origins = unique_origins[train_idx]
            fold_val_origins = unique_origins[val_idx]

            fold_train = train[
                train["origin_timestamp"].isin(
                    fold_train_origins
                )
            ]

            fold_val = train[
                train["origin_timestamp"].isin(
                    fold_val_origins
                )
            ]
            model = lgb.LGBMRegressor(
                objective="regression",
                random_state=RANDOM_STATE,
                n_jobs=1,
                verbosity=-1,
                subsample_freq=1,
                **params,
            )

            model.fit(
                fold_train[features],
                fold_train["residual_target"],
            )

            residual_predictions = model.predict(
                fold_val[features]
            )

            final_predictions = (
                fold_val["seasonal_naive"].to_numpy()
                + residual_predictions
            )

            score = mean_absolute_error(
                fold_val["target"],
                final_predictions,
            )

            fold_scores.append(score)

            print(
                f"  Fold {fold_number} MAE: {score:.2f} MW"
            )

        mean_score = float(np.mean(fold_scores))

        results.append({
            "combination": candidate_number,
            "mean_cv_mae": mean_score,
            **params,
        })

        print(f"  Mean CV MAE: {mean_score:.2f} MW")

    results_df = pd.DataFrame(results).sort_values(
        "mean_cv_mae"
    )

    best_row = results_df.iloc[0]

    best_params = {
        key: int(best_row[key])
        if key in ["n_estimators", "num_leaves",
                   "max_depth", "min_child_samples"]
        else float(best_row[key])
        for key in param_distributions
    }

    RESULTS_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(RESULTS_CSV, index=False)

    with open(RESULTS_JSON, "w") as file:
        json.dump({
            "best_params": best_params,
            "best_cv_mae_mw": float(best_row["mean_cv_mae"]),
            "search_iterations": N_ITER,
            "time_series_folds": N_SPLITS,
        }, file, indent=4)

    print("\n" + "=" * 60)
    print("BEST HYPERPARAMETERS")
    print(best_params)
    print(f"Best CV MAE: {best_row['mean_cv_mae']:.2f} MW")

    print("\nSaved:")
    print(RESULTS_CSV)
    print(RESULTS_JSON)


if __name__ == "__main__":
    main()
