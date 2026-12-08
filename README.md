
# GridPulse-IN: Next 24-Hour Electricity Demand Forecasting

![Tests](https://github.com/Harika3579/GridPulse-IN/actions/workflows/tests.yml/badge.svg)

A machine learning project for forecasting India's electricity demand
over the next 24 hours using historical hourly demand data.

## Problem Statement

Electricity demand changes throughout the day due to time,
weather, consumer behavior, and other factors.

Accurate short-term demand forecasting can help grid operators
plan generation and manage electricity supply.

This project investigates whether a machine learning model
can improve upon a seasonal naive forecasting baseline.

## Project Architecture

```text
Raw Excel Data
      |
      v
Data Preprocessing
      |
      v
Feature Engineering
      |
      v
Chronological Data Splitting
      |
      v
Seasonal Naive Baseline
      |
      v
LightGBM Residual Model
      |
      v
24-Hour Forecast
      |
      v
Streamlit Dashboard
```

## Dataset

- Source format: Excel
- Frequency: Hourly
- Observations: 12,984
- Start: January 1, 2024
- End: June 24, 2025
- Target: Electricity demand (MW)

The dataset is historical and does not provide live electricity demand.

## Methodology

### 1. Data Preprocessing
- Timestamp parsing and validation
- Numeric conversion
- Duplicate timestamp detection
- Missing-hour validation
- Chronological sorting

### 2. Feature Engineering

Features include:

- Lag features: 1, 2, 3, 24, 48, 72, 168 and 336 hours
- Rolling mean: 24 and 168 hours
- Rolling standard deviation: 24 hours
- Calendar features
- Cyclical time encoding
- Forecast horizon

### 3. Forecasting Models

**Seasonal Naive Baseline**

Uses demand from the corresponding hour of the previous day.

**LightGBM Residual Model**

Predicts the correction to the seasonal naive forecast.

Final prediction:

Forecast = Seasonal Naive Prediction + Predicted Residual

## Model Evaluation

The model was evaluated using a chronological train-validation-test split.

### Validation Results

| Metric | Seasonal Naive | Residual LightGBM |
|---|---:|---:|
| MAE (MW) | 4,837.60 | 3,407.48 |
| RMSE (MW) | 7,740.73 | 6,297.90 |
| MAPE | 2.52% | 1.80% |

### Held-Out Test Results

| Metric | Seasonal Naive | Residual LightGBM |
|---|---:|---:|
| MAE (MW) | 6,585.94 | 4,996.61 |
| RMSE (MW) | 8,990.88 | 6,914.37 |
| MAPE | 3.30% | 2.51% |

**Test MAE improvement: 24.13%**

The residual model outperformed the seasonal naive baseline
on the held-out test set.

## Dashboard

The Streamlit dashboard provides:

- Next 24-hour forecast visualization
- Forecast comparison with seasonal baseline
- Historical demand analysis
- Model evaluation metrics
- Horizon-wise performance
- Forecast data download

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- LightGBM
- Matplotlib
- Plotly
- Streamlit
- Pytest
- GitHub Actions

## Automated Testing

The project includes 19 automated tests covering:

- Data preprocessing
- Feature engineering
- Forecast generation
- Input validation
- Forecast timestamp correctness

GitHub Actions runs the test suite automatically on pushes
and pull requests.

## Project Limitations

- Uses historical data ending June 24, 2025.
- Does not provide live electricity demand forecasts.
- The current forecasting model uses historical demand and
  time-based features, not weather forecasts.
- Model performance may change with different datasets
  and future demand patterns.

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Run preprocessing:

```bash
python -m src.preprocessing
```

Run feature engineering:

```bash
python -m src.feature_engineering
```

Run the dashboard:

```bash
streamlit run dashboard/app.py
```

## Author

**R. Harika**

B.Tech – Artificial Intelligence and Machine Learning
