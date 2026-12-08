# GridPulse-IN: Next 24-Hour Electricity Demand Forecasting

![Tests](https://github.com/Harika3579/GridPulse-IN/actions/workflows/tests.yml/badge.svg)

**GridPulse-IN** is a machine learning project that forecasts electricity demand for the next 24 hours using historical hourly electricity demand data.

The project combines time-series feature engineering, a Seasonal Naive baseline, and a LightGBM residual learning model to improve short-term demand forecasting.

## Table of Contents

- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Dataset](#dataset)
- [System Architecture](#system-architecture)
- [Methodology](#methodology)
- [Model Evaluation](#model-evaluation)
- [Dashboard](#dashboard)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Installation and Execution](#installation-and-execution)
- [Automated Testing](#automated-testing)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Author](#author)

## Problem Statement

Electricity demand fluctuates throughout the day due to time-dependent consumption patterns, consumer behavior, weather conditions, and other influencing factors.

Short-term demand forecasting can help electricity grid operators anticipate demand and support generation and supply planning.

This project investigates whether a machine learning model can improve upon a simple seasonal forecasting approach by learning patterns in historical electricity demand.

## Project Objectives

- Analyze historical hourly electricity demand.
- Develop a structured preprocessing and feature engineering pipeline.
- Generate forecasts for 24 future hourly intervals.
- Establish a Seasonal Naive forecasting baseline.
- Develop a LightGBM residual learning model.
- Evaluate performance using chronological validation and held-out test datasets.
- Build an interactive Streamlit dashboard for forecast visualization and evaluation.
- Implement automated testing using Pytest and GitHub Actions.

## Dataset

The project uses historical electricity demand data stored in an Excel workbook.

| Attribute | Details |
|---|---|
| File format | Excel |
| Frequency | Hourly |
| Valid observations | 12,984 |
| Start date | January 1, 2024 |
| End date | June 24, 2025 |
| Target variable | Electricity Demand (MW) |
| Forecast horizon | 24 hours |

**Raw dataset filename:** `January 2024- June 2025.xlsx`

The workbook contains timestamp, demand, wind, solar, and total generation measurements. The current forecasting model uses historical electricity demand as its prediction input.

The dataset is historical and does not represent live electricity demand.

## System Architecture

```mermaid
flowchart TD
    A["Raw Excel Dataset"] --> B["Data Preprocessing"]
    B --> C["Clean Hourly Demand Data"]
    C --> D["Feature Engineering"]
    D --> E["Lag Features"]
    D --> F["Rolling Statistics"]
    D --> G["Calendar and Cyclical Features"]
    E --> H["Supervised Learning Dataset"]
    F --> H
    G --> H
    H --> I["Chronological Data Splitting"]
    I --> J["Seasonal Naive Baseline"]
    I --> K["LightGBM Residual Model"]
    J --> L["Baseline Forecast"]
    K --> M["Predicted Residual"]
    L --> N["Final 24-Hour Forecast"]
    M --> N
    N --> O["Forecast CSV"]
    N --> P["Streamlit Dashboard"]
    
    Q["Pytest Test Suite"] --> R["GitHub Actions CI"]
```

## Methodology

### 1. Data Preprocessing

The preprocessing pipeline performs:

- Excel data loading.
- Timestamp parsing and validation.
- Numeric conversion of measurement columns.
- Removal of invalid metadata/header rows.
- Duplicate timestamp detection.
- Missing hourly observation validation.
- Chronological sorting.
- Saving the cleaned dataset.

The resulting dataset contains 12,984 valid hourly observations.

### 2. Feature Engineering

The project transforms the time-series data into a supervised learning dataset.

**Lag features**

Historical demand values are extracted at the following intervals:

`1, 2, 3, 24, 48, 72, 168, 336 hours`

**Rolling statistics**

- 24-hour rolling mean.
- 168-hour rolling mean.
- 24-hour rolling standard deviation.

**Calendar features**

- Hour of day.
- Day of week.
- Day of month.
- Month.
- Weekend indicator.

**Cyclical time encoding**

Sine and cosine transformations represent recurring time patterns such as:

- Hour of day.
- Day of week.
- Month of year.

**Forecast horizon**

The model incorporates the forecast horizon to distinguish between the 24 future prediction intervals.

The resulting supervised dataset contains 303,252 rows and 27 columns, including timestamps and the target variable.

### 3. Chronological Data Splitting

Since the project deals with time-series forecasting, observations are divided chronologically rather than randomly.

The splitting strategy uses:

- 70% for training.
- 15% for validation.
- Remaining observations for final testing.
- A 24-hour embargo between dataset splits to reduce temporal leakage.

The final test set is kept separate from model selection and validation-based decisions.

### 4. Seasonal Naive Baseline

A Seasonal Naive model is established as the baseline.

For each forecast timestamp, it uses electricity demand from the corresponding hour of the previous day.

This provides a simple benchmark for evaluating whether the machine learning model adds predictive value.

### 5. LightGBM Residual Learning

Instead of directly predicting electricity demand, the LightGBM model learns the residual between actual demand and the Seasonal Naive prediction.

The final forecast is calculated as:

**Final Forecast = Seasonal Naive Prediction + Predicted Residual**

This approach allows the model to learn corrections to the daily seasonal pattern.

## Model Evaluation

The models are evaluated using three regression metrics:

- **MAE (Mean Absolute Error):** Average absolute prediction error.
- **RMSE (Root Mean Squared Error):** Penalizes larger prediction errors more heavily.
- **MAPE (Mean Absolute Percentage Error):** Measures average absolute percentage error.

### Validation Results

| Metric | Seasonal Naive | Residual LightGBM |
|---|---:|---:|
| MAE (MW) | 4,837.60 | 3,407.48 |
| RMSE (MW) | 7,740.73 | 6,297.90 |
| MAPE | 2.52% | 1.80% |

**Validation MAE improvement: 29.56%**

### Held-Out Test Results

| Metric | Seasonal Naive | Residual LightGBM |
|---|---:|---:|
| MAE (MW) | 6,585.94 | 4,996.61 |
| RMSE (MW) | 8,990.88 | 6,914.37 |
| MAPE | 3.30% | 2.51% |

**Held-out test MAE improvement: 24.13%**

The residual LightGBM model outperformed the Seasonal Naive baseline on the held-out test set.

It also achieved lower MAE across all 24 forecast horizons in the test evaluation.

These results describe performance on the available historical dataset and do not guarantee future forecasting accuracy.

## Dashboard

The project includes an interactive Streamlit dashboard for exploring forecasts and model performance.

Dashboard features:

- Next 24-hour electricity demand forecast.
- Comparison between the residual model and Seasonal Naive baseline.
- Historical electricity demand visualization.
- Selectable historical date ranges.
- Validation and held-out test performance metrics.
- Horizon-wise model evaluation.
- Forecast data table.
- CSV forecast download.

**Note:** The dashboard uses historical data ending June 24, 2025. Its forecast is a historical-data demonstration, not a live electricity demand forecast.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | LightGBM, Scikit-learn |
| Data Visualization | Matplotlib, Plotly |
| Dashboard | Streamlit |
| Data Storage | CSV, Parquet, Excel |
| Model Persistence | Joblib |
| Testing | Pytest |
| CI/CD | GitHub Actions |
| Version Control | Git, GitHub |

## Project Structure

```text
GridPulse-IN/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── train_residual.py
│   ├── evaluate.py
│   ├── evaluate_residual.py
│   └── forecast.py
│
├── models/
│
├── reports/
│
├── dashboard/
│   └── app.py
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_feature_engineering.py
│   └── test_forecast.py
│
├── .github/
│   └── workflows/
│       └── tests.yml
│
├── requirements.txt
├── config.py
├── .gitignore
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/Harika3579/GridPulse-IN.git
cd GridPulse-IN
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add the raw dataset

Place the Excel workbook inside:

```text
data/raw/January 2024- June 2025.xlsx
```

### 4. Run preprocessing

```bash
python -m src.preprocessing
```

### 5. Run feature engineering

```bash
python -m src.feature_engineering
```

### 6. Generate forecasts

After generating the trained model and required artifacts, run:

```bash
python -m src.forecast
```

### 7. Launch the dashboard

After generating the required forecast and report files, run:

```bash
streamlit run dashboard/app.py
```

## Automated Testing

The project includes 19 automated tests covering:

| Test Module | Coverage |
|---|---|
| `test_preprocessing.py` | Data cleaning, duplicate detection, missing hours and invalid numeric values |
| `test_feature_engineering.py` | Forecast horizons, lag features, target mapping and input validation |
| `test_forecast.py` | Forecast generation, timestamps, baseline calculation and input validation |

Run the complete test suite:

```bash
pytest -v
```

**Current test status: 19 passed, 0 warnings.**

### Continuous Integration

GitHub Actions automatically executes the test suite on:

- Code pushes.
- Pull requests.
- Manual workflow dispatch.

This helps detect regressions when project code changes.

## Limitations

- The dataset ends on June 24, 2025.
- The current project does not use live electricity demand feeds.
- Weather forecasts are not included as model inputs.
- The model relies primarily on historical demand and time-based features.
- Forecasting performance may vary with changes in electricity consumption patterns and operating conditions.

## Future Improvements

- Incorporate weather variables such as temperature, humidity and rainfall.
- Experiment with additional time-series forecasting approaches.
- Investigate regional electricity demand forecasting.
- Improve model monitoring and error analysis.
- Explore automated data ingestion and updated forecasting pipelines.
- Evaluate performance on more recent electricity demand datasets.

## Author

**R. Harika**

B.Tech – Artificial Intelligence and Machine Learning

GitHub: [Harika3579](https://github.com/Harika3579)

---

*GridPulse-IN is an academic and portfolio project exploring machine learning approaches to short-term electricity demand forecasting.*