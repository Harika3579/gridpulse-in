# GridPulse-IN: 24-Hour Electricity Demand Forecasting
## Live Demo
Check out the live application here: [View Live App](https://gridpulse-in-bqesxtdv45y8ewqwlssfvk.streamlit.app/)

![Tests](https://github.com/Harika3579/GridPulse-IN/actions/workflows/tests.yml/badge.svg)

**GridPulse-IN** is a machine learning application for short-term electricity demand forecasting. It combines time-series feature engineering, Seasonal Naive forecasting, and LightGBM residual learning to generate predictions for the next 24 hours.

The application supports two forecasting modes:

- **Indian Grid Forecast:** Forecasts electricity demand using a historical Indian electricity dataset.
- **Custom Dataset Forecast:** Allows users to upload their own hourly electricity-demand CSV, train a separate forecasting model, evaluate its performance, and generate a 24-hour forecast.

## Table of Contents

- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Forecasting Modes](#forecasting-modes)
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

Accurate short-term electricity demand forecasting can help grid operators anticipate demand and support generation and supply planning.

This project investigates whether machine learning models can improve upon a seasonal forecasting approach by learning patterns from historical electricity consumption data.

## Project Objectives

- Analyze historical hourly electricity demand.
- Develop a structured data preprocessing and feature engineering pipeline.
- Generate forecasts for 24 future hourly intervals.
- Establish a Seasonal Naive forecasting baseline.
- Develop a LightGBM residual learning model.
- Evaluate forecasting performance using chronological data splitting.
- Allow users to upload and forecast their own electricity-demand datasets.
- Compare machine learning predictions against a baseline model.
- Build an interactive Streamlit dashboard.
- Implement automated testing using Pytest and GitHub Actions.
- Optimize LightGBM hyperparameters using randomized search and time-series cross-validation.

## Forecasting Modes

GridPulse-IN provides two independent forecasting workflows.

### 1. Indian Grid Forecast

This mode uses a historical Indian electricity-demand dataset.

Features:

- Historical electricity-demand visualization.
- Next 24-hour demand forecast.
- Seasonal Naive and LightGBM residual model comparison.
- Validation and held-out test metrics.
- Forecast horizon analysis.
- Historical date-range selection.
- Forecast CSV download.

The original trained model and historical forecasting pipeline remain separate from the custom forecasting workflow.

### 2. Custom Dataset Forecast

This mode allows users to upload their own hourly electricity-demand data in CSV format.

**User workflow:**

1. Select Custom Dataset Forecast.
2. Upload an electricity-demand CSV file.
3. Select the timestamp column.
4. Select the electricity-demand column.
5. Validate the uploaded dataset.
6. Generate supervised time-series features.
7. Train and evaluate a LightGBM residual model.
8. Generate the next 24-hour forecast.
9. View forecast visualizations and evaluation metrics.
10. Download the forecast as a CSV file.

**Dataset requirements**

| Requirement | Description |
|---|---|
| File format | CSV |
| Timestamp | Valid timestamp column |
| Demand | Numeric electricity-demand column |
| Frequency | Continuous hourly observations |
| Minimum history | 1,000 observations |
| Demand values | Positive numerical values |
| Duplicate timestamps | Not allowed |
| Missing hourly intervals | Not allowed |

The application validates the uploaded dataset before model training. Invalid timestamps, non-numeric demand values, duplicate timestamps, missing hourly intervals, and insufficient historical observations are rejected.

Each uploaded dataset is processed independently. Its trained model and forecast do not overwrite the original Indian Grid forecasting artifacts.

The dashboard preserves generated results across Streamlit reruns using session state.

## Dataset

### Indian Grid Dataset

The original forecasting pipeline uses historical electricity-demand data stored in an Excel workbook.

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

### Custom Dataset

Users can supply their own hourly electricity-demand CSV files.

The custom forecasting workflow uses the selected timestamp and demand columns to perform validation, feature engineering, model training, evaluation, and forecasting.

Custom uploaded datasets are not required to have the same column names as the original Indian Grid dataset.

## System Architecture

### Indian Grid Forecast

```mermaid
flowchart TD
    A["Raw Excel Dataset"] --> B["Data Preprocessing"]
    B --> C["Clean Hourly Demand Data"]
    C --> D["Feature Engineering"]
    D --> E["Supervised Dataset"]
    E --> F["Chronological Data Split"]
    F --> G["Seasonal Naive Baseline"]
    F --> H["LightGBM Residual Model"]
    G --> I["Baseline Forecast"]
    H --> J["Predicted Residual"]
    I --> K["Final 24-Hour Forecast"]
    J --> K
    K --> L["Streamlit Dashboard"]
    K --> M["Forecast CSV"]
```

### Custom Dataset Forecast

```mermaid
flowchart TD
    A["User Uploads CSV"] --> B["Column Selection"]
    B --> C["Dataset Validation"]
    C --> D["Time-Series Feature Engineering"]
    D --> E["Supervised Dataset"]
    E --> F["Chronological Data Split"]
    F --> G["Seasonal Naive Baseline"]
    F --> H["LightGBM Residual Training"]
    G --> I["Baseline Evaluation"]
    H --> J["Model Evaluation"]
    I --> K["Performance Comparison"]
    J --> K
    K --> L["Final Model Training"]
    L --> M["Next 24-Hour Forecast"]
    M --> N["Streamlit Visualization"]
    M --> O["Downloadable CSV"]
```

## Methodology

### 1. Data Preprocessing

The original preprocessing pipeline performs:

- Excel data loading.
- Timestamp parsing and validation.
- Numeric conversion of measurement columns.
- Removal of invalid metadata/header rows.
- Duplicate timestamp detection.
- Missing hourly observation validation.
- Chronological sorting.
- Saving the cleaned dataset.

The resulting dataset contains 12,984 valid hourly observations.

The custom forecasting workflow performs its own CSV validation before feature generation.

### 2. Feature Engineering

The project transforms time-series observations into supervised learning datasets.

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

The original Indian Grid supervised dataset contains 303,252 rows and 27 columns, including timestamps and the target variable.

The custom forecasting workflow generates equivalent time-series features from the user's uploaded demand history.

### 3. Chronological Data Splitting

Since this project deals with time-series forecasting, observations are divided chronologically rather than randomly.

The original forecasting pipeline uses:

- 70% for training.
- 15% for validation.
- Remaining observations for final testing.
- A 24-hour embargo between dataset splits to reduce temporal leakage.

The custom forecasting workflow also uses chronological train, validation, and test partitions.

### 4. Seasonal Naive Baseline

A Seasonal Naive model is established as the baseline.

For each forecast timestamp, it uses electricity demand from the corresponding hour of the previous day.

This provides a benchmark for evaluating whether the machine learning model adds predictive value.

### 5. LightGBM Residual Learning

Instead of directly predicting electricity demand, the LightGBM model learns the residual between actual demand and the Seasonal Naive prediction.

The final forecast is calculated as:

**Final Forecast = Seasonal Naive Prediction + Predicted Residual**

This approach allows the model to learn corrections to the daily seasonal pattern.

The custom forecasting workflow trains a separate model using the uploaded dataset.

### 6. Hyperparameter Tuning

The LightGBM residual model is optimized using randomized hyperparameter search.

The tuning process includes:

- Randomized search across 12 hyperparameter configurations.
- 3-fold time-series cross-validation using `TimeSeriesSplit`.
- A 24-hour gap between training and validation folds to reduce temporal leakage.
- Mean Absolute Error (MAE) as the model-selection metric.
- Selection of the best-performing hyperparameter configuration.

The selected configuration achieved a mean cross-validation MAE of **4,342.41 MW**.

The selected hyperparameters are then used to train the final residual model, which is evaluated on a separate chronological held-out test set.

## Model Evaluation

The models are evaluated using three regression metrics:

- **MAE (Mean Absolute Error):** Average absolute prediction error.
- **RMSE (Root Mean Squared Error):** Penalizes larger prediction errors more heavily.
- **MAPE (Mean Absolute Percentage Error):** Measures average absolute percentage error.

### Indian Grid Forecast — Validation Results

| Metric | Seasonal Naive | Residual LightGBM |
|---|---:|---:|
| MAE (MW) | 4,837.60 | 3,407.48 |
| RMSE (MW) | 7,740.73 | 6,297.90 |
| MAPE | 2.52% | 1.80% |

**Validation MAE improvement: 29.56%**

### Indian Grid Forecast — Held-Out Test Results

The final tuned LightGBM residual model was evaluated on a separate held-out test dataset.

| Metric | Seasonal Naive | Tuned Residual LightGBM |
|---|---:|---:|
| MAE (MW) | 6,585.94 | **4,980.93** |
| RMSE (MW) | 8,990.88 | **6,894.52** |
| MAPE | 3.30% | **2.50%** |

**Held-out test MAE improvement: 24.37%**

The tuned residual LightGBM model reduced test MAE by 24.37% compared with the Seasonal Naive baseline.

It achieved lower MAE across **all 24 forecast horizons**, demonstrating consistent improvement throughout the prediction window.

The final test evaluation generated 44,700 predictions, saved in `reports/test_predictions.csv`.

### Custom Dataset Forecast — Demonstration

The custom forecasting workflow was tested using a synthetic hourly electricity-demand dataset containing 1,200 observations.

| Attribute | Result |
|---|---:|
| Historical observations | 1,200 |
| Supervised samples | 20,160 |
| Test samples | 2,448 |
| Test MAE improvement | 38.91% |
| Forecast horizon | 24 hours |

The LightGBM residual model achieved a 38.91% reduction in test MAE compared with the Seasonal Naive baseline on this demonstration dataset.

**Important:** This is a result from synthetic test data. It demonstrates the custom forecasting workflow and is not evidence of the same performance on real-world electricity-demand datasets.

Performance on user-uploaded datasets will vary depending on data quality, history length, and demand patterns.

## Dashboard

The project includes an interactive Streamlit dashboard with two forecasting modes.

**Indian Grid Forecast**

- Historical electricity-demand visualization.
- Next 24-hour demand forecast.
- Comparison between Seasonal Naive and LightGBM residual predictions.
- Selectable historical date ranges.
- Validation and held-out test metrics.
- Horizon-wise model evaluation.
- Forecast data table.
- CSV forecast download.

**Custom Dataset Forecast**

- CSV dataset upload.
- Timestamp and demand column selection.
- Automatic dataset validation.
- Supervised time-series feature generation.
- Custom LightGBM model training.
- Chronological test evaluation.
- MAE, RMSE, and MAPE comparison.
- Test-period date reporting.
- 24-hour forecast visualization.
- Peak and average forecast demand.
- Forecast results table.
- Clean five-column CSV download.
- Session-state persistence of generated results.

**Note:** The Indian Grid dashboard uses historical data ending June 24, 2025. Its forecast is a historical-data demonstration, not a live electricity-demand forecast.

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
│   ├── tune_residual.py
│   ├── evaluate.py
│   ├── evaluate_residual.py
│   ├── forecast.py
│   └── custom_forecasting.py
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
│   ├── test_forecast.py
│   └── test_custom_forecasting.py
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

### 3. Run the original Indian Grid forecasting pipeline

Place the Excel workbook inside:

```text
data/raw/January 2024- June 2025.xlsx
```

Run preprocessing:

```bash
python -m src.preprocessing
```

Run feature engineering:

```bash
python -m src.feature_engineering
```

Generate forecasts after training the required model and artifacts:

```bash
python -m src.forecast
```

### 4. Launch the dashboard

```bash
streamlit run dashboard/app.py
```

Select either **Indian Grid Forecast** or **Custom Dataset Forecast** from the sidebar.

For custom forecasting, upload a CSV containing continuous hourly electricity-demand observations, select the timestamp and demand columns, and click **Train Model & Generate Forecast**.

The custom workflow performs validation, training, evaluation, and forecasting directly through the dashboard.

## Automated Testing

The project includes **25 automated tests** covering preprocessing, feature engineering, forecast generation, and custom dataset validation.

| Test Module | Coverage |
|---|---|
| `test_preprocessing.py` | Data cleaning, duplicate detection, missing hours and invalid numeric values |
| `test_feature_engineering.py` | Forecast horizons, lag features, target mapping and input validation |
| `test_forecast.py` | Forecast generation, timestamps, baseline calculation and input validation |
| `test_custom_forecasting.py` | Custom dataset validation, missing hours, duplicate timestamps, invalid demand and insufficient history |

Run the complete test suite:

```bash
pytest -v
```

**Latest test status: 25 passed.**

### Continuous Integration

GitHub Actions automatically executes the test suite on:

- Code pushes.
- Pull requests.
- Manual workflow dispatch.

This helps detect regressions when project code changes.

## Limitations

- The original Indian Grid dataset ends on June 24, 2025.
- The project does not currently use live electricity-demand feeds.
- Weather forecasts are not included as model inputs.
- The models rely primarily on historical demand and time-based features.
- Custom forecasting currently supports hourly electricity-demand datasets, not arbitrary time-series data.
- Custom uploads require at least 1,000 continuous hourly observations.
- Forecasting performance may vary with changes in electricity consumption patterns and operating conditions.

## Future Improvements

- Incorporate weather variables such as temperature, humidity, and rainfall.
- Experiment with additional time-series forecasting approaches.
- Investigate regional electricity-demand forecasting.
- Improve model monitoring and error analysis.
- Explore automated data ingestion and updated forecasting pipelines.
- Evaluate performance on more recent real-world electricity-demand datasets.
- Support additional forecasting horizons and model configurations.

## Author

**R. Harika**

B.Tech – Artificial Intelligence and Machine Learning

GitHub: [Harika3579](https://github.com/Harika3579)

---

*GridPulse-IN is an academic and portfolio project exploring machine learning approaches to short-term electricity-demand forecasting.*
