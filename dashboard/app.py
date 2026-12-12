
import json
import sys
from pathlib import Path
import io
import pandas as pd
import plotly.express as px
import streamlit as st
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
# Project paths
ROOT = Path(__file__).resolve().parents[1]
TEST_PREDICTIONS_FILE = ROOT / "reports/test_predictions.csv"
RAW_FILE = ROOT / "data/processed/grid_demand_clean.csv"
FORECAST_FILE = ROOT / "reports/next_24h_forecast.csv"
RESULTS_FILE = ROOT / "reports/residual_model_results.json"
HORIZON_FILE = ROOT / "reports/residual_horizon_metrics.csv"

# Custom dataset forecasting
sys.path.insert(0, str(ROOT))

from src.custom_forecasting import (
    validate_dataset,
    create_supervised_data,
    train_custom_model,
    generate_custom_forecast,
)

# Page configuration
st.set_page_config(
    page_title="GridPulse-IN | Demand Forecasting",
    page_icon="⚡",
    layout="wide",
)

# Styling
st.markdown(
    """
    <style>
    .main {
        background-color: #0e1117;
    }
    [data-testid="stMetric"] {
        background-color: #1b202b;
        padding: 16px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Forecasting mode selection
st.sidebar.title("Forecasting Mode")

forecast_mode = st.sidebar.radio(
    "Choose a forecasting mode",
    [
        "Indian Grid Forecast",
        "Custom Dataset Forecast",
    ],
)


if forecast_mode == "Custom Dataset Forecast":

    st.title("📂 Custom Electricity Demand Forecast")
    st.write(
        "Upload hourly electricity-demand data to train a "
        "LightGBM model and forecast the next 24 hours."
    )

    st.info(
        "Required: continuous hourly timestamps and positive "
        "numerical electricity-demand values. Minimum history: "
        "1,000 observations."
    )

    uploaded_file = st.file_uploader(
        "Upload your CSV dataset",
        type=["csv"],
        key="custom_demand_upload",
    )

    if uploaded_file is not None:

        try:
            uploaded_df = pd.read_csv(
                io.BytesIO(uploaded_file.getvalue())
            )

            if uploaded_df.empty or len(uploaded_df.columns) < 2:
                raise ValueError(
                    "CSV must contain at least two columns."
                )

            st.markdown("### Dataset Preview")
            st.dataframe(
                uploaded_df.head(10),
                use_container_width=True,
            )

            col1, col2 = st.columns(2)

            with col1:
                timestamp_column = st.selectbox(
                    "Select timestamp column",
                    uploaded_df.columns,
                    key="custom_timestamp_column",
                )

            with col2:
                demand_column = st.selectbox(
                    "Select electricity-demand column",
                    uploaded_df.columns,
                    index=min(1, len(uploaded_df.columns) - 1),
                    key="custom_demand_column",
                )

            upload_key = (
                uploaded_file.name,
                uploaded_file.size,
                timestamp_column,
                demand_column,
            )

            if st.button(
                "Train Model & Generate Forecast",
                type="primary",
            ):

                try:
                    with st.spinner("Validating dataset..."):
                        custom_data = validate_dataset(
                            uploaded_df,
                            timestamp_column,
                            demand_column,
                        )

                        supervised = create_supervised_data(
                            custom_data
                        )

                    with st.spinner(
                        "Training and evaluating LightGBM..."
                    ):
                        custom_model, metrics = train_custom_model(
                            supervised
                        )

                    with st.spinner("Generating forecast..."):
                        custom_forecast = generate_custom_forecast(
                            custom_data,
                            custom_model,
                        )

                    # Save results across Streamlit reruns.
                    st.session_state["custom_forecast_results"] = {
                        "upload_key": upload_key,
                        "observations": len(custom_data),
                        "training_samples": len(supervised),
                        "metrics": metrics,
                        "forecast": custom_forecast,
                    }

                    st.success(
                        "Training and forecasting completed!"
                    )

                except Exception as error:
                    st.error(f"Unable to process dataset: {error}")

            # Display saved results even after Streamlit reruns.
            saved = st.session_state.get(
                "custom_forecast_results"
            )

            if saved is not None and saved["upload_key"] == upload_key:

                metrics = saved["metrics"]
                custom_forecast = saved["forecast"]

                st.divider()
                st.markdown("### Dataset Information")

                st.write(
                    f"**Historical observations:** "
                    f"{saved['observations']:,}"
                )

                st.write(
                    f"**Supervised samples:** "
                    f"{saved['training_samples']:,}"
                )

                st.markdown("### Model Evaluation")

                baseline = metrics["baseline"]
                model_metrics = metrics["model"]

                metric_df = pd.DataFrame({
                    "Metric": ["MAE", "RMSE", "MAPE"],
                    "Seasonal Naive": [
                        baseline["MAE"],
                        baseline["RMSE"],
                        baseline["MAPE"],
                    ],
                    "LightGBM Residual": [
                        model_metrics["MAE"],
                        model_metrics["RMSE"],
                        model_metrics["MAPE"],
                    ],
                })

                st.dataframe(
                    metric_df.style.format({
                        "Seasonal Naive": "{:,.2f}",
                        "LightGBM Residual": "{:,.2f}",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )

                start = pd.Timestamp(metrics["test_period_start"])
                end = pd.Timestamp(metrics["test_period_end"])

                st.write(
                    f"**Test period:** {start} to {end}"
                )

                st.write(
                    f"**Test samples:** {metrics['test_samples']:,}"
                )

                improvement = metrics["mae_improvement_percent"]

                st.metric(
                    "Test MAE Improvement",
                    f"{improvement:.2f}%",
                )

                st.caption(
                    "Positive improvement means LightGBM reduced "
                    "MAE compared with Seasonal Naive. Negative "
                    "improvement means the baseline performed better."
                )

                st.markdown("### Next 24-Hour Forecast")

                peak = custom_forecast.loc[
                    custom_forecast["forecast_demand_mw"].idxmax()
                ]

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Peak Forecast Demand",
                    f"{peak['forecast_demand_mw']:,.2f} MW",
                )

                c2.metric(
                    "Average Forecast Demand",
                    f"{custom_forecast['forecast_demand_mw'].mean():,.2f} MW",
                )

                c3.metric("Forecast Horizon", "24 Hours")

                fig = px.line(
                    custom_forecast,
                    x="forecast_timestamp",
                    y=[
                        "seasonal_naive",
                        "forecast_demand_mw",
                    ],
                    markers=True,
                    labels={
                        "forecast_timestamp": "Forecast Time",
                        "value": "Demand (MW)",
                        "variable": "Forecast",
                    },
                    title="Custom Dataset: 24-Hour Demand Forecast",
                    template="plotly_dark",
                )

                fig.update_layout(
                    height=450,
                    hovermode="x unified",
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                )

                st.markdown("### Forecast Results")

                display = custom_forecast[
                    [
                        "forecast_timestamp",
                        "horizon",
                        "seasonal_naive",
                        "predicted_residual_mw",
                        "forecast_demand_mw",
                    ]
                ].copy()

                display.columns = [
                    "Forecast Time",
                    "Horizon (Hours)",
                    "Seasonal Naive (MW)",
                    "Predicted Correction (MW)",
                    "Final Forecast (MW)",
                ]

                st.dataframe(
                    display.style.format({
                        "Seasonal Naive (MW)": "{:,.2f}",
                        "Predicted Correction (MW)": "{:,.2f}",
                        "Final Forecast (MW)": "{:,.2f}",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )

                download_columns = [
                    "forecast_timestamp",
                    "horizon",
                    "seasonal_naive",
                    "predicted_residual_mw",
                    "forecast_demand_mw",
                ]

                download_df = custom_forecast[download_columns].copy()

                download_df.columns = [
                    "Forecast Time",
                    "Horizon (Hours)",
                    "Seasonal Naive (MW)",
                    "Predicted Correction (MW)",
                    "Final Forecast (MW)",
                ]

                st.download_button(
                    "Download Custom Forecast CSV",
                    data=download_df.to_csv(index=False),
                    file_name="custom_24_hour_forecast.csv",
                    mime="text/csv",
                    key="custom_forecast_download",
                )

        except Exception as error:
            st.error(f"Unable to read uploaded CSV: {error}")

    st.stop()


    st.title("📂 Custom Electricity Demand Forecast")
    st.write(
        "Upload your own hourly electricity-demand dataset "
        "to train a forecasting model and predict the next 24 hours."
    )

    st.info(
        "Required data: continuous hourly observations with "
        "a timestamp column and a numerical electricity-demand column."
    )

    uploaded_file = st.file_uploader(
        "Upload your CSV dataset",
        type=["csv"],
        key="custom_demand_upload",
    )

    if uploaded_file is not None:

        try:
            uploaded_df = pd.read_csv(uploaded_file)

            if uploaded_df.empty:
                raise ValueError("The uploaded CSV is empty.")

            st.markdown("### Dataset Preview")
            st.dataframe(
                uploaded_df.head(10),
                use_container_width=True,
            )

            col1, col2 = st.columns(2)

            with col1:
                timestamp_column = st.selectbox(
                    "Select timestamp column",
                    uploaded_df.columns,
                )

            with col2:
                demand_column = st.selectbox(
                    "Select electricity-demand column",
                    uploaded_df.columns,
                    index=min(1, len(uploaded_df.columns) - 1),
                )

            if st.button(
                "Train Model & Generate Forecast",
                type="primary",
            ):

                with st.spinner(
                    "Validating data and preparing features..."
                ):
                    custom_data = validate_dataset(
                        uploaded_df,
                        timestamp_column,
                        demand_column,
                    )

                    supervised = create_supervised_data(
                        custom_data
                    )

                st.success("Dataset validation completed.")

                st.write(
                    f"**Historical observations:** "
                    f"{len(custom_data):,}"
                )

                st.write(
                    f"**Training samples generated:** "
                    f"{len(supervised):,}"
                )

                with st.spinner(
                    "Training and evaluating LightGBM model..."
                ):
                    custom_model, metrics = train_custom_model(
                        supervised
                    )

                st.success("Model training completed.")

                st.markdown("### Model Evaluation")

                baseline = metrics["baseline"]
                model_metrics = metrics["model"]

                metric_df = pd.DataFrame({
                    "Metric": ["MAE", "RMSE", "MAPE"],
                    "Seasonal Naive": [
                        baseline["MAE"],
                        baseline["RMSE"],
                        baseline["MAPE"],
                    ],
                    "LightGBM Residual": [
                        model_metrics["MAE"],
                        model_metrics["RMSE"],
                        model_metrics["MAPE"],
                    ],
                })

                st.dataframe(
                    metric_df.style.format({
                        "Seasonal Naive": "{:,.2f}",
                        "LightGBM Residual": "{:,.2f}",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )

                st.metric(
                    "Test MAE Improvement",
                    f"{metrics['mae_improvement_percent']:.2f}%",
                )

                st.caption(
                    "Evaluation is performed on a chronological "
                    "held-out test period. Negative improvement means "
                    "the model performed worse than the baseline."
                )

                with st.spinner(
                    "Generating the next 24-hour forecast..."
                ):
                    custom_forecast = generate_custom_forecast(
                        custom_data,
                        custom_model,
                    )

                st.markdown("### Next 24-Hour Forecast")

                peak = custom_forecast.loc[
                    custom_forecast["forecast_demand_mw"].idxmax()
                ]

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Peak Forecast Demand",
                    f"{peak['forecast_demand_mw']:,.2f}",
                )

                c2.metric(
                    "Average Forecast Demand",
                    f"{custom_forecast['forecast_demand_mw'].mean():,.2f}",
                )

                c3.metric(
                    "Forecast Horizon",
                    "24 Hours",
                )

                fig = px.line(
                    custom_forecast,
                    x="forecast_timestamp",
                    y=[
                        "seasonal_naive",
                        "forecast_demand_mw",
                    ],
                    markers=True,
                    labels={
                        "forecast_timestamp": "Forecast Time",
                        "value": "Demand",
                        "variable": "Forecast",
                    },
                    title="Custom Dataset: 24-Hour Demand Forecast",
                    template="plotly_dark",
                )

                fig.update_layout(
                    height=450,
                    hovermode="x unified",
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                )

                st.markdown("### Forecast Results")

                display = custom_forecast[
                    [
                        "forecast_timestamp",
                        "horizon",
                        "seasonal_naive",
                        "predicted_residual_mw",
                        "forecast_demand_mw",
                    ]
                ].copy()

                display.columns = [
                    "Forecast Time",
                    "Horizon (Hours)",
                    "Seasonal Naive",
                    "Predicted Correction",
                    "Final Forecast",
                ]

                st.dataframe(
                    display.style.format({
                        "Seasonal Naive": "{:,.2f}",
                        "Predicted Correction": "{:,.2f}",
                        "Final Forecast": "{:,.2f}",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )

                st.download_button(
                    "Download Custom Forecast CSV",
                    data=custom_forecast.to_csv(index=False),
                    file_name="custom_24_hour_forecast.csv",
                    mime="text/csv",
                )

        except Exception as error:
            st.error(f"Unable to process dataset: {error}")

    st.stop()

# Load data
@st.cache_data
def load_data():
    historical = pd.read_csv(
        RAW_FILE,
        parse_dates=["Timestamp"]
    )

    forecast = pd.read_csv(
        FORECAST_FILE,
        parse_dates=["origin_timestamp", "forecast_timestamp"]
    )
    test_predictions = pd.read_csv(
    TEST_PREDICTIONS_FILE,
    parse_dates=["origin_timestamp", "forecast_timestamp"],)

    with open(RESULTS_FILE, "r") as file:
        results = json.load(file)

    horizon = pd.read_csv(HORIZON_FILE)

    return historical, forecast, results, horizon, test_predictions


st.title("⚡ GridPulse-IN")
st.subheader("24-Hour Electricity Demand Forecasting")

st.caption(
    "Machine learning-based electricity demand forecasting "
    "using historical hourly grid data."
)

# Check required files
required_files = [
    RAW_FILE,
    FORECAST_FILE,
    RESULTS_FILE,
    HORIZON_FILE,
    TEST_PREDICTIONS_FILE,
]

missing = [str(path) for path in required_files if not path.exists()]

if missing:
    st.error("Required project files are missing:")
    for path in missing:
        st.write(f"- {path}")
    st.stop()

historical, forecast, results, horizon, test_predictions = load_data()

# Data information
latest_timestamp = historical["Timestamp"].max()
forecast_origin = forecast["origin_timestamp"].max()

st.info(
    f"Historical data available through: "
    f"**{latest_timestamp}** | "
    f"Forecast generated from: **{forecast_origin}**"
)
st.warning(
    "Historical demonstration: the available dataset ends on "
    f"{latest_timestamp:%d %B %Y}. "
    "This forecast is not a live electricity demand prediction."
)

if forecast_origin != latest_timestamp:
    st.warning(
        "Forecast origin differs from the latest historical timestamp. "
        "Regenerate the forecast before interpreting it."
    )

# Forecast summary
peak_index = forecast["forecast_demand_mw"].idxmax()
peak = forecast.loc[peak_index]

average_demand = forecast["forecast_demand_mw"].mean()
minimum_demand = forecast["forecast_demand_mw"].min()

st.markdown("### Forecast Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Peak Demand",
    f"{peak['forecast_demand_mw']:,.0f} MW",
)

col2.metric(
    "Average Forecast",
    f"{average_demand:,.0f} MW",
)

col3.metric(
    "Minimum Forecast",
    f"{minimum_demand:,.0f} MW",
)

col4.metric(
    "Forecast Horizon",
    "24 Hours",
)

st.caption(
    f"Expected peak: {peak['forecast_timestamp']:%d %b %Y, %H:%M}"
)


# Actual vs Predicted Demand on Held-Out Test Data
st.markdown("### Actual vs Predicted Demand")

st.write(
    "Comparison of actual grid demand against Seasonal Naive "
    "and Residual LightGBM predictions on unseen test data."
)

selected_horizon = st.selectbox(
    "Select forecast horizon",
    list(range(1, 25)),
    index=23,
    format_func=lambda x: f"{x} hours ahead",
)

test_view = test_predictions[
    test_predictions["horizon"] == selected_horizon
].copy()

test_view = test_view.sort_values("forecast_timestamp")

if test_view.empty:
    st.warning("No test predictions available.")
else:
    # Date range selection
    min_date = test_view["forecast_timestamp"].min().date()
    max_date = test_view["forecast_timestamp"].max().date()

    default_start = max(
        min_date,
        (pd.Timestamp(max_date) - pd.Timedelta(days=13)).date()
    )

    date_col1, date_col2 = st.columns(2)

    with date_col1:
        start_date = st.date_input(
            "Start date",
            value=default_start,
            min_value=min_date,
            max_value=max_date,
        )

    with date_col2:
        end_date = st.date_input(
            "End date",
            value=max_date,
            min_value=min_date,
            max_value=max_date,
        )

    if start_date > end_date:
        st.error("Start date cannot be after end date.")
    else:
        test_view = test_view[
            (test_view["forecast_timestamp"] >= pd.Timestamp(start_date))
            & (
                test_view["forecast_timestamp"]
                < pd.Timestamp(end_date) + pd.Timedelta(days=1)
            )
        ]

        if test_view.empty:
            st.warning("No predictions available for this date range.")
        else:
            fig_test = px.line(
                test_view,
                x="forecast_timestamp",
                y=[
                    "actual_demand",
                    "seasonal_naive_prediction",
                    "residual_lightgbm_prediction",
                ],
                labels={
                    "forecast_timestamp": "Forecast Timestamp",
                    "value": "Electricity Demand (MW)",
                    "variable": "Series",
                },
                title=f"Actual vs Predicted Demand — {selected_horizon}-Hour Horizon",
                template="plotly_dark",
            )

            fig_test.update_traces(line=dict(width=2))

            fig_test.update_layout(
                height=500,
                hovermode="x unified",
                legend_title="",
            )

            st.plotly_chart(
                fig_test,
                use_container_width=True,
            )

            actual_values = test_view["actual_demand"]
            predicted_values = test_view[
                "residual_lightgbm_prediction"
            ]

            horizon_mae = mean_absolute_error(
                actual_values, predicted_values
            )

            horizon_rmse = np.sqrt(
                mean_squared_error(actual_values, predicted_values)
            )

            metric1, metric2, metric3 = st.columns(3)

            metric1.metric("Horizon MAE", f"{horizon_mae:,.2f} MW")
            metric2.metric("Horizon RMSE", f"{horizon_rmse:,.2f} MW")
            metric3.metric("Test Samples", f"{len(test_view):,}")

# Forecast chart
st.markdown("### Next 24-Hour Demand Forecast")

fig = px.line(
    forecast,
    x="forecast_timestamp",
    y="forecast_demand_mw",
    markers=True,
    labels={
        "forecast_timestamp": "Forecast Time",
        "forecast_demand_mw": "Demand (MW)",
    },
    title="Hourly Predicted Electricity Demand",
)

fig.update_layout(
    template="plotly_dark",
    hovermode="x unified",
    height=450,
)

fig.update_traces(line=dict(width=3))

st.plotly_chart(fig, use_container_width=True)

# Baseline vs ML forecast
st.markdown("### Model Forecast vs Seasonal Baseline")

comparison = forecast[
    [
        "forecast_timestamp",
        "seasonal_naive",
        "forecast_demand_mw",
    ]
].melt(
    id_vars="forecast_timestamp",
    var_name="Model",
    value_name="Demand (MW)",
)

comparison["Model"] = comparison["Model"].replace({
    "seasonal_naive": "Seasonal Naive",
    "forecast_demand_mw": "Residual LightGBM",
})

comparison_fig = px.line(
    comparison,
    x="forecast_timestamp",
    y="Demand (MW)",
    color="Model",
    markers=True,
    template="plotly_dark",
    title="Forecast Comparison",
)

comparison_fig.update_layout(height=400)

st.plotly_chart(
    comparison_fig,
    use_container_width=True,
)

# Model evaluation
st.markdown("### Model Evaluation")

baseline = results["baseline"]
residual = results["residual_model"]

metric_data = pd.DataFrame({
    "Metric": ["MAE", "RMSE", "MAPE"],
    "Seasonal Naive": [
        baseline["MAE"],
        baseline["RMSE"],
        baseline["MAPE"],
    ],
    "Residual LightGBM": [
        residual["MAE"],
        residual["RMSE"],
        residual["MAPE"],
    ],
})

st.dataframe(
    metric_data.style.format({
        "Seasonal Naive": "{:,.2f}",
        "Residual LightGBM": "{:,.2f}",
    }),
    use_container_width=True,
    hide_index=True,
)

improvement = results["mae_improvement_percent"]

st.metric(
    "Validation MAE Improvement",
    f"{improvement:.2f}%",
    help="Improvement over the seasonal-naive baseline on validation data.",
)

st.caption(
    "The evaluation figures above are from the validation experiment. "
    "The final test results are reported separately below."
)

# Test metrics from the completed evaluation
st.markdown("### Final Test Performance")

st.write(
    "Residual LightGBM was evaluated on the held-out chronological test period."
)

test_col1, test_col2, test_col3 = st.columns(3)

test_col1.metric("Test MAE", "4,996.61 MW")
test_col2.metric("Test RMSE", "6,914.37 MW")
test_col3.metric("Test MAPE", "2.51%")

st.caption(
    "Test MAE improvement over Seasonal Naive: 24.13%. "
    "These are fixed results from the final evaluation."
)

# Horizon-wise evaluation
st.markdown("### Performance Across Forecast Horizons")

horizon_fig = px.line(
    horizon,
    x="Horizon",
    y=["Seasonal_Naive_MAE", "Residual_Model_MAE"],
    markers=True,
    labels={
        "value": "MAE (MW)",
        "variable": "Model",
        "Horizon": "Forecast Horizon (Hours)",
    },
    template="plotly_dark",
    title="Validation MAE by Forecast Horizon",
)

horizon_fig.update_layout(height=400)

st.plotly_chart(
    horizon_fig,
    use_container_width=True,
)

# Historical demand
st.markdown("### Historical Demand")

history_days = st.selectbox(
    "Historical window",
    [7, 30, 90, 180, 365],
    index=1,
)

history_start = latest_timestamp - pd.Timedelta(days=history_days)

history_view = historical[
    historical["Timestamp"] >= history_start
]

history_fig = px.line(
    history_view,
    x="Timestamp",
    y="Demand (MW)",
    title=f"Historical Electricity Demand — Last {history_days} Days",
    labels={
        "Timestamp": "Time",
        "Demand (MW)": "Demand (MW)",
    },
    template="plotly_dark",
)

history_fig.update_layout(height=400)

st.plotly_chart(
    history_fig,
    use_container_width=True,
)

# Forecast table and download
st.markdown("### Forecast Data")

display_columns = [
    "forecast_timestamp",
    "horizon",
    "seasonal_naive",
    "predicted_residual_mw",
    "forecast_demand_mw",
]

display_forecast = forecast[display_columns].copy()

display_forecast.columns = [
    "Forecast Time",
    "Horizon (Hours)",
    "Seasonal Naive (MW)",
    "Predicted Correction (MW)",
    "Final Forecast (MW)",
]

st.dataframe(
    display_forecast.style.format({
        "Seasonal Naive (MW)": "{:,.2f}",
        "Predicted Correction (MW)": "{:,.2f}",
        "Final Forecast (MW)": "{:,.2f}",
    }),
    use_container_width=True,
    hide_index=True,
)

csv_data = forecast[display_columns].to_csv(index=False)

st.download_button(
    label="Download 24-Hour Forecast CSV",
    data=csv_data,
    file_name="gridpulse_24_hour_forecast.csv",
    mime="text/csv",
)

# Footer
st.divider()

st.caption(
    "GridPulse-IN | Electricity Demand Forecasting | "
    "Python • Pandas • LightGBM • Plotly • Streamlit"
)
