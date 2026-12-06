
import pandas as pd
from pathlib import Path

RAW_FILE = Path("data/raw/January 2024- June 2025.xlsx")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUMERIC_COLUMNS = [
    "Demand (MW)",
    "Wind (MW)",
    "Solar (MW)",
    "Total Generation (MW)"
]


def preprocess_data():

    print("GRIDPULSE-IN | PREPROCESSING")
    print("=" * 55)

    # Load the original workbook
    df = pd.read_excel(RAW_FILE, sheet_name="Report")

    initial_rows = len(df)

    # Parse timestamps using the actual source format
    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"],
        format="%d-%m-%Y %H:%M:%S",
        errors="coerce"
    )

    # Remove report metadata and invalid timestamp rows
    df = df.dropna(subset=["Timestamp"]).copy()

    removed_rows = initial_rows - len(df)

    # Convert measurements into numeric data types
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Check for invalid numeric measurements
    invalid_measurements = df[NUMERIC_COLUMNS].isna().sum()

    if invalid_measurements.any():
        print("\nInvalid numeric values:")
        print(invalid_measurements)
        raise ValueError(
            "Invalid measurements found. Investigate before cleaning."
        )

    # Sort chronologically
    df = df.sort_values("Timestamp").reset_index(drop=True)

    # Check duplicate timestamps
    duplicate_count = df["Timestamp"].duplicated().sum()

    if duplicate_count > 0:
        raise ValueError("Duplicate timestamps detected.")

    # Check hourly continuity
    expected_timestamps = pd.date_range(
        start=df["Timestamp"].min(),
        end=df["Timestamp"].max(),
        freq="h"
    )

    missing_timestamps = expected_timestamps.difference(
        pd.DatetimeIndex(df["Timestamp"])
    )

    # Check physically suspicious values
    print("\nNegative measurement counts:")
    print((df[NUMERIC_COLUMNS] < 0).sum())

    print("\nZero measurement counts:")
    print((df[NUMERIC_COLUMNS] == 0).sum())

    print("\nDemand statistics:")
    print(df["Demand (MW)"].describe())

    # Report data quality
    print("\nPREPROCESSING SUMMARY")
    print("-" * 55)
    print("Original rows:", initial_rows)
    print("Removed report rows:", removed_rows)
    print("Clean observations:", len(df))
    print("Duplicate timestamps:", duplicate_count)
    print("Missing hourly timestamps:", len(missing_timestamps))
    print("First timestamp:", df["Timestamp"].min())
    print("Last timestamp:", df["Timestamp"].max())

    # Save the missing timestamp list for investigation
    if len(missing_timestamps) > 0:
        pd.DataFrame({
            "Missing_Timestamp": missing_timestamps
        }).to_csv(
            OUTPUT_DIR / "missing_timestamps.csv",
            index=False
        )

        raise ValueError(
            "Missing hourly timestamps detected. "
            "Investigate before training."
        )

    # Verify all required columns exist
    assert len(df) == len(expected_timestamps)

    # Save cleaned dataset
    output_file = OUTPUT_DIR / "grid_demand_clean.csv"

    df.to_csv(output_file, index=False)

    print("\nClean dataset saved:", output_file)
    print("\nDATA PREPROCESSING COMPLETED SUCCESSFULLY")

    return df


if __name__ == "__main__":
    cleaned_df = preprocess_data()
