
import pandas as pd
from pathlib import Path

FILE_PATH = Path("data/raw/January 2024- June 2025.xlsx")

df = pd.read_excel(FILE_PATH, sheet_name="Report")

print("\n========== DATA QUALITY INVESTIGATION ==========")

# 1. Inspect rows containing non-date timestamps
parsed_dates = pd.to_datetime(
    df["Timestamp"],
    format="%d-%m-%Y %H:%M:%S",
    errors="coerce"
)

invalid_dates = df[parsed_dates.isna()]

print("\nInvalid timestamp rows:")
print(invalid_dates.to_string(index=False))

# 2. Convert measurement columns to numeric
numeric_cols = [
    "Demand (MW)",
    "Wind (MW)",
    "Solar (MW)",
    "Total Generation (MW)"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

print("\nNon-numeric measurement counts:")
print(df[numeric_cols].isna().sum())

# 3. Inspect valid timestamp range
valid_dates = parsed_dates.dropna()

print("\nEarliest timestamp:", valid_dates.min())
print("Latest timestamp:", valid_dates.max())

# 4. Inspect timestamp frequency
valid_sorted = valid_dates.sort_values()

print("\nTime interval distribution:")
print(valid_sorted.diff().value_counts().head(10))

# 5. Inspect duplicate timestamps
print(
    "\nDuplicate valid timestamps:",
    valid_dates.duplicated().sum()
)

print("\n========== INVESTIGATION COMPLETED ==========")
