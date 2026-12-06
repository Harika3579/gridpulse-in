
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")

print("\nGRIDPULSE-IN | EXCEL DATA AUDIT")
print("=" * 65)

excel_files = list(DATA_DIR.glob("*.xlsx"))

for file in excel_files:
    print(f"\nWORKBOOK: {file.name}")

    workbook = pd.ExcelFile(file)

    print("\nAvailable sheets:", workbook.sheet_names)

    for sheet in workbook.sheet_names:

        print("\n" + "=" * 65)
        print("SHEET:", sheet)

        df = pd.read_excel(file, sheet_name=sheet)

        print("\nShape:", df.shape)

        print("\nColumn names:")
        print(df.columns.tolist())

        print("\nData types:")
        print(df.dtypes)

        print("\nFirst 5 rows:")
        print(df.head().to_string(index=False))

        print("\nLast 5 rows:")
        print(df.tail().to_string(index=False))

        print("\nMissing values:")
        print(df.isnull().sum())

        print("\nDuplicate rows:", df.duplicated().sum())

        print("\nStatistical summary:")
        print(df.describe(include="all").to_string())

print("\nAUDIT COMPLETED")
