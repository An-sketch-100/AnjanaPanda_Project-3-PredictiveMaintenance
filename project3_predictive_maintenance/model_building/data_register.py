import os
import pandas as pd

try:
    # Define the local path where the raw dataset is stored
    RAW_PATH = "project3_predictive_maintenance/data/engine_data.csv"

    # Pre-calculate the total number of lines in the CSV to compare with successfully loaded rows
    rows_before = sum(1 for _ in open(RAW_PATH, encoding="utf-8", errors="replace")) - 1
    df_engine_data = pd.read_csv(RAW_PATH, on_bad_lines="skip")
    rows_skipped = rows_before - df_engine_data.shape[0]

    # Print statement confirming the CSV file was successfully read from the project workspace repository location
    print(f"\nData in CSV file successfully read from the project workspace repository at: {os.path.dirname(os.path.abspath(RAW_PATH))}/")

    # Report whether any malformed rows were skipped during the parsing phase
    if rows_skipped:
        print(f"\nSkipped {rows_skipped} malformed row(s) while parsing {RAW_PATH}.")
    else:
        print(f"\nAll rows read successfully, no malformed rows found while parsing {RAW_PATH}.")

    # Define the schema of expected features and labels required by the downstream modeling tasks
    expected_columns = [
        "Engine rpm", "Lub oil pressure", "Fuel pressure", "Coolant pressure", "lub oil temp",
        "Coolant temp", "Engine Condition"
    ]

    # Compare the dataset's columns against the expected list to detect missing features early
    missing = [c for c in expected_columns if c not in df_engine_data.columns]

    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    else:
        print("\nDataset is not missing any of the expected columns")

    # Output a summary registration report detailing shape, schema, and label balance
    print("\nSummary Registration Report")
    print("---------------------------")
    print(f"\nRows : {df_engine_data.shape[0]}, Columns : {df_engine_data.shape[1]}")
    print("\nColumns :", list(df_engine_data.columns))
    print("\nTarget column preview (Engine Condition) :\n")
    print(df_engine_data["Engine Condition"].describe(),"\n")

    print("\n[DATA_REGISTRATION] ✓ Success : Dataset parsed, verified against physical schema, and registered successfully.\n")
except Exception as e:
    print(f"\n[DATA_REGISTRATION] ✗ Failure : Dataset registration workflow failed. Error details: {e}\n")
