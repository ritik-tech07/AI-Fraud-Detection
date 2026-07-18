"""
Shared pytest fixtures. conftest.py is auto-discovered by pytest,
so any fixture defined here is available to all test files without
importing.
"""
import pandas as pd
import pytest
import os


@pytest.fixture(scope="session")
def sample_raw_transaction():
    """A single realistic raw transaction dict (all V1-V28 fields, Time, Amount)."""
    return {
        "Time": 406, "Amount": 0.0, "V1": -2.3122, "V2": 1.9519, "V3": -1.6098,
        "V4": 3.9979, "V5": -0.5222, "V6": -1.4265, "V7": -2.5373, "V8": 1.3916,
        "V9": -2.7700, "V10": -2.7722, "V11": 3.2020, "V12": -2.8999, "V13": -0.5952,
        "V14": -4.2892, "V15": 0.3897, "V16": -1.1408, "V17": -2.8300, "V18": -0.0168,
        "V19": 0.4169, "V20": 0.1269, "V21": 0.5172, "V22": -0.0350, "V23": -0.4652,
        "V24": 0.3202, "V25": 0.0445, "V26": 0.1778, "V27": 0.2611, "V28": -0.1433,
    }


@pytest.fixture(scope="session")
def sample_raw_dataframe(sample_raw_transaction):
    """A small DataFrame with a few rows, for batch-related tests."""
    rows = [sample_raw_transaction.copy() for _ in range(5)]
    for i, row in enumerate(rows):
        row["Amount"] = float(i * 50)
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def processed_data_available():
    """Skips dependent tests gracefully if Step 3 hasn't been run yet."""
    required_files = [
        "data/processed/X_train.csv", "data/processed/X_test.csv",
        "data/processed/y_train.csv", "data/processed/y_test.csv",
    ]
    return all(os.path.exists(f) for f in required_files)


@pytest.fixture(scope="session")
def production_model_available():
    """Skips dependent tests gracefully if Step 9's promotion hasn't run yet."""
    required_files = [
        "models/production/model.pkl", "models/production/scaler.pkl",
        "models/production/feature_columns.json",
    ]
    return all(os.path.exists(f) for f in required_files)