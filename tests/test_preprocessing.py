import pandas as pd
import numpy as np
import pytest

from src.preprocessing.feature_engineering import (
    add_time_features, add_amount_features, engineer_features
)


def test_add_time_features_creates_expected_columns(sample_raw_dataframe):
    df = add_time_features(sample_raw_dataframe)
    for col in ["Hour", "Day", "Hour_sin", "Hour_cos"]:
        assert col in df.columns

    # Cyclical encoding should always stay within [-1, 1]
    assert df["Hour_sin"].between(-1, 1).all()
    assert df["Hour_cos"].between(-1, 1).all()


def test_add_amount_features_log_transform_is_monotonic(sample_raw_dataframe):
    df = add_amount_features(sample_raw_dataframe)
    assert "Amount_log" in df.columns

    # log1p should preserve ordering: higher Amount -> higher Amount_log
    sorted_by_amount = df.sort_values("Amount")
    assert sorted_by_amount["Amount_log"].is_monotonic_increasing


def test_engineer_features_does_not_mutate_original(sample_raw_dataframe):
    original_columns = set(sample_raw_dataframe.columns)
    _ = engineer_features(sample_raw_dataframe)
    # original dataframe must be unchanged (no in-place mutation bugs)
    assert set(sample_raw_dataframe.columns) == original_columns


def test_engineer_features_no_nulls_introduced(sample_raw_dataframe):
    df = engineer_features(sample_raw_dataframe)
    assert df.isnull().sum().sum() == 0


def test_processed_data_shapes_match(processed_data_available):
    if not processed_data_available:
        pytest.skip("Run Step 3 preprocessing pipeline first: python -m src.preprocessing.preprocess")

    X_train = pd.read_csv("data/processed/X_train.csv")
    y_train = pd.read_csv("data/processed/y_train.csv")
    X_test = pd.read_csv("data/processed/X_test.csv")
    y_test = pd.read_csv("data/processed/y_test.csv")

    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert list(X_train.columns) == list(X_test.columns)


def test_processed_data_is_scaled(processed_data_available):
    """Scaled features should be roughly centered around 0 (StandardScaler property)."""
    if not processed_data_available:
        pytest.skip("Run Step 3 preprocessing pipeline first: python -m src.preprocessing.preprocess")

    X_train = pd.read_csv("data/processed/X_train.csv")
    means = X_train.mean().abs()
    # After StandardScaler, feature means should be very close to 0
    assert (means < 1.0).all(), "Some features appear unscaled"