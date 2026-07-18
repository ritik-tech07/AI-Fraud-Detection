import pandas as pd
import numpy as np


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineers time-based features from the raw 'Time' column
    (seconds elapsed since first transaction in dataset).
    """
    df = df.copy()
    df['Hour'] = (df['Time'] // 3600) % 24
    df['Day'] = (df['Time'] // (3600 * 24))
    # Cyclical encoding so the model understands hour 23 is close to hour 0
    df['Hour_sin'] = np.sin(2 * np.pi * df['Hour'] / 24)
    df['Hour_cos'] = np.cos(2 * np.pi * df['Hour'] / 24)
    return df


def add_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineers features from the transaction Amount column.
    """
    df = df.copy()
    df['Amount_log'] = np.log1p(df['Amount'])  # log-transform to reduce skew
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full feature engineering pipeline.
    """
    df = add_time_features(df)
    df = add_amount_features(df)
    return df