import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from src.preprocessing.feature_engineering import engineer_features
from src.utils.logger import get_logger
from src.utils.config_loader import load_config

logger = get_logger(__name__)


def load_data(path: str) -> pd.DataFrame:
    """Loads raw CSV data."""
    logger.info(f"Loading data from {path}")
    df = pd.read_csv(path)
    logger.info(f"Data loaded with shape: {df.shape}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Removes duplicates and handles missing values."""
    initial_shape = df.shape
    df = df.drop_duplicates()
    df = df.dropna()
    logger.info(f"Cleaned data: {initial_shape} -> {df.shape}")
    return df


def split_features_target(df: pd.DataFrame, target_col: str):
    """Splits dataframe into features (X) and target (y)."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame, scaler_path: str):
    """
    Fits StandardScaler on training data only (avoids data leakage),
    transforms both train/test, and saves the fitted scaler for
    later use during inference in Flask.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    joblib.dump(scaler, scaler_path)
    logger.info(f"Scaler saved to {scaler_path}")

    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)

    return X_train_scaled, X_test_scaled, scaler


def run_preprocessing_pipeline(config_path: str = "config/config.yaml"):
    """
    Full end-to-end preprocessing pipeline:
    load -> clean -> engineer features -> split -> scale -> save
    """
    config = load_config(config_path)

    df = load_data(config['data']['raw_path'])
    df = clean_data(df)
    df = engineer_features(df)

    logger.info(f"Post feature-engineering shape: {df.shape}")

    target_col = config['features']['target_column']
    X, y = split_features_target(df, target_col)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config['data']['test_size'],
        random_state=config['data']['random_state'],
        stratify=y  # CRITICAL for imbalanced data - keeps fraud ratio same in both splits
    )
    logger.info(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    logger.info(f"Train fraud ratio: {y_train.mean():.5f}, Test fraud ratio: {y_test.mean():.5f}")

    X_train_scaled, X_test_scaled, scaler = scale_features(
        X_train, X_test, config['scaling']['scaler_path']
    )

    processed_dir = config['data']['processed_dir']
    os.makedirs(processed_dir, exist_ok=True)

    X_train_scaled.to_csv(f"{processed_dir}/X_train.csv", index=False)
    X_test_scaled.to_csv(f"{processed_dir}/X_test.csv", index=False)
    y_train.to_csv(f"{processed_dir}/y_train.csv", index=False)
    y_test.to_csv(f"{processed_dir}/y_test.csv", index=False)

    logger.info("Preprocessing pipeline completed successfully. Files saved to data/processed/")

    return X_train_scaled, X_test_scaled, y_train, y_test


if __name__ == "__main__":
    run_preprocessing_pipeline()