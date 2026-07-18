import pandas as pd
import time
import os

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
import xgboost as xgb
import lightgbm as lgb

from src.preprocessing.imbalance import (
    apply_smote, get_class_weights, get_scale_pos_weight
)
from src.utils.logger import get_logger
from src.utils.config_loader import load_config
from src.utils.model_versioning import save_model

logger = get_logger(__name__)


def load_processed_data(processed_dir: str = "data/processed"):
    X_train = pd.read_csv(f"{processed_dir}/X_train.csv")
    X_test = pd.read_csv(f"{processed_dir}/X_test.csv")
    y_train = pd.read_csv(f"{processed_dir}/y_train.csv").squeeze()
    y_test = pd.read_csv(f"{processed_dir}/y_test.csv").squeeze()
    return X_train, X_test, y_train, y_test


def train_logistic_regression(X_train, y_train, save_dir):
    """Baseline linear model using class_weight='balanced' (no resampling)."""
    logger.info("Training Logistic Regression...")
    start = time.time()

    weights = get_class_weights(y_train)
    model = LogisticRegression(
        class_weight=weights,
        max_iter=1000,
        random_state=42,
        solver='lbfgs'
    )
    model.fit(X_train, y_train)

    duration = time.time() - start
    metadata = {
        "params": model.get_params(),
        "training_time_sec": round(duration, 2),
        "train_shape": list(X_train.shape),
        "imbalance_strategy": "class_weight_balanced"
    }
    save_model(model, "logistic_regression", metadata, save_dir)
    logger.info(f"Logistic Regression trained in {duration:.2f}s")
    return model


def train_random_forest(X_train, y_train, save_dir):
    """Tree ensemble using class_weight='balanced' (no resampling)."""
    logger.info("Training Random Forest...")
    start = time.time()

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    duration = time.time() - start
    metadata = {
        "params": model.get_params(),
        "training_time_sec": round(duration, 2),
        "train_shape": list(X_train.shape),
        "imbalance_strategy": "class_weight_balanced"
    }
    save_model(model, "random_forest", metadata, save_dir)
    logger.info(f"Random Forest trained in {duration:.2f}s")
    return model


def train_xgboost(X_train, y_train, save_dir):
    """Gradient boosting using native scale_pos_weight (no resampling)."""
    logger.info("Training XGBoost...")
    start = time.time()

    spw = get_scale_pos_weight(y_train)
    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=spw,
        eval_metric='aucpr',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    duration = time.time() - start
    metadata = {
        "params": model.get_params(),
        "training_time_sec": round(duration, 2),
        "train_shape": list(X_train.shape),
        "imbalance_strategy": f"scale_pos_weight={spw:.2f}"
    }
    save_model(model, "xgboost", metadata, save_dir)
    logger.info(f"XGBoost trained in {duration:.2f}s")
    return model


def train_lightgbm(X_train, y_train, save_dir):
    """LightGBM using native class_weight / scale_pos_weight (no resampling)."""
    logger.info("Training LightGBM...")
    start = time.time()

    spw = get_scale_pos_weight(y_train)
    model = lgb.LGBMClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=spw,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )
    model.fit(X_train, y_train)

    duration = time.time() - start
    metadata = {
        "params": model.get_params(),
        "training_time_sec": round(duration, 2),
        "train_shape": list(X_train.shape),
        "imbalance_strategy": f"scale_pos_weight={spw:.2f}"
    }
    save_model(model, "lightgbm", metadata, save_dir)
    logger.info(f"LightGBM trained in {duration:.2f}s")
    return model


def train_isolation_forest(X_train, y_train, save_dir):
    """
    Unsupervised anomaly detection — trained WITHOUT labels.
    contamination is set close to the true fraud ratio from training data,
    telling the model roughly what % of data to expect as anomalies.
    """
    logger.info("Training Isolation Forest (unsupervised)...")
    start = time.time()

    fraud_ratio = y_train.mean()
    model = IsolationForest(
        n_estimators=200,
        contamination=fraud_ratio,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train)  # NOTE: no y_train passed — unsupervised

    duration = time.time() - start
    metadata = {
        "params": model.get_params(),
        "training_time_sec": round(duration, 2),
        "train_shape": list(X_train.shape),
        "imbalance_strategy": f"unsupervised_contamination={fraud_ratio:.5f}"
    }
    save_model(model, "isolation_forest", metadata, save_dir)
    logger.info(f"Isolation Forest trained in {duration:.2f}s")
    return model


def train_logistic_regression_smote(X_train, y_train, save_dir):
    """
    Same as train_logistic_regression, but using SMOTE-resampled data
    instead of class_weight — allows direct comparison of strategies.
    """
    logger.info("Training Logistic Regression (SMOTE variant)...")
    start = time.time()

    X_res, y_res = apply_smote(X_train, y_train)
    model = LogisticRegression(max_iter=1000, random_state=42, solver='lbfgs')
    model.fit(X_res, y_res)

    duration = time.time() - start
    metadata = {
        "params": model.get_params(),
        "training_time_sec": round(duration, 2),
        "train_shape": list(X_res.shape),
        "imbalance_strategy": "smote"
    }
    save_model(model, "logistic_regression_smote", metadata, save_dir)
    logger.info(f"Logistic Regression (SMOTE) trained in {duration:.2f}s")
    return model


def run_all_training(config_path: str = "config/config.yaml"):
    """
    Trains all models and saves them with versioning.
    Returns a dict of {model_name: trained_model} for immediate use
    (e.g., by the evaluation step) without reloading from disk.
    """
    config = load_config(config_path)
    save_dir = config['models']['save_dir']

    X_train, X_test, y_train, y_test = load_processed_data(config['data']['processed_dir'])
    logger.info(f"Loaded processed data — Train: {X_train.shape}, Test: {X_test.shape}")

    trained_models = {}

    trained_models["logistic_regression"] = train_logistic_regression(X_train, y_train, save_dir)
    trained_models["logistic_regression_smote"] = train_logistic_regression_smote(X_train, y_train, save_dir)
    trained_models["random_forest"] = train_random_forest(X_train, y_train, save_dir)
    trained_models["xgboost"] = train_xgboost(X_train, y_train, save_dir)
    trained_models["lightgbm"] = train_lightgbm(X_train, y_train, save_dir)
    trained_models["isolation_forest"] = train_isolation_forest(X_train, y_train, save_dir)

    logger.info("All models trained and saved successfully.")
    return trained_models, X_test, y_test


if __name__ == "__main__":
    run_all_training()