import pandas as pd
import numpy as np
import time
import json
import os

from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import make_scorer, f1_score, average_precision_score
import xgboost as xgb
import lightgbm as lgb
import optuna

from src.training.train_models import load_processed_data
from src.preprocessing.imbalance import get_scale_pos_weight
from src.utils.logger import get_logger
from src.utils.config_loader import load_config
from src.utils.model_versioning import save_model

logger = get_logger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)  # keep console clean

F1_SCORER = make_scorer(f1_score, zero_division=0)
CV_STRATEGY = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def tune_random_forest(X_train, y_train, n_iter=20):
    """Random search over RandomForest hyperparameters."""
    logger.info("Tuning Random Forest with RandomizedSearchCV...")
    start = time.time()

    param_dist = {
        "n_estimators": [100, 200, 300, 400],
        "max_depth": [6, 8, 10, 12, 16, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2"],
    }

    base_model = RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1)

    search = RandomizedSearchCV(
        base_model, param_distributions=param_dist,
        n_iter=n_iter, scoring=F1_SCORER, cv=CV_STRATEGY,
        random_state=42, n_jobs=-1, verbose=1
    )
    search.fit(X_train, y_train)

    duration = time.time() - start
    logger.info(f"Random Forest tuning done in {duration:.2f}s | Best F1 (CV): {search.best_score_:.4f}")
    logger.info(f"Best params: {search.best_params_}")

    return search.best_estimator_, search.best_params_, search.best_score_, duration


def tune_xgboost_randomsearch(X_train, y_train, n_iter=20):
    """Random search over XGBoost hyperparameters."""
    logger.info("Tuning XGBoost with RandomizedSearchCV...")
    start = time.time()

    spw = get_scale_pos_weight(y_train)
    param_dist = {
        "n_estimators": [100, 200, 300, 400],
        "max_depth": [3, 4, 5, 6, 8],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "min_child_weight": [1, 3, 5],
    }

    base_model = xgb.XGBClassifier(
        scale_pos_weight=spw, eval_metric="aucpr", random_state=42, n_jobs=-1
    )

    search = RandomizedSearchCV(
        base_model, param_distributions=param_dist,
        n_iter=n_iter, scoring=F1_SCORER, cv=CV_STRATEGY,
        random_state=42, n_jobs=-1, verbose=1
    )
    search.fit(X_train, y_train)

    duration = time.time() - start
    logger.info(f"XGBoost tuning done in {duration:.2f}s | Best F1 (CV): {search.best_score_:.4f}")
    logger.info(f"Best params: {search.best_params_}")

    return search.best_estimator_, search.best_params_, search.best_score_, duration


def tune_xgboost_optuna(X_train, y_train, n_trials=30):
    """
    Advanced tuning using Optuna's Bayesian optimization (Tree-structured
    Parzen Estimator). Converges to good hyperparameters faster than random
    search because each trial learns from previous trial results.
    """
    logger.info("Tuning XGBoost with Optuna (Bayesian optimization)...")
    start = time.time()

    spw = get_scale_pos_weight(y_train)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "gamma": trial.suggest_float("gamma", 0, 5),
            "scale_pos_weight": spw,
            "eval_metric": "aucpr",
            "random_state": 42,
            "n_jobs": -1,
        }

        model = xgb.XGBClassifier(**params)

        # Manual cross-validation using average_precision (PR-AUC) as objective
        scores = []
        for train_idx, val_idx in CV_STRATEGY.split(X_train, y_train):
            X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

            model.fit(X_tr, y_tr)
            y_proba = model.predict_proba(X_val)[:, 1]
            scores.append(average_precision_score(y_val, y_proba))

        return np.mean(scores)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    duration = time.time() - start
    logger.info(f"Optuna tuning done in {duration:.2f}s | Best PR-AUC (CV): {study.best_value:.4f}")
    logger.info(f"Best params: {study.best_params}")

    best_params = study.best_params
    best_params.update({"scale_pos_weight": spw, "eval_metric": "aucpr", "random_state": 42, "n_jobs": -1})
    best_model = xgb.XGBClassifier(**best_params)
    best_model.fit(X_train, y_train)

    return best_model, study.best_params, study.best_value, duration


def run_tuning_pipeline(config_path: str = "config/config.yaml", method: str = "optuna"):
    """
    Runs hyperparameter tuning for our top candidate models and saves
    the final tuned models with versioning under a '_tuned' suffix.

    method: 'random_search' or 'optuna' (for XGBoost specifically)
    """
    config = load_config(config_path)
    save_dir = config["models"]["save_dir"]

    X_train, X_test, y_train, y_test = load_processed_data(config["data"]["processed_dir"])
    logger.info(f"Loaded processed data for tuning — Train: {X_train.shape}")

    tuning_results = {}

    # --- Random Forest tuning ---
    rf_model, rf_params, rf_score, rf_time = tune_random_forest(X_train, y_train, n_iter=20)
    save_model(rf_model, "random_forest_tuned",
               {"best_params": rf_params, "cv_f1_score": rf_score, "tuning_time_sec": rf_time,
                "tuning_method": "RandomizedSearchCV"}, save_dir)
    tuning_results["random_forest_tuned"] = rf_model

    # --- XGBoost tuning ---
    if method == "optuna":
        xgb_model, xgb_params, xgb_score, xgb_time = tune_xgboost_optuna(X_train, y_train, n_trials=30)
        tuning_method = "Optuna (TPE Bayesian Optimization)"
        score_label = "cv_pr_auc"
    else:
        xgb_model, xgb_params, xgb_score, xgb_time = tune_xgboost_randomsearch(X_train, y_train, n_iter=20)
        tuning_method = "RandomizedSearchCV"
        score_label = "cv_f1_score"

    save_model(xgb_model, "xgboost_tuned",
               {"best_params": xgb_params, score_label: xgb_score, "tuning_time_sec": xgb_time,
                "tuning_method": tuning_method}, save_dir)
    tuning_results["xgboost_tuned"] = xgb_model

    logger.info("Hyperparameter tuning pipeline completed for all target models.")

    return tuning_results, X_test, y_test


if __name__ == "__main__":
    tuning_results, X_test, y_test = run_tuning_pipeline(method="optuna")

    # Quick evaluation of tuned models vs test set
    from src.training.evaluate_models import evaluate_model

    print("\n=== TUNED MODEL PERFORMANCE ON TEST SET ===")
    for name, model in tuning_results.items():
        metrics, _, _ = evaluate_model(name, model, X_test, y_test)
        print(f"\n{name}:")
        for k, v in metrics.items():
            if k != "model":
                print(f"  {k}: {v:.4f}")