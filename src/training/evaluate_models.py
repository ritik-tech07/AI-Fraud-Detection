import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix,
    precision_recall_curve, average_precision_score
)

from src.training.train_models import load_processed_data, run_all_training
from src.utils.logger import get_logger
from src.utils.config_loader import load_config

logger = get_logger(__name__)

RESULTS_DIR = "static/images"
REPORTS_DIR = "reports"


def get_predictions(model_name: str, model, X_test):
    """
    Returns (y_pred, y_proba) for a model. Handles Isolation Forest
    specially since it outputs -1 (anomaly/fraud) / 1 (normal) instead
    of 0/1, and its decision_function score instead of predict_proba.
    """
    if model_name == "isolation_forest":
        raw_pred = model.predict(X_test)          # -1 = anomaly, 1 = normal
        y_pred = np.where(raw_pred == -1, 1, 0)     # convert to 0/1 (1 = fraud)

        raw_scores = model.decision_function(X_test)  # higher = more normal
        y_proba = 1 - (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min())
        # inverted + normalized to [0,1] so higher = more "fraud-like"
    else:
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

    return y_pred, y_proba


def evaluate_model(model_name: str, model, X_test, y_test):
    """Computes all key metrics for a single model."""
    y_pred, y_proba = get_predictions(model_name, model, X_test)

    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "pr_auc": average_precision_score(y_test, y_proba),
    }

    logger.info(f"[{model_name}] " + " | ".join(f"{k}={v:.4f}" for k, v in metrics.items() if k != "model"))

    return metrics, y_pred, y_proba


def plot_confusion_matrix(model_name: str, y_test, y_pred, save_dir: str = RESULTS_DIR):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Legit', 'Fraud'], yticklabels=['Legit', 'Fraud'])
    plt.title(f'Confusion Matrix — {model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f"{save_dir}/confusion_matrix_{model_name}.png", dpi=150)
    plt.close()


def plot_all_roc_curves(results: dict, y_test, save_dir: str = RESULTS_DIR):
    """Plots ROC curves for all models on a single combined chart."""
    plt.figure(figsize=(9, 7))

    for model_name, data in results.items():
        fpr, tpr, _ = roc_curve(y_test, data["y_proba"])
        auc = data["metrics"]["roc_auc"]
        plt.plot(fpr, tpr, label=f"{model_name} (AUC={auc:.4f})")

    plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve Comparison — All Models')
    plt.legend(loc='lower right')
    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f"{save_dir}/roc_curve_comparison.png", dpi=150)
    plt.close()


def plot_precision_recall_curves(results: dict, y_test, save_dir: str = RESULTS_DIR):
    """Plots Precision-Recall curves — more informative than ROC for imbalanced data."""
    plt.figure(figsize=(9, 7))

    for model_name, data in results.items():
        precision, recall, _ = precision_recall_curve(y_test, data["y_proba"])
        pr_auc = data["metrics"]["pr_auc"]
        plt.plot(recall, precision, label=f"{model_name} (PR-AUC={pr_auc:.4f})")

    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve Comparison — All Models')
    plt.legend(loc='lower left')
    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f"{save_dir}/pr_curve_comparison.png", dpi=150)
    plt.close()


def plot_metrics_comparison_bar(comparison_df: pd.DataFrame, save_dir: str = RESULTS_DIR):
    """Grouped bar chart comparing all metrics across all models."""
    metrics_to_plot = ['precision', 'recall', 'f1_score', 'roc_auc']
    df_plot = comparison_df.set_index('model')[metrics_to_plot]

    df_plot.plot(kind='bar', figsize=(12, 6), colormap='viridis')
    plt.title('Model Comparison Across Key Metrics')
    plt.ylabel('Score')
    plt.xticks(rotation=30, ha='right')
    plt.ylim(0, 1.05)
    plt.legend(loc='lower right')
    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f"{save_dir}/model_comparison_bar.png", dpi=150)
    plt.close()


def run_full_evaluation(trained_models: dict, X_test, y_test):
    """
    Evaluates all trained models, generates all comparison charts,
    saves a comparison CSV, and returns the best model name.
    """
    results = {}
    all_metrics = []

    for model_name, model in trained_models.items():
        metrics, y_pred, y_proba = evaluate_model(model_name, model, X_test, y_test)
        results[model_name] = {"metrics": metrics, "y_pred": y_pred, "y_proba": y_proba}
        all_metrics.append(metrics)
        plot_confusion_matrix(model_name, y_test, y_pred)

    comparison_df = pd.DataFrame(all_metrics).sort_values(by="f1_score", ascending=False)

    os.makedirs(REPORTS_DIR, exist_ok=True)
    comparison_df.to_csv(f"{REPORTS_DIR}/model_comparison.csv", index=False)
    logger.info(f"Saved comparison table to {REPORTS_DIR}/model_comparison.csv")

    plot_all_roc_curves(results, y_test)
    plot_precision_recall_curves(results, y_test)
    plot_metrics_comparison_bar(comparison_df)

    best_model_name = comparison_df.iloc[0]["model"]
    logger.info(f"BEST MODEL (by F1-score): {best_model_name}")
    logger.info(f"\n{comparison_df.to_string(index=False)}")

    return comparison_df, best_model_name, results


if __name__ == "__main__":
    config = load_config()
    trained_models, X_test, y_test = run_all_training(config_path="config/config.yaml")
    comparison_df, best_model_name, results = run_full_evaluation(trained_models, X_test, y_test)

    print("\n=== MODEL COMPARISON TABLE ===")
    print(comparison_df.to_string(index=False))
    print(f"\n🏆 Best model recommended: {best_model_name}")