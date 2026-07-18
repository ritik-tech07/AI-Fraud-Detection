import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import os

from src.utils.logger import get_logger
from src.utils.model_versioning import load_latest_model
from src.training.train_models import load_processed_data

logger = get_logger(__name__)

RESULTS_DIR = "static/images"


def get_shap_explainer(model, model_name: str = "xgboost_tuned"):
    """
    Returns an appropriate SHAP explainer for the given model type.
    TreeExplainer is used for tree-based models (XGBoost, LightGBM,
    Random Forest) — it's exact and fast for tree ensembles.
    """
    logger.info(f"Building SHAP TreeExplainer for {model_name}")
    explainer = shap.TreeExplainer(model)
    return explainer


def compute_global_shap_values(explainer, X_sample: pd.DataFrame):
    """
    Computes SHAP values for a sample of data (global explainability).
    Using a sample (not the full test set) keeps this fast — SHAP
    computation scales with rows x features.
    """
    logger.info(f"Computing SHAP values for {X_sample.shape[0]} samples...")
    shap_values = explainer.shap_values(X_sample)
    return shap_values


def plot_global_summary(explainer, X_sample: pd.DataFrame, save_dir: str = RESULTS_DIR):
    """
    Generates the SHAP summary plot (beeswarm) — shows which features
    matter most overall, and whether high/low values push toward fraud.
    """
    shap_values = compute_global_shap_values(explainer, X_sample)

    plt.figure()
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f"{save_dir}/shap_summary_beeswarm.png", dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved SHAP beeswarm summary plot to {save_dir}/shap_summary_beeswarm.png")

    plt.figure()
    shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/shap_summary_bar.png", dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved SHAP bar summary plot to {save_dir}/shap_summary_bar.png")

    return shap_values


def get_top_global_features(explainer, X_sample: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """
    Returns a ranked DataFrame of the top_n most important features
    globally, based on mean absolute SHAP value.
    """
    shap_values = compute_global_shap_values(explainer, X_sample)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    importance_df = pd.DataFrame({
        "feature": X_sample.columns,
        "mean_abs_shap": mean_abs_shap
    }).sort_values(by="mean_abs_shap", ascending=False).reset_index(drop=True)

    return importance_df.head(top_n)


def explain_single_prediction(explainer, X_row: pd.DataFrame, top_n: int = 5) -> dict:
    """
    Explains ONE transaction's prediction — this is what the Flask API
    will call to return a human-readable explanation alongside
    a fraud prediction.

    X_row: a single-row DataFrame (the transaction being predicted).

    Returns a dict like:
    {
        "top_contributing_features": [
            {"feature": "V14", "shap_value": -2.34, "direction": "increases fraud risk"},
            {"feature": "Amount_log", "shap_value": 1.02, "direction": "increases fraud risk"},
            ...
        ],
        "base_value": 0.0017,
        "prediction_value": 0.94
    }
    """
    shap_values = explainer.shap_values(X_row)

    # TreeExplainer on binary classifiers can return array shape (1, n_features)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # class 1 (fraud) contributions

    row_shap = shap_values[0]
    feature_names = X_row.columns.tolist()

    contributions = pd.DataFrame({
        "feature": feature_names,
        "shap_value": row_shap
    })
    contributions["abs_value"] = contributions["shap_value"].abs()
    contributions = contributions.sort_values(by="abs_value", ascending=False).head(top_n)

    top_features = []
    for _, row in contributions.iterrows():
        direction = "increases fraud risk" if row["shap_value"] > 0 else "decreases fraud risk"
        top_features.append({
            "feature": row["feature"],
            "shap_value": round(float(row["shap_value"]), 4),
            "direction": direction
        })

    base_value = float(explainer.expected_value if not isinstance(explainer.expected_value, np.ndarray)
                        else explainer.expected_value[1])

    explanation = {
        "top_contributing_features": top_features,
        "base_value": round(base_value, 4)
    }

    return explanation


def plot_waterfall_for_transaction(explainer, X_row: pd.DataFrame, save_path: str = None):
    """
    Generates a SHAP waterfall plot for a single transaction —
    shows exactly how each feature pushed the prediction from the
    base rate toward the final fraud probability. Great for a
    dashboard 'explain this prediction' visual.
    """
    shap_values = explainer(X_row)

    plt.figure()
    shap.plots.waterfall(shap_values[0], show=False)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved SHAP waterfall plot to {save_path}")

    plt.close()


def run_shap_analysis(model_name: str = "xgboost_tuned", sample_size: int = 1000):
    """
    Full SHAP analysis pipeline:
    - Loads the production model
    - Computes global feature importance + summary plots
    - Generates an example single-transaction waterfall explanation
    """
    model = load_latest_model(model_name)
    explainer = get_shap_explainer(model, model_name)

    X_train, X_test, y_train, y_test = load_processed_data()

    # Use a sample for speed — SHAP on full 56K test rows would be slow
    X_sample = X_test.sample(n=min(sample_size, len(X_test)), random_state=42)

    logger.info("Generating global SHAP summary plots...")
    plot_global_summary(explainer, X_sample)

    top_features = get_top_global_features(explainer, X_sample, top_n=10)
    logger.info(f"Top 10 globally important features:\n{top_features.to_string(index=False)}")
    top_features.to_csv("reports/shap_top_features.csv", index=False)

    # Example: explain one actual fraud case from the test set
    fraud_indices = y_test[y_test == 1].index
    if len(fraud_indices) > 0:
        example_idx = fraud_indices[0]
        example_row = X_test.loc[[example_idx]]

        explanation = explain_single_prediction(explainer, example_row)
        logger.info(f"Example fraud explanation (row index {example_idx}):\n{explanation}")

        plot_waterfall_for_transaction(
            explainer, example_row,
            save_path=f"{RESULTS_DIR}/shap_waterfall_example_fraud.png"
        )

    logger.info("SHAP analysis completed successfully.")
    return explainer, top_features


if __name__ == "__main__":
    run_shap_analysis(model_name="xgboost_tuned", sample_size=1000)