import pandas as pd
import numpy as np
import joblib
import json
import os

from src.preprocessing.feature_engineering import engineer_features
from src.prediction.explain import get_shap_explainer, explain_single_prediction
from src.utils.logger import get_logger

logger = get_logger(__name__)

PRODUCTION_DIR = "models/production"

# Fields expected in a RAW transaction, exactly as they appear in creditcard.csv
RAW_INPUT_COLUMNS = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]


class FraudPredictor:
    """
    Loads the production model bundle ONCE and exposes a clean
    predict() method. Designed to be instantiated once at Flask
    app startup (not per-request) for performance.
    """

    def __init__(self, production_dir: str = PRODUCTION_DIR):
        logger.info(f"Loading production bundle from {production_dir}")

        self.model = joblib.load(os.path.join(production_dir, "model.pkl"))
        self.scaler = joblib.load(os.path.join(production_dir, "scaler.pkl"))

        with open(os.path.join(production_dir, "feature_columns.json"), "r") as f:
            self.feature_columns = json.load(f)

        with open(os.path.join(production_dir, "manifest.json"), "r") as f:
            self.manifest = json.load(f)

        self.explainer = get_shap_explainer(self.model, self.manifest.get("promoted_model_name", "model"))

        logger.info(f"Production model loaded: {self.manifest.get('promoted_model_name')}")
        logger.info(f"Expecting {len(self.feature_columns)} engineered features per transaction.")

    def _validate_raw_input(self, df: pd.DataFrame):
        """Ensures uploaded data has the required raw columns."""
        missing = [col for col in RAW_INPUT_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns in uploaded data: {missing}")

    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Runs the EXACT same feature engineering + scaling pipeline
        used during training (Step 3), then reorders columns to
        match training's feature_columns.json exactly.
        """
        df_raw = df[RAW_INPUT_COLUMNS].copy()
        df_engineered = engineer_features(df_raw)

        missing_cols = set(self.feature_columns) - set(df_engineered.columns)
        if missing_cols:
            raise ValueError(f"Feature engineering did not produce expected columns: {missing_cols}")

        df_engineered = df_engineered[self.feature_columns]  # enforce exact order

        scaled_array = self.scaler.transform(df_engineered)
        df_scaled = pd.DataFrame(scaled_array, columns=self.feature_columns, index=df_engineered.index)

        return df_scaled

    def predict_batch(self, df_raw: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
        """
        Predicts fraud for a batch of raw transactions (e.g. an
        uploaded CSV). Returns the original data plus prediction
        columns — no SHAP explanation here (too slow for large
        batches); use predict_single() for per-transaction explanations.
        """
        self._validate_raw_input(df_raw)
        X_scaled = self._prepare_features(df_raw)

        fraud_proba = self.model.predict_proba(X_scaled)[:, 1]
        fraud_pred = (fraud_proba >= threshold).astype(int)

        result = df_raw.copy()
        result["fraud_probability"] = np.round(fraud_proba, 4)
        result["fraud_prediction"] = fraud_pred
        result["risk_level"] = pd.cut(
            fraud_proba, bins=[-0.01, 0.3, 0.7, 1.01],
            labels=["Low", "Medium", "High"]
        )

        logger.info(f"Batch prediction complete: {len(result)} transactions, "
                    f"{fraud_pred.sum()} flagged as fraud.")

        return result

    def predict_single(self, transaction: dict, threshold: float = 0.5, explain: bool = True) -> dict:
        """
        Predicts fraud for ONE transaction (as a dict, e.g. from a
        JSON API request) and optionally attaches a SHAP explanation.
        This is the function the Flask /predict endpoint will call.
        """
        df_raw = pd.DataFrame([transaction])
        self._validate_raw_input(df_raw)

        X_scaled = self._prepare_features(df_raw)

        fraud_proba = float(self.model.predict_proba(X_scaled)[:, 1][0])
        fraud_pred = int(fraud_proba >= threshold)
        risk_level = "Low" if fraud_proba < 0.3 else "Medium" if fraud_proba < 0.7 else "High"

        response = {
            "fraud_probability": round(fraud_proba, 4),
            "fraud_prediction": fraud_pred,
            "risk_level": risk_level,
            "threshold_used": threshold
        }

        if explain:
            explanation = explain_single_prediction(self.explainer, X_scaled, top_n=5)
            response["explanation"] = explanation

        logger.info(f"Single prediction complete: proba={fraud_proba:.4f}, "
                    f"prediction={fraud_pred}, risk={risk_level}")

        return response


# Singleton instance pattern — Flask will import and reuse this same instance
_predictor_instance = None


def get_predictor() -> FraudPredictor:
    """Returns a cached singleton FraudPredictor so the model loads only once."""
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = FraudPredictor()
    return _predictor_instance


if __name__ == "__main__":
    # Quick manual test using one real row from the raw dataset
    predictor = get_predictor()

    raw_df = pd.read_csv("data/creditcard.csv")
    fraud_row = raw_df[raw_df["Class"] == 1].iloc[0].to_dict()
    fraud_row.pop("Class", None)  # remove label — we're pretending we don't know it

    print("\n=== SINGLE PREDICTION TEST (known fraud case) ===")
    result = predictor.predict_single(fraud_row)
    print(json.dumps(result, indent=2))

    print("\n=== BATCH PREDICTION TEST (first 20 rows) ===")
    batch_df = raw_df.drop(columns=["Class"]).head(20)
    batch_result = predictor.predict_batch(batch_df)
    print(batch_result[["Amount", "fraud_probability", "fraud_prediction", "risk_level"]].to_string(index=False))