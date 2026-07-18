import os
import json
import shutil
import joblib
from datetime import datetime

from src.utils.logger import get_logger
from src.utils.config_loader import load_config
from src.training.train_models import load_processed_data

logger = get_logger(__name__)

PRODUCTION_DIR = "models/production"


def promote_model(model_name: str = "xgboost_tuned", config_path: str = "config/config.yaml"):
    """
    Promotes a chosen trained model (e.g. 'xgboost_tuned') to
    models/production/ as the single deployed bundle. Copies:
      - the model itself (model.pkl)
      - the fitted scaler (scaler.pkl)
      - the exact training feature column order (feature_columns.json)
      - a manifest.json documenting what's deployed and when
    """
    config = load_config(config_path)
    save_dir = config["models"]["save_dir"]
    scaler_path = config["scaling"]["scaler_path"]

    source_model_path = os.path.join(save_dir, model_name, "latest.pkl")
    source_metadata_glob = os.path.join(save_dir, model_name)

    if not os.path.exists(source_model_path):
        raise FileNotFoundError(
            f"No trained model found at {source_model_path}. Train/tune '{model_name}' first."
        )

    os.makedirs(PRODUCTION_DIR, exist_ok=True)

    # 1. Copy model
    dest_model_path = os.path.join(PRODUCTION_DIR, "model.pkl")
    shutil.copyfile(source_model_path, dest_model_path)
    logger.info(f"Copied model '{model_name}' -> {dest_model_path}")

    # 2. Copy scaler
    dest_scaler_path = os.path.join(PRODUCTION_DIR, "scaler.pkl")
    shutil.copyfile(scaler_path, dest_scaler_path)
    logger.info(f"Copied scaler -> {dest_scaler_path}")

    # 3. Save exact feature column order (from processed training data)
    X_train, _, _, _ = load_processed_data(config["data"]["processed_dir"])
    feature_columns = X_train.columns.tolist()

    with open(os.path.join(PRODUCTION_DIR, "feature_columns.json"), "w") as f:
        json.dump(feature_columns, f, indent=4)
    logger.info(f"Saved {len(feature_columns)} feature columns to feature_columns.json")

    # 4. Find latest metadata JSON for this model to copy key training info
    metadata_files = [
        f for f in os.listdir(source_metadata_glob)
        if f.endswith("_metadata.json")
    ]
    latest_metadata = {}
    if metadata_files:
        latest_metadata_file = sorted(metadata_files)[-1]
        with open(os.path.join(source_metadata_glob, latest_metadata_file), "r") as f:
            latest_metadata = json.load(f)

    # 5. Write manifest
    manifest = {
        "promoted_model_name": model_name,
        "promoted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_metadata": latest_metadata,
        "feature_count": len(feature_columns),
        "notes": "This bundle is the single production-deployed model used by the Flask API."
    }

    with open(os.path.join(PRODUCTION_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=4, default=str)

    logger.info(f"Model '{model_name}' successfully promoted to production.")
    logger.info(f"Production bundle location: {PRODUCTION_DIR}/")

    return PRODUCTION_DIR


if __name__ == "__main__":
    promote_model(model_name="xgboost_tuned")