import joblib
import json
import os
from datetime import datetime

from src.utils.logger import get_logger

logger = get_logger(__name__)


def save_model(model, model_name: str, metadata: dict, save_dir: str = "models"):
    """
    Saves a trained model with a timestamped version AND updates
    a 'latest' pointer copy. Also saves a metadata JSON file
    recording params, metrics, and training info for that version.

    Example files created:
        models/random_forest/v_20260716_153000.pkl
        models/random_forest/latest.pkl
        models/random_forest/v_20260716_153000_metadata.json
    """
    model_dir = os.path.join(save_dir, model_name)
    os.makedirs(model_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    version_name = f"v_{timestamp}"

    version_path = os.path.join(model_dir, f"{version_name}.pkl")
    latest_path = os.path.join(model_dir, "latest.pkl")
    metadata_path = os.path.join(model_dir, f"{version_name}_metadata.json")

    joblib.dump(model, version_path)
    joblib.dump(model, latest_path)

    metadata["model_name"] = model_name
    metadata["version"] = version_name
    metadata["saved_at"] = timestamp

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4, default=str)

    logger.info(f"Saved model '{model_name}' version '{version_name}' -> {version_path}")
    logger.info(f"Updated latest pointer -> {latest_path}")

    return version_path, latest_path


def load_latest_model(model_name: str, save_dir: str = "models"):
    """Loads the 'latest' version of a given model."""
    latest_path = os.path.join(save_dir, model_name, "latest.pkl")
    if not os.path.exists(latest_path):
        raise FileNotFoundError(f"No trained model found at {latest_path}")
    logger.info(f"Loading latest model from {latest_path}")
    return joblib.load(latest_path)