"""
Single source of truth for all runtime configuration. Combines
config.yaml (structural/pipeline config) with .env (secrets/
environment-specific overrides like ports and thresholds).
Import `settings` from this module anywhere instead of re-reading
.env or config.yaml directly — keeps configuration access consistent
across preprocessing, training, and the Flask app.
"""
import os
from dotenv import load_dotenv
from src.utils.config_loader import load_config

load_dotenv()


class Settings:
    def __init__(self):
        self.config = load_config("config/config.yaml")

        # Flask
        self.flask_env = os.getenv("FLASK_ENV", "development")
        self.flask_debug = os.getenv("FLASK_DEBUG", "True").lower() == "true"
        self.flask_port = int(os.getenv("FLASK_PORT", 5000))

        # Paths
        self.database_path = os.getenv("DATABASE_PATH", "database/fraud_detection.db")
        self.model_dir = os.getenv("MODEL_DIR", "models/production")
        self.upload_folder = os.getenv("UPLOAD_FOLDER", "data/uploads")

        # Limits / thresholds
        self.max_upload_size_mb = int(os.getenv("MAX_UPLOAD_SIZE_MB", 50))
        self.fraud_threshold = float(os.getenv("FRAUD_THRESHOLD", 0.5))

        # Logging
        self.log_level = os.getenv("LOG_LEVEL", "INFO")
        self.log_dir = os.getenv("LOG_DIR", "logs")

    def as_dict(self):
        """Useful for a debug endpoint or startup log line."""
        return {
            "flask_env": self.flask_env,
            "flask_debug": self.flask_debug,
            "flask_port": self.flask_port,
            "database_path": self.database_path,
            "model_dir": self.model_dir,
            "fraud_threshold": self.fraud_threshold,
            "max_upload_size_mb": self.max_upload_size_mb,
            "log_level": self.log_level,
        }


settings = Settings()