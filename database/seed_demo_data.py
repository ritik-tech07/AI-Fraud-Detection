import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from database.db import init_db, get_session, PredictionHistory, UploadedFile
from src.utils.logger import get_logger

logger = get_logger(__name__)

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount_log", "Hour_sin", "Hour_cos"]


def seed_prediction_history(session, n_records: int = 300, days_back: int = 14):
    """
    Generates realistic-looking synthetic prediction history spread
    across the last `days_back` days, so the dashboard has data to
    chart immediately after cloning the repo.
    """
    logger.info(f"Seeding {n_records} synthetic prediction history records...")

    for _ in range(n_records):
        days_ago = random.uniform(0, days_back)
        timestamp = datetime.utcnow() - timedelta(days=days_ago)

        is_fraud = random.random() < 0.08  # seed at a higher rate than real data so charts look interesting

        if is_fraud:
            fraud_probability = round(random.uniform(0.55, 0.99), 4)
            amount = round(random.uniform(200, 3000), 2)
            risk_level = "High" if fraud_probability > 0.7 else "Medium"
        else:
            fraud_probability = round(random.uniform(0.0, 0.35), 4)
            amount = round(random.uniform(1, 500), 2)
            risk_level = "Low" if fraud_probability < 0.3 else "Medium"

        record = PredictionHistory(
            timestamp=timestamp,
            transaction_amount=amount,
            fraud_probability=fraud_probability,
            fraud_prediction=int(is_fraud),
            risk_level=risk_level,
            top_feature=random.choice(FEATURES),
            model_used="xgboost_tuned"
        )
        session.add(record)

    session.commit()
    logger.info("Prediction history seeding complete.")


def seed_upload_history(session, n_records: int = 10, days_back: int = 14):
    """Generates synthetic batch upload history."""
    logger.info(f"Seeding {n_records} synthetic upload history records...")

    for i in range(n_records):
        days_ago = random.uniform(0, days_back)
        timestamp = datetime.utcnow() - timedelta(days=days_ago)

        row_count = random.randint(100, 5000)
        fraud_count = random.randint(0, int(row_count * 0.05))

        record = UploadedFile(
            timestamp=timestamp,
            filename=f"transactions_batch_{i+1}.csv",
            row_count=row_count,
            fraud_count=fraud_count,
            fraud_rate=round(fraud_count / row_count, 4) if row_count > 0 else 0
        )
        session.add(record)

    session.commit()
    logger.info("Upload history seeding complete.")


def run_seed(clear_existing: bool = False):
    init_db()
    session = get_session()

    try:
        if clear_existing:
            logger.info("Clearing existing prediction_history and uploaded_files tables...")
            session.query(PredictionHistory).delete()
            session.query(UploadedFile).delete()
            session.commit()

        seed_prediction_history(session, n_records=300, days_back=14)
        seed_upload_history(session, n_records=10, days_back=14)
    finally:
        session.close()

    logger.info("Database seeding completed successfully.")


if __name__ == "__main__":
    run_seed(clear_existing=False)