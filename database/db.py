import os
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime, Text
from sqlalchemy.orm import declarative_base, sessionmaker
from dotenv import load_dotenv
from datetime import timedelta as pd_timedelta

load_dotenv()

Base = declarative_base()

DATABASE_PATH = os.getenv("DATABASE_PATH", "database/fraud_detection.db")
os.makedirs(os.path.dirname(DATABASE_PATH), exist_ok=True)

engine = create_engine(f"sqlite:///{DATABASE_PATH}", echo=False)
SessionLocal = sessionmaker(bind=engine)


class PredictionHistory(Base):
    """Stores every single-transaction prediction made through the API."""
    __tablename__ = "prediction_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    transaction_amount = Column(Float, nullable=True)
    fraud_probability = Column(Float, nullable=False)
    fraud_prediction = Column(Integer, nullable=False)
    risk_level = Column(String(20), nullable=False)
    top_feature = Column(String(50), nullable=True)
    model_used = Column(String(100), nullable=True)


class UploadedFile(Base):
    """Stores metadata about every CSV batch upload processed."""
    __tablename__ = "uploaded_files"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    filename = Column(String(255), nullable=False)
    row_count = Column(Integer, nullable=False)
    fraud_count = Column(Integer, nullable=False)
    fraud_rate = Column(Float, nullable=False)


def init_db():
    """Creates all tables if they don't already exist."""
    Base.metadata.create_all(bind=engine)


def get_session():
    """Returns a new database session."""
    return SessionLocal()


def log_single_prediction(session, transaction_amount, fraud_probability,
                           fraud_prediction, risk_level, top_feature=None, model_used=None):
    record = PredictionHistory(
        transaction_amount=transaction_amount,
        fraud_probability=fraud_probability,
        fraud_prediction=fraud_prediction,
        risk_level=risk_level,
        top_feature=top_feature,
        model_used=model_used
    )
    session.add(record)
    session.commit()
    return record.id


def log_batch_upload(session, filename, row_count, fraud_count):
    fraud_rate = fraud_count / row_count if row_count > 0 else 0
    record = UploadedFile(
        filename=filename,
        row_count=row_count,
        fraud_count=fraud_count,
        fraud_rate=fraud_rate
    )
    session.add(record)
    session.commit()
    return record.id


def get_recent_predictions(session, limit=50):
    return (
        session.query(PredictionHistory)
        .order_by(PredictionHistory.timestamp.desc())
        .limit(limit)
        .all()
    )


def get_recent_uploads(session, limit=20):
    return (
        session.query(UploadedFile)
        .order_by(UploadedFile.timestamp.desc())
        .limit(limit)
        .all()
    )

from sqlalchemy import func


def get_analytics_summary(session):
    """
    Returns high-level KPI numbers for the dashboard's top cards:
    total predictions, total fraud detected, overall fraud rate,
    and total batch files processed.
    """
    total_predictions = session.query(func.count(PredictionHistory.id)).scalar() or 0
    total_fraud = session.query(func.count(PredictionHistory.id)).filter(
        PredictionHistory.fraud_prediction == 1
    ).scalar() or 0

    avg_probability = session.query(func.avg(PredictionHistory.fraud_probability)).scalar() or 0
    total_files = session.query(func.count(UploadedFile.id)).scalar() or 0

    total_batch_transactions = session.query(func.sum(UploadedFile.row_count)).scalar() or 0
    total_batch_fraud = session.query(func.sum(UploadedFile.fraud_count)).scalar() or 0

    fraud_rate = (total_fraud / total_predictions) if total_predictions > 0 else 0

    return {
        "total_single_predictions": total_predictions,
        "total_fraud_detected_single": total_fraud,
        "fraud_rate_single": round(fraud_rate, 4),
        "average_fraud_probability": round(float(avg_probability), 4),
        "total_files_processed": total_files,
        "total_batch_transactions": int(total_batch_transactions),
        "total_batch_fraud_detected": int(total_batch_fraud),
    }


def get_risk_distribution(session):
    """
    Returns counts grouped by risk_level (Low/Medium/High) for a
    pie/donut chart on the dashboard.
    """
    rows = (
        session.query(PredictionHistory.risk_level, func.count(PredictionHistory.id))
        .group_by(PredictionHistory.risk_level)
        .all()
    )
    return {risk: count for risk, count in rows}


def get_fraud_trend(session, days: int = 7):
    """
    Returns daily prediction counts and fraud counts for the last
    `days` days — powers a line/bar chart of fraud trend over time.
    """
    cutoff = datetime.utcnow() - pd_timedelta(days=days)

    rows = (
        session.query(
            func.date(PredictionHistory.timestamp).label("date"),
            func.count(PredictionHistory.id).label("total"),
            func.sum(PredictionHistory.fraud_prediction).label("fraud_count")
        )
        .filter(PredictionHistory.timestamp >= cutoff)
        .group_by(func.date(PredictionHistory.timestamp))
        .order_by(func.date(PredictionHistory.timestamp))
        .all()
    )

    trend = []
    for row in rows:
        trend.append({
            "date": str(row.date),
            "total_transactions": int(row.total),
            "fraud_count": int(row.fraud_count or 0)
        })

    return trend


def get_top_contributing_features(session, limit: int = 10):
    """
    Returns the most frequently occurring 'top_feature' across
    all logged predictions — a quick proxy for which features
    most often drive fraud flags in production traffic.
    """
    rows = (
        session.query(PredictionHistory.top_feature, func.count(PredictionHistory.id).label("count"))
        .filter(PredictionHistory.top_feature.isnot(None))
        .group_by(PredictionHistory.top_feature)
        .order_by(func.count(PredictionHistory.id).desc())
        .limit(limit)
        .all()
    )
    return [{"feature": f, "count": c} for f, c in rows]