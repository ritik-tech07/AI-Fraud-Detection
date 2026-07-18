import os
import json
import time
import pandas as pd
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv
from werkzeug.utils import secure_filename

from src.prediction.predict import get_predictor
from src.utils.logger import get_logger
from src.utils.exceptions import FraudDetectionError, InvalidInputError, FileTooLargeError
from database.db import (
    init_db, get_session, log_single_prediction,
    log_batch_upload, get_recent_predictions, get_recent_uploads
)

load_dotenv()
logger = get_logger("app")

app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app)

from src.utils.settings import settings

UPLOAD_FOLDER = settings.upload_folder
MAX_UPLOAD_SIZE_MB = settings.max_upload_size_mb
FRAUD_THRESHOLD = settings.fraud_threshold
ALLOWED_EXTENSIONS = {"csv"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE_MB * 1024 * 1024

init_db()

# Load model ONCE at app startup, not per-request
try:
    predictor = get_predictor()
    MODEL_LOAD_ERROR = None
    logger.info("Fraud predictor loaded successfully at startup.")
except Exception as e:
    predictor = None
    MODEL_LOAD_ERROR = str(e)
    logger.error(f"FAILED to load fraud predictor at startup: {e}")


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# -------------------- Error Handlers --------------------

@app.errorhandler(FraudDetectionError)
def handle_app_error(error):
    logger.error(f"Application error: {error.message}")
    response = jsonify(error.to_dict())
    response.status_code = error.status_code
    return response


@app.errorhandler(404)
def handle_404(error):
    return jsonify({"error": "Endpoint not found"}), 404


@app.errorhandler(500)
def handle_500(error):
    logger.error(f"Unhandled server error: {error}")
    return jsonify({"error": "Internal server error. Please check server logs."}), 500


# -------------------- Frontend Routes --------------------

@app.route("/")
def index():
    return render_template("index.html")


# -------------------- API Routes --------------------

@app.route("/api/health", methods=["GET"])
def health_check():
    """Simple health check — confirms the API is up and model is loaded."""
    status = "healthy" if predictor is not None else "degraded"
    response = {
        "status": status,
        "model_loaded": predictor is not None,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    if MODEL_LOAD_ERROR:
        response["model_error"] = MODEL_LOAD_ERROR
    return jsonify(response), 200 if predictor else 503


@app.route("/api/model-status", methods=["GET"])
def model_status():
    """Returns metadata about the currently deployed production model."""
    if predictor is None:
        raise FraudDetectionError("Model not loaded. Check server logs.", status_code=503)

    manifest = predictor.manifest
    return jsonify({
        "deployed_model": manifest.get("promoted_model_name"),
        "promoted_at": manifest.get("promoted_at"),
        "feature_count": manifest.get("feature_count"),
        "training_metadata": manifest.get("source_metadata", {}),
        "fraud_threshold": FRAUD_THRESHOLD
    }), 200


@app.route("/api/predict", methods=["POST"])
def predict_single():
    """
    Predicts fraud for a SINGLE transaction submitted as JSON.
    Expected body: {"Time": 0, "Amount": 149.62, "V1": -1.36, ..., "V28": -0.02}
    """
    if predictor is None:
        raise FraudDetectionError("Model not loaded. Check server logs.", status_code=503)

    data = request.get_json(silent=True)
    if not data:
        raise InvalidInputError("Request body must be valid JSON with transaction fields.")

    try:
        result = predictor.predict_single(data, threshold=FRAUD_THRESHOLD, explain=True)
    except ValueError as ve:
        raise InvalidInputError(str(ve))
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise FraudDetectionError(f"Prediction failed: {str(e)}", status_code=500)

    # Log to database
    session = get_session()
    try:
        top_feature = None
        if result.get("explanation", {}).get("top_contributing_features"):
            top_feature = result["explanation"]["top_contributing_features"][0]["feature"]

        log_single_prediction(
            session,
            transaction_amount=data.get("Amount"),
            fraud_probability=result["fraud_probability"],
            fraud_prediction=result["fraud_prediction"],
            risk_level=result["risk_level"],
            top_feature=top_feature,
            model_used=predictor.manifest.get("promoted_model_name")
        )
    finally:
        session.close()

    return jsonify(result), 200


@app.route("/api/predict-batch", methods=["POST"])
def predict_batch():
    """
    Predicts fraud for a batch of transactions uploaded as a CSV file.
    Expects a multipart/form-data request with field name 'file'.
    """
    if predictor is None:
        raise FraudDetectionError("Model not loaded. Check server logs.", status_code=503)

    if "file" not in request.files:
        raise InvalidInputError("No file part in request. Use form field name 'file'.")

    file = request.files["file"]
    if file.filename == "":
        raise InvalidInputError("No file selected.")

    if not allowed_file(file.filename):
        raise InvalidInputError("Only .csv files are supported.")

    filename = secure_filename(file.filename)
    filepath = os.path.join(UPLOAD_FOLDER, f"{int(time.time())}_{filename}")
    file.save(filepath)
    logger.info(f"Uploaded file saved to {filepath}")

    try:
        df_raw = pd.read_csv(filepath)
    except Exception as e:
        raise InvalidInputError(f"Could not parse CSV file: {str(e)}")

    try:
        result_df = predictor.predict_batch(df_raw, threshold=FRAUD_THRESHOLD)
    except ValueError as ve:
        raise InvalidInputError(str(ve))
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise FraudDetectionError(f"Batch prediction failed: {str(e)}", status_code=500)

    fraud_count = int(result_df["fraud_prediction"].sum())
    total_count = len(result_df)

    # Log upload summary to database
    session = get_session()
    try:
        log_batch_upload(session, filename=filename, row_count=total_count, fraud_count=fraud_count)
    finally:
        session.close()

    summary = {
        "filename": filename,
        "total_transactions": total_count,
        "fraud_detected": fraud_count,
        "fraud_rate": round(fraud_count / total_count, 4) if total_count > 0 else 0,
        "risk_breakdown": result_df["risk_level"].value_counts().to_dict(),
    }

    # Return top 100 rows in detail to avoid huge payloads; full CSV can be downloaded separately
    preview_columns = ["Amount", "fraud_probability", "fraud_prediction", "risk_level"]
    preview = result_df[preview_columns].head(100).to_dict(orient="records")

    return jsonify({"summary": summary, "preview": preview}), 200


@app.route("/api/history", methods=["GET"])
def prediction_history():
    """Returns recent single-transaction prediction history for the dashboard."""
    limit = request.args.get("limit", default=50, type=int)

    session = get_session()
    try:
        records = get_recent_predictions(session, limit=limit)
        history = [{
            "id": r.id,
            "timestamp": r.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "transaction_amount": r.transaction_amount,
            "fraud_probability": r.fraud_probability,
            "fraud_prediction": r.fraud_prediction,
            "risk_level": r.risk_level,
            "top_feature": r.top_feature,
            "model_used": r.model_used
        } for r in records]
    finally:
        session.close()

    return jsonify({"count": len(history), "history": history}), 200


@app.route("/api/uploads", methods=["GET"])
def upload_history():
    """Returns recent batch upload history."""
    session = get_session()
    try:
        records = get_recent_uploads(session)
        uploads = [{
            "id": r.id,
            "timestamp": r.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "filename": r.filename,
            "row_count": r.row_count,
            "fraud_count": r.fraud_count,
            "fraud_rate": round(r.fraud_rate, 4)
        } for r in records]
    finally:
        session.close()

    return jsonify({"count": len(uploads), "uploads": uploads}), 200

from database.db import (
    get_analytics_summary, get_risk_distribution,
    get_fraud_trend, get_top_contributing_features
)


@app.route("/api/analytics/summary", methods=["GET"])
def analytics_summary():
    """KPI summary cards for the dashboard home view."""
    session = get_session()
    try:
        summary = get_analytics_summary(session)
    finally:
        session.close()
    return jsonify(summary), 200


@app.route("/api/analytics/risk-distribution", methods=["GET"])
def analytics_risk_distribution():
    """Risk level breakdown (Low/Medium/High) for a pie/donut chart."""
    session = get_session()
    try:
        distribution = get_risk_distribution(session)
    finally:
        session.close()
    return jsonify(distribution), 200


@app.route("/api/analytics/trend", methods=["GET"])
def analytics_trend():
    """Daily fraud trend over the last N days for a line/bar chart."""
    days = request.args.get("days", default=7, type=int)
    session = get_session()
    try:
        trend = get_fraud_trend(session, days=days)
    finally:
        session.close()
    return jsonify({"days": days, "trend": trend}), 200


@app.route("/api/analytics/top-features", methods=["GET"])
def analytics_top_features():
    """Most frequent top-contributing SHAP features across all predictions."""
    limit = request.args.get("limit", default=10, type=int)
    session = get_session()
    try:
        top_features = get_top_contributing_features(session, limit=limit)
    finally:
        session.close()
    return jsonify({"top_features": top_features}), 200

@app.route("/api/settings", methods=["GET"])
def get_settings():
    """Exposes non-sensitive runtime configuration for debugging."""
    return jsonify(settings.as_dict()), 200


if __name__ == "__main__":
    logger.info(f"Starting Flask app with settings: {settings.as_dict()}")
    app.run(host="0.0.0.0", port=settings.flask_port, debug=settings.flask_debug)