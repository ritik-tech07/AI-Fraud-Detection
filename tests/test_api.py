import pytest
import os
import json


@pytest.fixture
def client():
    """Creates a Flask test client without starting a real server."""
    if not os.path.exists("models/production/model.pkl"):
        pytest.skip("Run Step 9 promote_model.py first before testing the API")

    import app as flask_app_module
    flask_app_module.app.config["TESTING"] = True
    with flask_app_module.app.test_client() as client:
        yield client


def test_health_endpoint(client):
    response = client.get("/api/health")
    assert response.status_code in (200, 503)
    data = response.get_json()
    assert "status" in data
    assert "model_loaded" in data


def test_model_status_endpoint(client):
    response = client.get("/api/model-status")
    assert response.status_code == 200
    data = response.get_json()
    assert "deployed_model" in data


def test_predict_endpoint_rejects_missing_body(client):
    response = client.post("/api/predict", json=None)
    assert response.status_code == 400


def test_predict_endpoint_valid_transaction(client, sample_raw_transaction):
    response = client.post("/api/predict", json=sample_raw_transaction)
    assert response.status_code == 200
    data = response.get_json()
    assert "fraud_probability" in data
    assert "risk_level" in data


def test_predict_batch_endpoint_rejects_missing_file(client):
    response = client.post("/api/predict-batch", data={})
    assert response.status_code == 400


def test_analytics_summary_endpoint(client):
    response = client.get("/api/analytics/summary")
    assert response.status_code == 200
    data = response.get_json()
    assert "total_single_predictions" in data