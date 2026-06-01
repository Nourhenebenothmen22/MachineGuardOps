from unittest.mock import Mock

from fastapi.testclient import TestClient

from src.api.main import create_app


def test_health_reports_model_state():
    app = create_app()
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert "model_loaded" in response.json()


def test_predict_returns_expected_schema():
    app = create_app()
    app.state.model = Mock()
    app.state.model.predict.return_value = [0]
    app.state.model.predict_proba.return_value = [[0.92, 0.08]]
    app.state.metadata = {"model_version": "best_model.pkl"}
    client = TestClient(app)

    response = client.post(
        "/predict",
        json={
            "type": "L",
            "air_temperature": 298.1,
            "process_temperature": 308.6,
            "rotational_speed": 1551,
            "torque": 42.8,
            "tool_wear": 0,
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "machine_failure": 0,
        "label": "No failure expected",
        "failure_probability": 0.08,
        "model_version": "best_model.pkl",
    }


def test_predict_requires_model():
    app = create_app()
    app.state.model = None
    client = TestClient(app)

    response = client.post(
        "/predict",
        json={
            "type": "L",
            "air_temperature": 298.1,
            "process_temperature": 308.6,
            "rotational_speed": 1551,
            "torque": 42.8,
            "tool_wear": 0,
        },
    )

    assert response.status_code == 503
