"""
Tests for the Vercel FastAPI ASGI entrypoint in app.py.
"""

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_root_html():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Aircraft Engine Predictive Maintenance System" in resp.text


def test_health_endpoint():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_fleet_overview_fd001():
    resp = client.get("/api/fleet?dataset=FD001&rul_clip=125")
    assert resp.status_code == 200
    data = resp.json()
    assert data["audit"]["num_units"] == 100
    assert len(data["dispatch"]) == 100
    assert len(data["benchmark"]) >= 4


def test_unit_and_sensor_endpoints():
    unit_resp = client.get("/api/unit/1?dataset=FD001")
    assert unit_resp.status_code == 200
    assert unit_resp.json()["unit_nr"] == 1

    sensor_resp = client.get("/api/sensor/s_3?dataset=FD001&units=1,2")
    assert sensor_resp.status_code == 200
    assert len(sensor_resp.json()["traces"]) == 2


def test_manual_predict_and_dispatch_csv():
    pred_resp = client.post("/api/predict", json={"dataset": "FD001", "time_cycles": 150, "s_3": 1595.0})
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert "predicted_rul" in body
    assert body["risk"]["tier"] in {"CRITICAL", "HIGH", "MEDIUM", "LOW"}

    csv_resp = client.get("/api/dispatch.csv?dataset=FD001")
    assert csv_resp.status_code == 200
    assert "Unit ID,Flight Cycles,Predicted RUL (Cycles)" in csv_resp.text
