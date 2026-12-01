"""
tests/test_serving.py
---------------------
Bộ kiểm thử tự động cho dịch vụ API phục vụ suy luận thời gian thực:
1. Endpoint /health (kiểm tra trạng thái sức khỏe dịch vụ)
2. Endpoint /predict với thuê bao SIM-01
3. Endpoint /predict với thuê bao SIM-02
4. Kiểm thử tính hợp lệ của dữ liệu đầu vào (Data Validation Error - HTTP 422)
"""

import json
from pathlib import Path
from fastapi.testclient import TestClient
import pytest

import app
from model import FEATURE_NAMES, TARGET_COL, load_data, train_candidate


@pytest.fixture(scope="module")
def client():
    # Thử nạp mô hình từ các vị trí tiêu chuẩn
    try:
        app.load_artifacts()
    except Exception:
        pass

    # Nếu chưa có mô hình sẵn trong build/ hoặc deployment/, tạo mô hình fixture tạm thời
    if app.MODEL is None:
        train_df = load_data("data/telecom_churn_train.csv")
        app.MODEL = train_candidate(train_df[FEATURE_NAMES], train_df[TARGET_COL])
        app.MODEL_SHA256 = "test-fixture-model-sha256"
        app.RUN_ID = "test-fixture-run"

    with TestClient(app.app) as test_client:
        yield test_client


def test_health_endpoint(client):
    """Kiểm tra phản hồi của endpoint /health."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ["ok", "degraded"]
    assert "version" in data
    assert "model_sha256" in data
    assert "run_id" in data


def test_predict_endpoint_sim01(client):
    """Kiểm tra suy luận cho thuê bao SIM-01 qua REST API."""
    sim01 = json.loads(Path("data/sample_subscriber_sim01.json").read_text(encoding="utf-8"))
    response = client.post("/predict", json=sim01)
    assert response.status_code == 200
    res = response.json()
    assert res["churn_prediction"] == 0
    assert res["risk_level"] == "LOW"
    assert res["churn_probability"] < 0.20
    assert "recommendation" in res


def test_predict_endpoint_sim02(client):
    """Kiểm tra suy luận cho thuê bao SIM-02 qua REST API."""
    sim02 = json.loads(Path("data/sample_subscriber_sim02.json").read_text(encoding="utf-8"))
    response = client.post("/predict", json=sim02)
    assert response.status_code == 200
    res = response.json()
    assert res["churn_prediction"] == 1
    assert res["risk_level"] in ["HIGH", "CRITICAL"]
    assert res["churn_probability"] >= 0.80


def test_predict_endpoint_validation_error(client):
    """Kiểm tra API từ chối các request vi phạm schema định nghĩa (HTTP 422)."""
    # Thiếu trường bắt buộc
    invalid_data = {
        "Call Failure": 0,
        "Subscription Length": 10,
        # Thiếu tất cả các trường còn lại
    }
    response = client.post("/predict", json=invalid_data)
    assert response.status_code == 422

    # Giá trị vi phạm ràng buộc (Subscription Length < 0)
    sim01 = json.loads(Path("data/sample_subscriber_sim01.json").read_text(encoding="utf-8"))
    sim01["Subscription Length"] = -10
    response = client.post("/predict", json=sim01)
    assert response.status_code == 422
