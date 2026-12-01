"""
tests/test_model.py
-------------------
Bộ kiểm thử tự động cho kiến trúc mô hình, huấn luyện và suy luận:
1. Huấn luyện mô hình ứng viên (Candidate) và quy chiếu (Baseline)
2. Thẩm định định dạng và độ tin cậy của chỉ số đánh giá
3. Kiểm thử suy luận phân loại rủi ro trên hai thuê bao mẫu SIM-01 và SIM-02
4. Kiểm thử lưu trữ và tái nạp mô hình nhị phân (joblib)
"""

import json
from pathlib import Path
import joblib
import pandas as pd
import pytest

from model import (
    FEATURE_NAMES,
    TARGET_COL,
    evaluate_model,
    load_data,
    load_model,
    predict_subscriber,
    save_model,
    train_baseline,
    train_candidate,
)


@pytest.fixture(scope="module")
def dataset():
    train_df = load_data("data/telecom_churn_train.csv")
    test_df = load_data("data/telecom_churn_test.csv")
    return train_df, test_df


@pytest.fixture(scope="module")
def candidate_model(dataset):
    train_df, _ = dataset
    return train_candidate(train_df[FEATURE_NAMES], train_df[TARGET_COL])


@pytest.fixture(scope="module")
def baseline_model(dataset):
    train_df, _ = dataset
    return train_baseline(train_df[FEATURE_NAMES], train_df[TARGET_COL])


def test_candidate_training_and_metrics(dataset, candidate_model):
    """Kiểm tra mô hình Candidate đạt Accuracy >= 90% và F1 >= 80% trên tập kiểm thử."""
    _, test_df = dataset
    metrics = evaluate_model(candidate_model, test_df[FEATURE_NAMES], test_df[TARGET_COL])

    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1_score" in metrics
    assert "roc_auc" in metrics

    assert metrics["accuracy"] >= 0.90, f"Accuracy mô hình không đạt 90%: {metrics['accuracy']}"
    assert metrics["f1_score"] >= 0.80, f"F1-Score mô hình không đạt 80%: {metrics['f1_score']}"


def test_candidate_outperforms_baseline(dataset, candidate_model, baseline_model):
    """Kiểm tra mô hình Candidate vượt trội so với Baseline Model."""
    _, test_df = dataset
    cand_metrics = evaluate_model(candidate_model, test_df[FEATURE_NAMES], test_df[TARGET_COL])
    base_metrics = evaluate_model(baseline_model, test_df[FEATURE_NAMES], test_df[TARGET_COL])

    assert cand_metrics["f1_score"] > base_metrics["f1_score"], "Candidate không vượt được Baseline về F1"
    assert cand_metrics["accuracy"] > base_metrics["accuracy"], "Candidate không vượt được Baseline về Accuracy"


def test_sim01_and_sim02_risk_predictions(candidate_model):
    """Kiểm thử suy luận rủi ro trên 2 ca thuê bao chuẩn: SIM-01 (LOW) và SIM-02 (CRITICAL/HIGH)."""
    sim01 = json.loads(Path("data/sample_subscriber_sim01.json").read_text(encoding="utf-8"))
    sim02 = json.loads(Path("data/sample_subscriber_sim02.json").read_text(encoding="utf-8"))

    pred1 = predict_subscriber(candidate_model, sim01)
    pred2 = predict_subscriber(candidate_model, sim02)

    assert pred1["churn_prediction"] == 0, "SIM-01 phải dự đoán không rời mạng (0)"
    assert pred1["risk_level"] == "LOW", f"SIM-01 kỳ vọng rủi ro LOW nhưng nhận {pred1['risk_level']}"
    assert pred1["churn_probability"] < 0.20, "Xác suất Churn của SIM-01 phải dưới 20%"

    assert pred2["churn_prediction"] == 1, "SIM-02 phải dự đoán rời mạng (1)"
    assert pred2["risk_level"] in ["HIGH", "CRITICAL"], f"SIM-02 kỳ vọng HIGH/CRITICAL nhưng nhận {pred2['risk_level']}"
    assert pred2["churn_probability"] >= 0.80, "Xác suất Churn của SIM-02 phải trên 80%"


def test_model_serialization(tmp_path, candidate_model, dataset):
    """Kiểm thử tính tương thích khi lưu và tải mô hình bằng joblib."""
    _, test_df = dataset
    temp_file = str(tmp_path / "temp_churn_model.joblib")
    save_model(candidate_model, temp_file)

    loaded = load_model(temp_file)
    orig_preds = candidate_model.predict(test_df[FEATURE_NAMES])
    loaded_preds = loaded.predict(test_df[FEATURE_NAMES])

    assert (orig_preds == loaded_preds).all(), "Dự đoán của mô hình sau khi nạp lại không trùng khớp!"
