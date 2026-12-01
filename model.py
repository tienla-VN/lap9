"""
model.py
--------
Module xử lý dữ liệu, định nghĩa kiến trúc mô hình, huấn luyện, đánh giá
và suy luận rủi ro rời mạng (Churn Prediction) cho bài thực hành CI/CD MLOps.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES: List[str] = [
    "Call Failure",
    "Complains",
    "Subscription Length",
    "Charge Amount",
    "Seconds of Use",
    "Frequency of use",
    "Frequency of SMS",
    "Distinct Called Numbers",
    "Age Group",
    "Tariff Plan",
    "Status",
    "Age",
    "Customer Value",
]

TARGET_COL: str = "Churn"


def load_data(csv_path: str) -> pd.DataFrame:
    """Tải tập dữ liệu từ file CSV."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu: {csv_path}")
    df = pd.read_csv(path)
    return df


def validate_dataset(df: pd.DataFrame, schema_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Kiểm tra chất lượng và tính toàn vẹn của dữ liệu theo schema định nghĩa.
    Xác thực: số cột, tên cột, null/missing values, kiểu dữ liệu và khoảng giá trị hợp lệ.
    """
    issues = []
    
    # 1. Kiểm tra cột dữ liệu bắt buộc
    missing_features = [col for col in FEATURE_NAMES if col not in df.columns]
    if missing_features:
        issues.append(f"Dữ liệu thiếu các cột đặc trưng bắt buộc: {missing_features}")

    if TARGET_COL in df.columns:
        unique_targets = set(df[TARGET_COL].unique())
        if not unique_targets.issubset({0, 1}):
            issues.append(f"Cột nhãn {TARGET_COL} chứa giá trị không hợp lệ: {unique_targets}. Chỉ chấp nhận {{0, 1}}.")

    # 2. Kiểm tra dữ liệu khuyết thiếu (Null/NaN)
    null_counts = df[FEATURE_NAMES].isnull().sum().to_dict()
    cols_with_null = {k: int(v) for k, v in null_counts.items() if v > 0}
    if cols_with_null:
        issues.append(f"Phát hiện ô dữ liệu rỗng (Null/NaN) tại các cột: {cols_with_null}")

    # 3. Kiểm tra các ràng buộc logic nghiệp vụ viễn thông
    if "Subscription Length" in df.columns and (df["Subscription Length"] < 0).any():
        issues.append("Cột 'Subscription Length' chứa giá trị âm, vi phạm logic nghiệp vụ")

    if "Seconds of Use" in df.columns and (df["Seconds of Use"] < 0).any():
        issues.append("Cột 'Seconds of Use' chứa giá trị âm, vi phạm logic nghiệp vụ")

    if "Status" in df.columns:
        invalid_status = df[~df["Status"].isin([1, 2])]
        if not invalid_status.empty:
            issues.append("Cột 'Status' chỉ nhận giá trị 1 (Active) hoặc 2 (Inactive/At Risk)")

    is_valid = len(issues) == 0
    return {
        "status": "PASSED" if is_valid else "FAILED",
        "is_valid": is_valid,
        "total_rows": len(df),
        "num_features": len(FEATURE_NAMES),
        "issues": issues,
        "class_distribution": df[TARGET_COL].value_counts().to_dict() if TARGET_COL in df.columns else None,
    }


def train_candidate(X_train: pd.DataFrame, y_train: pd.Series) -> Any:
    """
    Huấn luyện mô hình ứng viên (Candidate Model):
    Sử dụng GradientBoostingClassifier với tham số tối ưu hóa cho bài toán phân loại Churn.
    """
    model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=4,
        random_state=42,
    )
    model.fit(X_train[FEATURE_NAMES], y_train)
    return model


def train_baseline(X_train: pd.DataFrame, y_train: pd.Series) -> Any:
    """
    Huấn luyện mô hình quy chiếu (Baseline Model):
    Sử dụng Pipeline StandardScaler + LogisticRegression làm chuẩn đối đầu tối thiểu.
    """
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("logistic_regression", LogisticRegression(random_state=42, max_iter=1000)),
    ])
    pipeline.fit(X_train[FEATURE_NAMES], y_train)
    return pipeline


def evaluate_model(model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
    """
    Đánh giá mô hình trên tập kiểm thử độc lập:
    Tính toán Accuracy, Precision, Recall, F1-Score, ROC-AUC.
    """
    features = X_test[FEATURE_NAMES]
    y_pred = model.predict(features)
    
    # Tính xác suất nếu mô hình hỗ trợ predict_proba
    y_prob = None
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(features)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
    }

    if y_prob is not None and len(np.unique(y_test)) > 1:
        metrics["roc_auc"] = round(float(roc_auc_score(y_test, y_prob)), 4)
    else:
        metrics["roc_auc"] = 0.0

    return metrics


def predict_subscriber(model: Any, subscriber_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Dự đoán nguy cơ rời mạng cho một thuê bao cụ thể và gán nhãn rủi ro 4 cấp độ:
    - LOW (< 0.20): Thuê bao trung thành, không cần can thiệp.
    - MEDIUM (0.20 - < 0.50): Có dấu hiệu suy giảm tương tác.
    - HIGH (0.50 - < 0.80): Nguy cơ rời mạng cao, cần ưu đãi cước/chăm sóc.
    - CRITICAL (>= 0.80): Nguy cơ rời mạng khẩn cấp, cần gọi CSKH trực tiếp trong 24h.
    """
    # Chuẩn bị DataFrame 1 dòng
    row_data = {col: subscriber_dict.get(col, 0) for col in FEATURE_NAMES}
    df_single = pd.DataFrame([row_data])[FEATURE_NAMES]

    prob = float(model.predict_proba(df_single)[0][1]) if hasattr(model, "predict_proba") else 0.5
    churn_pred = int(prob >= 0.5)

    if prob < 0.20:
        risk_level = "LOW"
        recommendation = "Duy trì chính sách chăm sóc tiêu chuẩn. Khách hàng đang gắn kết tốt."
    elif prob < 0.50:
        risk_level = "MEDIUM"
        recommendation = "Gửi thông báo ưu đãi gói cước data định kỳ, gợi ý nâng cấp gói dịch vụ."
    elif prob < 0.80:
        risk_level = "HIGH"
        recommendation = "Gán nhãn ưu tiên: Tặng voucher cước, chủ động khảo sát mức độ hài lòng."
    else:
        risk_level = "CRITICAL"
        recommendation = "BÁO ĐỘNG ĐỎ: Nhân viên CSKH gọi điện hỗ trợ trực tiếp giải quyết khiếu nại trong 24 giờ."

    return {
        "churn_prediction": churn_pred,
        "churn_probability": round(prob, 4),
        "risk_level": risk_level,
        "recommendation": recommendation,
    }


def save_model(model: Any, filepath: str) -> str:
    """Lưu trữ tạo phẩm mô hình nhị phân bằng joblib."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return str(path)


def load_model(filepath: str) -> Any:
    """Nạp tạo phẩm mô hình từ file nhị phân."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file mô hình tại: {filepath}")
    return joblib.load(path)
