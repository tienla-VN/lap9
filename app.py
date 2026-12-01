"""
app.py
------
Dịch vụ REST API phục vụ suy luận thời gian thực cho mô hình dự đoán rời mạng
(Telecom Churn Prediction API) sử dụng khung làm việc FastAPI.
Được thiết kế để triển khai trong môi trường thử nghiệm (Sandbox) và sản xuất.
"""

from contextlib import asynccontextmanager
import datetime
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, status
import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

# Danh sách 13 đặc trưng cốt lõi
FEATURE_NAMES = [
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

# Mô hình và Metadata nạp trong bộ nhớ
MODEL = None
MODEL_SHA256 = "unknown"
RUN_ID = "unknown"


class SubscriberInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    case_id: Optional[str] = Field(None, description="Mã định danh thuê bao (tùy chọn)")
    call_failure: int = Field(..., alias="Call Failure", ge=0, description="Số cuộc gọi thất bại")
    complains: int = Field(..., alias="Complains", ge=0, le=1, description="Khiếu nại (0: Không, 1: Có)")
    subscription_length: int = Field(..., alias="Subscription Length", ge=0, description="Số tháng sử dụng")
    charge_amount: int = Field(..., alias="Charge Amount", ge=0, description="Hạng mức cước phát sinh")
    seconds_of_use: float = Field(..., alias="Seconds of Use", ge=0.0, description="Tổng số giây gọi")
    frequency_of_use: int = Field(..., alias="Frequency of use", ge=0, description="Số cuộc gọi thực hiện")
    frequency_of_sms: int = Field(..., alias="Frequency of SMS", ge=0, description="Số tin nhắn SMS gửi đi")
    distinct_called_numbers: int = Field(..., alias="Distinct Called Numbers", ge=0, description="Số thuê bao khác biệt liên lạc")
    age_group: int = Field(..., alias="Age Group", ge=1, le=5, description="Nhóm tuổi (1-5)")
    tariff_plan: int = Field(..., alias="Tariff Plan", ge=1, le=2, description="Gói cước (1: Trả trước, 2: Trả sau)")
    status: int = Field(..., alias="Status", ge=1, le=2, description="Trạng thái SIM (1: Active, 2: At-risk)")
    age: int = Field(..., alias="Age", ge=10, le=120, description="Tuổi khách hàng")
    customer_value: float = Field(..., alias="Customer Value", ge=0.0, description="Điểm giá trị khách hàng")


class PredictionOutput(BaseModel):
    case_id: Optional[str]
    churn_prediction: int
    churn_probability: float
    risk_level: str
    recommendation: str
    model_sha256: str
    run_id: str
    timestamp: str


class HealthOutput(BaseModel):
    status: str
    version: str
    model_loaded: bool
    model_sha256: str
    run_id: str


def find_model_file() -> Path:
    """Xác định vị trí file model.joblib theo thứ tự ưu tiên."""
    candidates = [
        os.environ.get("MODEL_PATH"),
        "model.joblib",
        "deployment/model.joblib",
        "build/model.joblib",
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return Path(c)
    raise FileNotFoundError("Không tìm thấy file model.joblib ở bất kỳ vị trí ứng viên nào.")


def find_run_file() -> Optional[Path]:
    """Xác định vị trí file run.json."""
    candidates = ["run.json", "deployment/run.json", "build/run.json"]
    for c in candidates:
        if Path(c).is_file():
            return Path(c)
    return None


def load_artifacts():
    """Khởi tạo và nạp mô hình vào bộ nhớ."""
    global MODEL, MODEL_SHA256, RUN_ID
    try:
        model_file = find_model_file()
        MODEL = joblib.load(model_file)
        MODEL_SHA256 = hashlib.sha256(model_file.read_bytes()).hexdigest()

        run_file = find_run_file()
        if run_file:
            run_data = json.loads(run_file.read_text(encoding="utf-8"))
            RUN_ID = run_data.get("run_id", "local")

        print(f"[API Startup] Nạp mô hình thành công từ {model_file} | SHA-256: {MODEL_SHA256[:12]} | Run ID: {RUN_ID}")
    except Exception as e:
        print(f"[API Startup Cảnh báo] Chưa thể nạp mô hình: {e}")


# Alias cho backward-compatibility
load_artifacts_on_startup = load_artifacts


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    """Quản lý vòng đời khởi động và dừng của FastAPI app."""
    load_artifacts()
    yield


# Khởi tạo FastAPI Application
app = FastAPI(
    title="Viettel Telecom Churn Prediction API",
    description="API suy luận dự đoán nguy cơ rời mạng của thuê bao viễn thông Viettel",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthOutput, summary="Kiểm tra trạng thái dịch vụ (Health Check)")
def health():
    """Endpoint kiểm tra tính sẵn sàng của API phục vụ CI/CD Smoke Testing."""
    return HealthOutput(
        status="ok" if MODEL is not None else "degraded",
        version="1.0.0",
        model_loaded=MODEL is not None,
        model_sha256=MODEL_SHA256,
        run_id=RUN_ID,
    )


@app.post("/predict", response_model=PredictionOutput, summary="Suy luận rủi ro rời mạng thuê bao")
def predict(subscriber: SubscriberInput):
    """Suy luận dự đoán Churn và phân loại mức độ rủi ro (LOW, MEDIUM, HIGH, CRITICAL)."""
    if MODEL is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Mô hình chưa được nạp vào bộ nhớ phục vụ suy luận.",
        )

    # Chuyển đổi dữ liệu sang DataFrame đúng thứ tự các cột
    row_dict = {
        "Call Failure": subscriber.call_failure,
        "Complains": subscriber.complains,
        "Subscription Length": subscriber.subscription_length,
        "Charge Amount": subscriber.charge_amount,
        "Seconds of Use": subscriber.seconds_of_use,
        "Frequency of use": subscriber.frequency_of_use,
        "Frequency of SMS": subscriber.frequency_of_sms,
        "Distinct Called Numbers": subscriber.distinct_called_numbers,
        "Age Group": subscriber.age_group,
        "Tariff Plan": subscriber.tariff_plan,
        "Status": subscriber.status,
        "Age": subscriber.age,
        "Customer Value": subscriber.customer_value,
    }

    df_single = pd.DataFrame([row_dict])[FEATURE_NAMES]

    prob = float(MODEL.predict_proba(df_single)[0][1]) if hasattr(MODEL, "predict_proba") else 0.5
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

    return PredictionOutput(
        case_id=subscriber.case_id,
        churn_prediction=churn_pred,
        churn_probability=round(prob, 4),
        risk_level=risk_level,
        recommendation=recommendation,
        model_sha256=MODEL_SHA256,
        run_id=RUN_ID,
        timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    )
