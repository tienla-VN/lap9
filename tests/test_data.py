"""
tests/test_data.py
------------------
Bộ kiểm thử tự động về chất lượng và tính toàn vẹn của dữ liệu viễn thông:
1. Kiểm tra sự tồn tại của file dữ liệu
2. Kiểm tra danh sách 13 đặc trưng cốt lõi và cột nhãn
3. Kiểm tra dữ liệu khuyết thiếu (null/NaN)
4. Kiểm tra phân phối nhãn rời mạng (Churn)
5. Kiểm tra hàm thẩm định validate_dataset
"""

from pathlib import Path
import pandas as pd
import pytest

from model import FEATURE_NAMES, TARGET_COL, load_data, validate_dataset


def test_dataset_files_exist():
    """Kiểm tra sự tồn tại của cả hai tập dữ liệu train và test."""
    train_path = Path("data/telecom_churn_train.csv")
    test_path = Path("data/telecom_churn_test.csv")
    assert train_path.is_file(), "File data/telecom_churn_train.csv không tồn tại!"
    assert test_path.is_file(), "File data/telecom_churn_test.csv không tồn tại!"


def test_dataset_schema_and_columns():
    """Kiểm tra đúng và đủ 13 cột đặc trưng viễn thông và cột nhãn Churn."""
    train_df = load_data("data/telecom_churn_train.csv")
    test_df = load_data("data/telecom_churn_test.csv")

    for col in FEATURE_NAMES:
        assert col in train_df.columns, f"Thiếu cột đặc trưng '{col}' trong tập train"
        assert col in test_df.columns, f"Thiếu cột đặc trưng '{col}' trong tập test"

    assert TARGET_COL in train_df.columns, f"Thiếu cột nhãn '{TARGET_COL}' trong tập train"
    assert TARGET_COL in test_df.columns, f"Thiếu cột nhãn '{TARGET_COL}' trong tập test"


def test_no_null_values():
    """Kiểm tra không có bất kỳ ô dữ liệu nào bị khuyết thiếu (NaN/Null)."""
    train_df = load_data("data/telecom_churn_train.csv")
    test_df = load_data("data/telecom_churn_test.csv")

    assert train_df[FEATURE_NAMES].isnull().sum().sum() == 0, "Tập train chứa giá trị Null/NaN!"
    assert test_df[FEATURE_NAMES].isnull().sum().sum() == 0, "Tập test chứa giá trị Null/NaN!"


def test_target_values_and_distribution():
    """Kiểm tra nhãn Churn chỉ gồm {0, 1} và tỷ lệ rời mạng nằm trong khoảng hợp lý (5% - 40%)."""
    train_df = load_data("data/telecom_churn_train.csv")
    test_df = load_data("data/telecom_churn_test.csv")

    assert set(train_df[TARGET_COL].unique()).issubset({0, 1}), "Nhãn train chứa giá trị ngoài {0, 1}"
    assert set(test_df[TARGET_COL].unique()).issubset({0, 1}), "Nhãn test chứa giá trị ngoài {0, 1}"

    train_churn_rate = train_df[TARGET_COL].mean()
    assert 0.05 <= train_churn_rate <= 0.40, f"Tỷ lệ rời mạng train bất thường: {train_churn_rate:.2%}"


def test_validate_dataset_function():
    """Kiểm tra hàm validate_dataset trả về status PASSED cho tập dữ liệu chuẩn."""
    train_df = load_data("data/telecom_churn_train.csv")
    res = validate_dataset(train_df)
    assert res["status"] == "PASSED"
    assert res["is_valid"] is True
    assert len(res["issues"]) == 0


def test_validate_dataset_rejects_anomalies():
    """Kiểm tra hàm validate_dataset phát hiện đúng lỗi khi dữ liệu bị sửa đổi tiêu cực."""
    corrupted_df = pd.DataFrame({
        "Call Failure": [-5],  # Lỗi âm
        "Complains": [0],
        "Subscription Length": [-1],  # Lỗi âm
        "Charge Amount": [1],
        "Seconds of Use": [100.0],
        "Frequency of use": [10],
        "Frequency of SMS": [5],
        "Distinct Called Numbers": [3],
        "Age Group": [2],
        "Tariff Plan": [1],
        "Status": [9],  # Lỗi status không phải 1 hoặc 2
        "Age": [25],
        "Customer Value": [50.0],
        "Churn": [3],  # Lỗi nhãn không phải 0 hoặc 1
    })
    res = validate_dataset(corrupted_df)
    assert res["status"] == "FAILED"
    assert res["is_valid"] is False
    assert len(res["issues"]) > 0
