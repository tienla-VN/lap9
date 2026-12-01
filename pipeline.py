"""
pipeline.py
-----------
Bộ điều phối luồng quy trình học máy (ML Pipeline CLI) dùng chung cho cả
môi trường máy cá nhân (Local) và hệ thống CI/CD (GitHub Actions).

Các lệnh hỗ trợ:
  - validate-data: Kiểm tra tính toàn vẹn và chất lượng dữ liệu
  - train:         Huấn luyện mô hình ứng viên và ghi nhận siêu dữ liệu
  - evaluate:      Đánh giá đối đầu trên Cổng kiểm chuẩn (Quality Gate)
  - package:       Đóng gói tạo phẩm phát hành cùng chữ ký số SHA-256
  - verify:        Thẩm định biên lai triển khai và kết quả Smoke Test
"""

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile
from typing import Any, Dict, Optional

from model import (
    FEATURE_NAMES,
    TARGET_COL,
    evaluate_model,
    load_data,
    load_model,
    save_model,
    train_baseline,
    train_candidate,
    validate_dataset,
)


def compute_sha256(filepath: str) -> str:
    """Tính toán mã băm SHA-256 của một file nhị phân hoặc văn bản."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"File không tồn tại để tính SHA-256: {filepath}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(filepath: str, data: Dict[str, Any]) -> None:
    """Ghi dữ liệu dictionary ra file định dạng JSON chuẩn UTF-8."""
    target = Path(filepath)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(filepath: str) -> Dict[str, Any]:
    """Đọc dữ liệu từ file JSON."""
    target = Path(filepath)
    if not target.is_file():
        raise FileNotFoundError(f"Không tìm thấy file JSON: {filepath}")
    return json.loads(target.read_text(encoding="utf-8"))


def get_data_provenance() -> Dict[str, str]:
    """Truy xuất mã băm SHA-256 của toàn bộ tài nguyên đầu vào cốt lõi."""
    tracked_files = [
        "data/telecom_churn_train.csv",
        "data/telecom_churn_test.csv",
        "data/schema.json",
        "policy.json",
        "model.py",
    ]
    return {p: compute_sha256(p) for p in tracked_files if Path(p).is_file()}


def step_validate_data() -> Dict[str, Any]:
    """Thực thi bước kiểm tra dữ liệu (Data Validation)."""
    print("[1/5] Bắt đầu kiểm tra tính toàn vẹn và chất lượng dữ liệu...")
    train_df = load_data("data/telecom_churn_train.csv")
    test_df = load_data("data/telecom_churn_test.csv")

    train_val = validate_dataset(train_df, "data/schema.json")
    test_val = validate_dataset(test_df, "data/schema.json")

    if not train_val["is_valid"]:
        raise ValueError(f"Dữ liệu huấn luyện không hợp lệ: {train_val['issues']}")
    if not test_val["is_valid"]:
        raise ValueError(f"Dữ liệu kiểm thử không hợp lệ: {test_val['issues']}")

    report = {
        "status": "DATA_VALIDATION_PASSED",
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "features": FEATURE_NAMES,
        "provenance": get_data_provenance(),
        "train_summary": {
            "churn_rate": round(float(train_df[TARGET_COL].mean()), 4),
            "class_distribution": train_val["class_distribution"],
        },
        "test_summary": {
            "churn_rate": round(float(test_df[TARGET_COL].mean()), 4),
            "class_distribution": test_val["class_distribution"],
        },
    }

    write_json("reports/data_validation.json", report)
    print(f"-> DATA_VALIDATION_PASSED: Train={len(train_df)} dòng, Test={len(test_df)} dòng.")
    return report


def step_train() -> Dict[str, Any]:
    """Thực thi bước huấn luyện mô hình (Model Training)."""
    print("[2/5] Bắt đầu huấn luyện mô hình ứng viên và mô hình quy chiếu...")
    data_report_path = "reports/data_validation.json"
    if not Path(data_report_path).is_file():
        print("Cảnh báo: Chưa chạy validate-data trước đó. Tiến hành validate tự động...")
        step_validate_data()

    train_df = load_data("data/telecom_churn_train.csv")
    X_train = train_df[FEATURE_NAMES]
    y_train = train_df[TARGET_COL]

    # Huấn luyện Candidate Model (GradientBoostingClassifier)
    candidate_model = train_candidate(X_train, y_train)
    model_path = "build/model.joblib"
    save_model(candidate_model, model_path)

    # Huấn luyện Baseline Model (StandardScaler + LogisticRegression)
    baseline_model = train_baseline(X_train, y_train)
    save_model(baseline_model, "build/baseline_model.joblib")

    model_hash = compute_sha256(model_path)
    run_info = {
        "run_id": os.environ.get("GITHUB_RUN_ID", os.environ.get("LOCAL_RUN_ID", "local-run-001")),
        "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT", "1"),
        "commit": os.environ.get("GITHUB_SHA", "local-uncommitted"),
        "trigger": os.environ.get("GITHUB_EVENT_NAME", "manual-cli"),
        "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model_type": "GradientBoostingClassifier",
        "train_rows": len(train_df),
        "model_sha256": model_hash,
        "provenance": get_data_provenance(),
    }

    write_json("build/run.json", run_info)
    print(f"-> MODEL_TRAINED: Lưu tại {model_path} | SHA-256: {model_hash[:12]}... | Run: {run_info['run_id']}")
    return run_info


def step_evaluate(min_f1: Optional[float] = None, min_accuracy: Optional[float] = None, report_path: str = "reports/evaluation.json") -> int:
    """Thực thi bước thẩm định Cổng kiểm chuẩn (Quality Gate Evaluation)."""
    print("[3/5] Bắt đầu đánh giá đối đầu trên Cổng kiểm chuẩn (Quality Gate)...")
    run_info = read_json("build/run.json")
    model = load_model("build/model.joblib")
    baseline = load_model("build/baseline_model.joblib")

    test_df = load_data("data/telecom_churn_test.csv")
    X_test = test_df[FEATURE_NAMES]
    y_test = test_df[TARGET_COL]

    candidate_metrics = evaluate_model(model, X_test, y_test)
    baseline_metrics = evaluate_model(baseline, X_test, y_test)

    policy = read_json("policy.json")["criteria"]
    effective_min_f1 = min_f1 if min_f1 is not None else policy["min_f1_score"]
    effective_min_acc = min_accuracy if min_accuracy is not None else policy["min_accuracy"]

    checks = {
        "f1_score_threshold": candidate_metrics["f1_score"] >= effective_min_f1,
        "accuracy_threshold": candidate_metrics["accuracy"] >= effective_min_acc,
        "f1_vs_baseline": candidate_metrics["f1_score"] > baseline_metrics["f1_score"],
        "accuracy_vs_baseline": candidate_metrics["accuracy"] > baseline_metrics["accuracy"],
    }

    gate_passed = all(checks.values())

    report = {
        "status": "QUALITY_GATE_PASSED" if gate_passed else "QUALITY_GATE_REJECTED",
        "passed": gate_passed,
        "evaluated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "candidate_metrics": candidate_metrics,
        "baseline_metrics": baseline_metrics,
        "criteria": {
            "min_f1_score": effective_min_f1,
            "min_accuracy": effective_min_acc,
            "min_precision": policy.get("min_precision", 0.75),
            "min_recall": policy.get("min_recall", 0.70),
        },
        "checks": checks,
        "run_id": run_info["run_id"],
        "model_sha256": run_info["model_sha256"],
        "provenance": run_info["provenance"],
    }

    write_json(report_path, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))

    if gate_passed:
        print(f"-> QUALITY_GATE_PASSED: F1={candidate_metrics['f1_score']} (ngưỡng {effective_min_f1}), Acc={candidate_metrics['accuracy']} (ngưỡng {effective_min_acc})")
        return 0
    else:
        print(f"-> QUALITY_GATE_REJECTED: Mô hình không thỏa mãn tiêu chí chất lượng! Ngăn chặn đóng gói và triển khai.")
        return 2


def step_package() -> str:
    """Thực thi bước đóng gói tạo phẩm phát hành (Model Packaging)."""
    print("[4/5] Bắt đầu đóng gói tạo phẩm phát hành (Model Packaging)...")
    eval_report = read_json("reports/evaluation.json")
    run_info = read_json("build/run.json")

    if not eval_report["passed"]:
        raise ValueError("LỖI: Mô hình bị Cổng kiểm chuẩn từ chối. Không được phép đóng gói!")

    current_model_hash = compute_sha256("build/model.joblib")
    if eval_report["model_sha256"] != current_model_hash or run_info["model_sha256"] != current_model_hash:
        raise ValueError("LỖI: Mã băm mô hình bị sai lệch so với báo cáo thẩm định!")

    package_files = {
        "model.joblib": "build/model.joblib",
        "run.json": "build/run.json",
        "evaluation.json": "reports/evaluation.json",
        "model.py": "model.py",
        "app.py": "app.py",
        "policy.json": "policy.json",
        "schema.json": "data/schema.json",
    }

    # Sinh manifest chữ ký số
    manifest = {
        "package_name": "telecom_churn_model_release",
        "version": "1.0.0",
        "run_id": run_info["run_id"],
        "packaged_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model_sha256": current_model_hash,
        "files": {name: compute_sha256(src) for name, src in package_files.items()},
    }
    write_json("release/manifest.json", manifest)

    zip_path = "release/model_release.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for arcname, src_path in package_files.items():
            archive.write(src_path, arcname)
        archive.write("release/manifest.json", "manifest.json")

    zip_hash = compute_sha256(zip_path)
    print(f"-> PACKAGE_CREATED: {zip_path} | Size: {Path(zip_path).stat().st_size} bytes | SHA-256: {zip_hash[:12]}...")
    return zip_path


def step_verify() -> None:
    """Thẩm định tính toàn vẹn của lượt triển khai và bằng chứng Smoke Test."""
    print("[5/5] Bắt đầu thẩm định biên lai triển khai (Deployment Verification)...")
    manifest = read_json("deployment/manifest.json")
    for fname, expected_hash in manifest["files"].items():
        extracted_file = Path("deployment") / fname
        if not extracted_file.is_file():
            raise FileNotFoundError(f"Thiếu file đã giải nén: {extracted_file}")
        actual_hash = compute_sha256(str(extracted_file))
        if actual_hash != expected_hash:
            raise ValueError(f"Sai lệch mã băm checksum: {fname} (Kỳ vọng {expected_hash[:8]}, Thực tế {actual_hash[:8]})")

    smoke_report = read_json("reports/smoke.json")
    receipt = read_json("deployment/receipt.json")

    if not smoke_report.get("passed", False):
        raise ValueError("LỖI: Báo cáo Smoke Test ghi nhận thất bại!")

    if receipt["model_sha256"] != manifest["model_sha256"]:
        raise ValueError("LỖI: Mã băm mô hình triển khai không khớp với Release Manifest!")

    print(f"-> LAB_COMPLETE: Nghiệm thu thành công Run ID [{manifest['run_id']}], Mô hình SHA [{manifest['model_sha256'][:12]}]")


def main() -> int:
    parser = argparse.ArgumentParser(description="MLOps CI/CD Pipeline Orchestrator")
    parser.add_argument(
        "step",
        choices=["validate-data", "train", "evaluate", "package", "verify"],
        help="Giai đoạn pipeline cần thực thi",
    )
    parser.add_argument("--min-f1", type=float, help="Ngưỡng F1 tối thiểu để vượt qua Cổng kiểm chuẩn")
    parser.add_argument("--min-accuracy", type=float, help="Ngưỡng Accuracy tối thiểu để vượt qua Cổng kiểm chuẩn")
    parser.add_argument("--report-path", default="reports/evaluation.json", help="Đường dẫn lưu báo cáo đánh giá")

    args = parser.parse_args()

    try:
        if args.step == "validate-data":
            step_validate_data()
        elif args.step == "train":
            step_train()
        elif args.step == "evaluate":
            return step_evaluate(args.min_f1, args.min_accuracy, args.report_path)
        elif args.step == "package":
            step_package()
        elif args.step == "verify":
            step_verify()
        return 0
    except Exception as e:
        print(f"PIPELINE_ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
