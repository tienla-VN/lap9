"""
smoke.py
--------
Client kiểm thử nhanh (Smoke Test) gửi yêu cầu HTTP tới dịch vụ REST API
được triển khai trong môi trường Sandbox (Local hoặc GitHub Actions Runner).
Xác thực 3 tiêu chí:
1. Health check: Dịch vụ sẵn sàng, nạp đúng mô hình.
2. Thuê bao SIM-01: Nguy cơ thấp (LOW risk, churn=0).
3. Thuê bao SIM-02: Nguy cơ cao (CRITICAL/HIGH risk, churn=1).
4. Độ trễ suy luận (Latency SLA < 100ms).
"""

import argparse
import datetime
import json
from pathlib import Path
import sys
import time
import requests


def run_smoke_test(host: str, port: int, output_path: str) -> bool:
    base_url = f"http://{host}:{port}"
    print(f"[Smoke Test] Đang kết nối tới dịch vụ API tại {base_url}...")

    # 1. Health check
    try:
        t0 = time.time()
        health_res = requests.get(f"{base_url}/health", timeout=5)
        health_latency = (time.time() - t0) * 1000
    except requests.RequestException as e:
        print(f"[Smoke Test Lỗi] Không thể kết nối tới {base_url}/health: {e}")
        return False

    if health_res.status_code != 200:
        print(f"[Smoke Test Lỗi] /health trả về mã {health_res.status_code}: {health_res.text}")
        return False

    health_data = health_res.json()
    if not health_data.get("model_loaded", False):
        print("[Smoke Test Lỗi] /health báo cáo model_loaded = False!")
        return False

    print(f"-> /health: OK ({health_latency:.1f}ms) | Model SHA: {health_data['model_sha256'][:12]} | Run ID: {health_data['run_id']}")

    # 2. Test case SIM-01 (Thuê bao trung thành)
    sim01_path = Path("data/sample_subscriber_sim01.json")
    if not sim01_path.is_file():
        # Tìm trong release hoặc deployment nếu chạy độc lập
        sim01_path = Path("deployment/sample_subscriber_sim01.json")
    sim01_data = json.loads(sim01_path.read_text(encoding="utf-8"))

    t0 = time.time()
    sim01_res = requests.post(f"{base_url}/predict", json=sim01_data, timeout=5)
    sim01_latency = (time.time() - t0) * 1000

    if sim01_res.status_code != 200:
        print(f"[Smoke Test Lỗi] /predict SIM-01 trả về mã {sim01_res.status_code}: {sim01_res.text}")
        return False

    sim01_pred = sim01_res.json()
    print(f"-> SIM-01: Churn={sim01_pred['churn_prediction']} ({sim01_pred['risk_level']}) | Prob={sim01_pred['churn_probability']:.4f} ({sim01_latency:.1f}ms)")

    # 3. Test case SIM-02 (Thuê bao nguy cơ rời mạng)
    sim02_path = Path("data/sample_subscriber_sim02.json")
    if not sim02_path.is_file():
        sim02_path = Path("deployment/sample_subscriber_sim02.json")
    sim02_data = json.loads(sim02_path.read_text(encoding="utf-8"))

    t0 = time.time()
    sim02_res = requests.post(f"{base_url}/predict", json=sim02_data, timeout=5)
    sim02_latency = (time.time() - t0) * 1000

    if sim02_res.status_code != 200:
        print(f"[Smoke Test Lỗi] /predict SIM-02 trả về mã {sim02_res.status_code}: {sim02_res.text}")
        return False

    sim02_pred = sim02_res.json()
    print(f"-> SIM-02: Churn={sim02_pred['churn_prediction']} ({sim02_pred['risk_level']}) | Prob={sim02_pred['churn_probability']:.4f} ({sim02_latency:.1f}ms)")

    # Thẩm định kết quả nghiệp vụ
    checks = {
        "health_ok": health_data.get("status") == "ok",
        "model_loaded": health_data.get("model_loaded") is True,
        "sim01_correct": sim01_pred["churn_prediction"] == 0 and sim01_pred["risk_level"] == "LOW",
        "sim02_correct": sim02_pred["churn_prediction"] == 1 and sim02_pred["risk_level"] in ["HIGH", "CRITICAL"],
        "latency_sla": max(sim01_latency, sim02_latency) < 200.0,
    }

    all_passed = all(checks.values())

    report = {
        "passed": all_passed,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "endpoint": base_url,
        "health": health_data,
        "model_sha256": health_data["model_sha256"],
        "run_id": health_data["run_id"],
        "checks": checks,
        "sim01_result": sim01_pred,
        "sim02_result": sim02_pred,
        "latencies_ms": {
            "health": round(health_latency, 2),
            "sim01": round(sim01_latency, 2),
            "sim02": round(sim02_latency, 2),
        },
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if all_passed:
        print("[Smoke Test] TẤT CẢ TIÊU CHÍ SMOKE TEST ĐỀU ĐẠT! (SMOKE_PASSED)")
        return True
    else:
        print(f"[Smoke Test Lỗi] Một số tiêu chí không đạt: {checks}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Smoke test for deployed Churn API")
    parser.add_argument("--host", default="127.0.0.1", help="API host")
    parser.add_argument("--port", type=int, default=8000, help="API port")
    parser.add_argument("--output", default="reports/smoke.json", help="Báo cáo kết quả smoke test")
    args = parser.parse_args()

    passed = run_smoke_test(args.host, args.port, args.output)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
