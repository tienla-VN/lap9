#!/usr/bin/env bash
# =============================================================================
# deploy.sh
# ---------
# Script tự động triển khai dịch vụ REST API trong môi trường Sandbox
# (phục vụ cả kiểm thử cục bộ và GitHub Actions Runner).
#
# Các bước thực thi:
# 1. Giải nén gói phát hành release/model_release.zip vào deployment/
# 2. Khởi chạy Uvicorn/FastAPI server trong nền
# 3. Polling kiểm tra trạng thái /health cho tới khi sẵn sàng
# 4. Chạy smoke.py thực hiện Smoke Test HTTP
# 5. Ghi nhận biên lai triển khai deployment/receipt.json
# 6. Dọn dẹp máy chủ và gọi pipeline.py verify để nghiệm thu
# =============================================================================

set -euo pipefail

PORT="${PORT:-8000}"
HOST="127.0.0.1"

echo "=========================================================="
echo " [CD] Bắt đầu triển khai Sandbox & Kiểm thử Smoke Test HTTP"
echo "=========================================================="

# 1. Kiểm tra file phát hành
if [ ! -f "release/model_release.zip" ]; then
    echo "LỖI: Không tìm thấy gói phát hành release/model_release.zip! Hãy chạy 'python pipeline.py package' trước."
    exit 1
fi

# 2. Chuẩn bị thư mục triển khai deployment/
echo "[1/4] Chuẩn bị không gian Sandbox và giải nén tạo phẩm..."
rm -rf deployment
mkdir -p deployment reports
unzip -q release/model_release.zip -d deployment/

# 3. Khởi động API server trong background
echo "[2/4] Khởi động REST API serving tại http://$HOST:$PORT..."
export MODEL_PATH="deployment/model.joblib"
python3 -m uvicorn app:app --host "$HOST" --port "$PORT" > reports/server.log 2>&1 &
SERVER_PID=$!

# Đăng ký hàm dọn dẹp khi tiến trình thoát
cleanup() {
    echo "[Cleanup] Dừng máy chủ REST API (PID: $SERVER_PID)..."
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# Chờ máy chủ sẵn sàng (tối đa 15 giây)
echo "[3/4] Đang chờ dịch vụ sẵn sàng..."
READY=0
for i in {1..30}; do
    if curl -s "http://$HOST:$PORT/health" > /dev/null 2>&1; then
        READY=1
        echo "-> Dịch vụ đã sẵn sàng sau $((i * 500))ms."
        break
    fi
    sleep 0.5
done

if [ "$READY" -ne 1 ]; then
    echo "LỖI: Máy chủ không phản hồi sau 15 giây. Chi tiết log máy chủ:"
    cat reports/server.log
    exit 1
fi

# 4. Chạy Smoke Test
echo "[4/4] Thực thi Smoke Test gửi yêu cầu HTTP dự đoán thực tế..."
python3 smoke.py --host "$HOST" --port "$PORT" --output "reports/smoke.json"

# Ghi nhận biên lai triển khai (receipt.json)
MODEL_HASH=$(sha256sum deployment/model.joblib | awk '{print $1}')
RUN_ID=$(python3 -c "import json; print(json.load(open('deployment/run.json')).get('run_id', 'local'))")

cat <<EOF > deployment/receipt.json
{
  "deployed_at": "$(date -u +"%Y-%m-%dT%H:%M:%SZ")",
  "host": "$HOST",
  "port": $PORT,
  "run_id": "$RUN_ID",
  "model_sha256": "$MODEL_HASH",
  "smoke_passed": true,
  "status": "DEPLOYED_SANDBOX"
}
EOF

echo "-> Ghi nhận biên lai triển khai tại deployment/receipt.json thành công."

# Thực hiện kiểm tra thẩm định cuối cùng
python3 pipeline.py verify

echo "=========================================================="
echo " [CD] TRIỂN KHAI VÀ KIỂM THỬ SANDBOX THÀNH CÔNG 100%!"
echo "=========================================================="
