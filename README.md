# Hướng dẫn Thực hành: Xây dựng và Vận hành Luồng CI/CD cho ML Pipeline với GitHub Actions
 
**Bài 9:** ML Pipeline, Kiểm thử tự động và Huấn luyện liên tục  

---

## 1. Giới thiệu và Bối cảnh Nghiệp vụ

Trong các hệ sinh thái viễn thông quy mô lớn (như mạng di động Viettel với hàng chục triệu thuê bao), các mô hình học máy (Machine Learning) phục vụ các bài toán trọng yếu như: **Dự đoán thuê bao rời mạng (Churn Prediction)**, **Phát hiện gian lận cước (Fraud Detection)**, hay **Tối ưu hóa chất lượng mạng (QoS Prediction)** đóng vai trò sống còn trong việc giữ chân khách hàng và duy trì doanh thu.

Khác với quy trình phát triển phần mềm truyền thống (Software 1.0), hệ thống học máy (Software 2.0 / MLOps) có ba thành tố liên tục biến động: **Mã nguồn (Code)**, **Dữ liệu (Data)** và **Mô hình (Model)**. Việc huấn luyện mô hình thủ công trên máy trạm cá nhân (Jupyter Notebook) rồi bàn giao file nhị phân (`model_final.joblib`, `model_v2_fix.pkl`) qua email/chat mang lại các rủi ro hệ thống nghiêm trọng:
1. **Khủng hoảng "Mô hình trôi nổi" (Orphan Models):** Không thể truy vết được mô hình đang hòa mạng được huấn luyện từ dữ liệu nào, commit Git nào, do ai thực hiện.
2. **Nguy cơ suy thoái chất lượng lọt vào sản xuất:** Khi không có Cổng kiểm chuẩn (Quality Gate) tự động, một mô hình bị overfit hoặc huấn luyện trên dữ liệu lỗi có thể gây thiệt hại tài chính nặng nề.
3. **Gián đoạn vận hành:** Triển khai thủ công phụ thuộc vào thao tác con người, dễ nhầm lẫn biến môi trường, xung đột thư viện, và không thể khôi phục trạng thái (rollback) kịp thời.

Bài thực hành này hướng dẫn học viên thiết lập một **Luồng CI/CD tự động hóa toàn diện** cho mô hình Churn viễn thông sử dụng nền tảng **GitHub Actions**:
- **CI (Continuous Integration):** Tự động kiểm tra chất lượng dữ liệu (Data Validation), thẩm định mã nguồn và chạy trọn bộ kiểm thử đơn vị & tích hợp (**14/14 Unit & Integration Tests với Pytest**).
- **CT (Continuous Training):** Tự động kích hoạt quy trình huấn luyện lại mô hình ứng viên (Gradient Boosting) trên dữ liệu cập nhật và ghi nhận đầy đủ siêu dữ liệu nguồn gốc (**Provenance & SHA-256 Tracking**).
- **Quality Gate:** Cổng kiểm chuẩn đối đầu mô hình ứng viên với mô hình quy chiếu (Baseline Logistic Regression). Ngắt chu trình và chặn phát hành nếu mô hình không thỏa mãn các ngưỡng chuẩn nghiệp vụ ($Accuracy \ge 0.90$, $F1 \ge 0.80$).
- **CD (Continuous Delivery):** Đóng gói gói phát hành chuẩn (`model_release.zip`) kèm bảng kê khai chữ ký số (`manifest.json`), tự động triển khai vào môi trường thử nghiệm tạm thời (**Sandbox Serving**), và thực thi **Smoke Test HTTP** kiểm chứng thực tế trước khi hòa mạng.

---

## 2. Mục tiêu Thực hành

Sau khi hoàn thành bài lab này, học viên có khả năng:
1. **Cấu hình và làm chủ tệp điều phối GitHub Actions** (`.github/workflows/ml-ci-cd.yml`) hỗ trợ đa sự kiện kích hoạt: `push`, `pull_request` và chạy thủ công có tham số (`workflow_dispatch`).
2. **Xây dựng chuỗi 6 Jobs tuần tự liên kết chặt chẽ**: `data_validation` $\rightarrow$ `unit_tests` $\rightarrow$ `train_model` $\rightarrow$ `quality_gate` $\rightarrow$ `package_model` $\rightarrow$ `deploy_sandbox`.
3. **Thành thạo cơ chế lưu trữ và chuyển giao Artifacts** (`upload-artifact`, `download-artifact`) giữa các máy ảo thực thi (Runners) độc lập.
4. **Vận hành Cổng kiểm chuẩn (Quality Gate)**: Chứng minh cơ chế bảo vệ hệ thống bằng cách diễn tập kịch bản từ chối (Negative Test) khi áp đặt chỉ số khắt khe.
5. **Triển khai dịch vụ REST API (FastAPI) và kiểm chứng bằng HTTP Smoke Test**: Xác thực độ trễ phản hồi ($< 100\text{ms}$) và độ chính xác phân loại rủi ro (LOW cho SIM-01, CRITICAL cho SIM-02).

---

## 3. Bảng Thuật ngữ Cốt lõi

| Thuật ngữ | Khái niệm trong bài thực hành |
|---|---|
| **Workflow** | Quy trình tự động hóa được khai báo bằng YAML trong `.github/workflows/` |
| **Workflow Run** | Một lượt thực thi cụ thể của workflow, gắn với một `run_id` duy nhất |
| **Job** | Một tác vụ chạy trên máy ảo runner độc lập, gồm nhiều bước (`steps`) |
| **Runner** | Máy chủ (Ubuntu 24.04 do GitHub cung cấp) tiếp nhận và thực thi các jobs |
| **Artifact** | Tập tin tạo phẩm nhị phân hoặc báo cáo lưu trữ tạm thời để truyền giữa các job hoặc tải về |
| **Data Validation** | Trạm kiểm soát tính toàn vẹn, định dạng, dải giá trị và tính đầy đủ của dữ liệu theo schema |
| **Candidate Model** | Mô hình ứng viên đang được thử nghiệm, đánh giá để quyết định có cho phép hòa mạng không |
| **Baseline Model** | Mô hình quy chiếu cơ sở (Logistic Regression) dùng làm cột mốc tối thiểu để đối đầu |
| **Quality Gate** | Cổng kiểm chuẩn chất lượng bắt buộc; chặn pipeline nếu các chỉ số không vượt ngưỡng quy định |
| **Provenance** | Dấu vết nguồn gốc bất biến: liên kết mã nguồn (commit SHA), dữ liệu (data hash) và mô hình (model SHA) |
| **Sandbox Serving** | Môi trường thử nghiệm tạm thời được dựng lên trong pipeline để kiểm tra API rồi dọn dẹp an toàn |
| **Smoke Test** | Kiểm tra khói: gửi yêu cầu HTTP thực tế để xác minh API sống và phản hồi đúng logic nghiệp vụ |

---

## 4. Kiến trúc Luồng CI/CD (Pipeline Flowchart)

```mermaid
flowchart TD
    subgraph Trigger["1. Kích hoạt Workflow"]
        A1["Git Push (Mọi nhánh)"] --> T["GitHub Actions Runner"]
        A2["Pull Request (main/master)"] --> T
        A3["Workflow Dispatch (Manual Input)"] --> T
    end

    subgraph CI_Stage["2. CI Stage (Tích hợp liên tục)"]
        T --> J1["Job 1: Data Validation & Schema Gate<br/>(Kiểm tra 13 trường viễn thông)"]
        J1 -->|Artifact: data-validation-report| J2["Job 2: Unit & Integration Tests<br/>(14 ca kiểm thử Pytest Đạt 100%)"]
        J2 -->|Artifact: test-reports| J3["Job 3: Model Training & Tracking<br/>(Huấn luyện Candidate + Baseline)"]
    end

    subgraph Gate_Stage["3. Quality Gate (Cổng kiểm chuẩn)"]
        J3 -->|Artifact: trained-model| J4{"Job 4: Quality Gate<br/>F1 ≥ 0.80 & Acc ≥ 0.90<br/>Vượt trội Baseline?"}
        J4 -->|Không Đạt| F["DỪNG QUY TRÌNH (Pipeline Failed)<br/>Chặn đóng gói & Triển khai"]
        J4 -->|Đạt chuẩn| J5["Job 5: Model Packaging<br/>(Đóng gói Release ZIP + Manifest SHA-256)"]
    end

    subgraph CD_Stage["4. CD Stage (Chuyển giao & Triển khai)"]
        J5 -->|Artifact: model-release| J6["Job 6: Sandbox Deploy & Smoke Test<br/>(Khởi chạy API & Gửi HTTP Test SIM-01/02)"]
        J6 -->|Nghiệm thu| S["LAB_COMPLETE<br/>Biên lai: receipt.json + server.log"]
    end

    style J4 fill:#fdf6e2,stroke:#b58900,stroke-width:2px;
    style F fill:#f8d7da,stroke:#721c24,stroke-width:2px;
    style S fill:#d4edda,stroke:#155724,stroke-width:2px;
```

---

## 5. Cấu trúc Thư mục Bài Lab

```text
lab9/
├── .github/
│   └── workflows/
│       └── ml-ci-cd.yml             # Cấu hình luồng tự động hóa GitHub Actions hoàn chỉnh (6 Jobs)
├── .gitignore                       # Danh sách các tệp loại trừ không commit lên Git
├── README.md                        # Hướng dẫn thực hành chi tiết chuẩn mực
├── requirements.txt                 # Danh mục thư viện phụ thuộc (scikit-learn, fastapi, pytest, v.v.)
├── policy.json                      # Chính sách Cổng kiểm chuẩn chất lượng (Quality Gate Policy)
├── pipeline.py                      # Bộ điều phối ML Pipeline CLI (validate, train, evaluate, package, verify)
├── model.py                         # Module xử lý dữ liệu, định nghĩa mô hình, tính metrics và suy luận
├── app.py                           # Dịch vụ REST API FastAPI phục vụ suy luận thời gian thực
├── smoke.py                         # Client kiểm tra HTTP Smoke Test cho API Sandbox
├── deploy.sh                        # Script tự động triển khai Sandbox, gọi Smoke Test và nghiệm thu
├── data/                            # Thư mục dữ liệu viễn thông chuẩn
│   ├── telecom_churn_train.csv      # Tập huấn luyện (2,520 thuê bao, 13 đặc trưng + nhãn Churn)
│   ├── telecom_churn_test.csv       # Tập kiểm thử độc lập (630 thuê bao)
│   ├── schema.json                  # Định nghĩa cấu trúc, kiểu dữ liệu và ràng buộc của 13 đặc trưng
│   ├── sample_subscriber_sim01.json # Thuê bao mẫu SIM-01 (nguy cơ rời mạng thấp - LOW)
│   └── sample_subscriber_sim02.json # Thuê bao mẫu SIM-02 (nguy cơ rời mạng cao - CRITICAL)
└── tests/                           # Bộ kiểm thử tự động với Pytest
    ├── __init__.py
    ├── test_data.py                 # Kiểm thử chất lượng và tính hợp lệ của dữ liệu
    ├── test_model.py                # Kiểm thử huấn luyện, đối đầu baseline và suy luận mô hình
    └── test_serving.py              # Kiểm thử REST API endpoints và Pydantic validation
```

---

## 6. Chuẩn bị Môi trường

Mở một cửa sổ dòng lệnh (Terminal) và di chuyển vào thư mục bài lab:

```bash
cd "MLOps_AI Engineer/lab-9"
```

### 6.1. Kiểm tra môi trường Python
Yêu cầu Python $\ge 3.10$ (khuyến nghị Python 3.11 hoặc 3.12):

```bash
python3 --version
git --version
```

### 6.2. Tạo và kích hoạt môi trường ảo (Virtual Environment)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Kiểm tra các công cụ cốt lõi đã sẵn sàng:
```bash
python -m pytest --version
python -c "import sklearn, fastapi, uvicorn; print('Môi trường hoàn hảo!')"
```

---

## 7. Hướng dẫn Thực hành Từng bước

Quy trình thực hành được thiết kế theo nguyên tắc **Song hành Cục bộ & Đám mây (Dual Execution)**: Học viên thực thi và thấu hiểu từng lệnh tại môi trường cục bộ trước, sau đó đưa lên GitHub Actions để chứng kiến toàn bộ chu trình tự động vận hành.

---

### Nhiệm vụ 1: Khảo sát Dữ liệu Viễn thông & Kiểm tra Cổng Dữ liệu (CI - Data Validation)

Tập dữ liệu `Iranian Telecom Churn` mô tả hành vi của khách hàng viễn thông qua 13 đặc trưng kỹ thuật và chăm sóc khách hàng:
- Cước và sử dụng: `Subscription Length`, `Charge Amount`, `Seconds of Use`, `Frequency of use`, `Frequency of SMS`, `Distinct Called Numbers`.
- Tương tác mạng: `Call Failure` (cuộc gọi rớt), `Complains` (khiếu nại), `Status` (trạng thái SIM).
- Nhân khẩu học: `Age Group`, `Age`, `Tariff Plan` (gói cước), `Customer Value` (CLV).

Chạy lệnh kiểm tra tính toàn vẹn dữ liệu:
```bash
python pipeline.py validate-data
```

**Kết quả kỳ vọng:**
```text
[1/5] Bắt đầu kiểm tra tính toàn vẹn và chất lượng dữ liệu...
-> DATA_VALIDATION_PASSED: Train=2520 dòng, Test=630 dòng.
```

Báo cáo chi tiết được ghi nhận vào [reports/data_validation.json](file:///reports/data_validation.json). Hãy mở tệp này để quan sát tỷ lệ Churn (~15.7%) và mã băm SHA-256 của các tệp nguồn (`provenance`).

---

### Nhiệm vụ 2: Kiểm thử Tự động Mã nguồn với Pytest (CI - Automated Testing)

Trước khi thực hiện bất kỳ lượt huấn luyện nào, mã nguồn phải vượt qua toàn bộ các ca kiểm thử đơn vị và tích hợp:
1. `tests/test_data.py`: Kiểm tra schema, dải giá trị âm, và khả năng từ chối dữ liệu dị thường.
2. `tests/test_model.py`: Kiểm tra tính hội tụ của mô hình, đảm bảo Candidate vượt trội Baseline, và phân loại chính xác SIM-01 / SIM-02.
3. `tests/test_serving.py`: Kiểm tra hợp đồng API HTTP (`/health`, `/predict`), bảo đảm FastAPI từ chối dữ liệu thiếu trường (HTTP 422).

Chạy toàn bộ 14 ca kiểm thử:
```bash
python -m pytest tests/ -v
```

**Kết quả kỳ vọng:**
```text
tests/test_data.py::test_dataset_files_exist PASSED
tests/test_data.py::test_dataset_schema_and_columns PASSED
tests/test_data.py::test_no_null_values PASSED
tests/test_data.py::test_target_values_and_distribution PASSED
tests/test_data.py::test_validate_dataset_function PASSED
tests/test_data.py::test_validate_dataset_rejects_anomalies PASSED
tests/test_model.py::test_candidate_training_and_metrics PASSED
tests/test_model.py::test_candidate_outperforms_baseline PASSED
tests/test_model.py::test_sim01_and_sim02_risk_predictions PASSED
tests/test_model.py::test_model_serialization PASSED
tests/test_serving.py::test_health_endpoint PASSED
tests/test_serving.py::test_predict_endpoint_sim01 PASSED
tests/test_serving.py::test_predict_endpoint_sim02 PASSED
tests/test_serving.py::test_predict_endpoint_validation_error PASSED

============================== 14 passed in 2.50s ==============================
```

> [!TIP]
> Việc toàn bộ 14 ca kiểm thử đạt 100% là điều kiện tiên quyết trong Job `unit_tests` của GitHub Actions. Nếu bất kỳ một test case nào bị fail, GitHub Actions sẽ lập tức hủy chu trình và không tiến hành huấn luyện.

---

### Nhiệm vụ 3: Huấn luyện Mô hình Ứng viên & Ghi nhận Siêu dữ liệu (CI/CT - Training)

Thực thi bước huấn luyện mô hình:
```bash
python pipeline.py train
```

**Kết quả kỳ vọng:**
```text
[2/5] Bắt đầu huấn luyện mô hình ứng viên và mô hình quy chiếu...
-> MODEL_TRAINED: Lưu tại build/model.joblib | SHA-256: 4aefd223e00f... | Run: local-run-001
```

Mở tệp [build/run.json](file:///build/run.json) để khảo sát siêu dữ liệu truy vết nguồn gốc (Provenance Lineage):
- `model_sha256`: Chữ ký băm bảo đảm tính toàn vẹn của mô hình.
- `commit`: Mã commit Git tương ứng tại thời điểm build.
- `provenance`: Mã băm SHA-256 của từng file dữ liệu đầu vào. Bất kỳ sự thay đổi nào của dữ liệu cũng sẽ làm thay đổi dấu vết này.

---

### Nhiệm vụ 4: Thẩm định Đối đầu trên Cổng Kiểm chuẩn (CI/CD - Quality Gate)

Mô hình học máy không được phép triển khai chỉ dựa trên cảm tính. Cổng kiểm chuẩn quy định trong [policy.json](file:///policy.json) yêu cầu:
1. $Accuracy \ge 0.90$
2. $F1\text{-Score} \ge 0.80$
3. $F1_{\text{Candidate}} > F1_{\text{Baseline}}$
4. $Accuracy_{\text{Candidate}} > Accuracy_{\text{Baseline}}$

Thực thi đánh giá đối đầu trên tập kiểm thử độc lập:
```bash
python pipeline.py evaluate
```

**Bảng so sánh kết quả thực tế:**

| Chỉ số | Baseline (Logistic Regression) | Candidate (Gradient Boosting) | Ngưỡng Quality Gate | Kết luận |
|---|---|---|---|---|
| **Accuracy** | 89.68% | **95.56%** | $\ge 90.00\%$ | **VƯỢT TRỘI (PASS)** |
| **Precision** | 84.00% | **89.01%** | $\ge 75.00\%$ | **VƯỢT TRỘI (PASS)** |
| **Recall** | 42.42% | **81.82%** | $\ge 70.00\%$ | **VƯỢT TRỘI (PASS)** |
| **F1-Score** | 0.5638 | **0.8526** | $\ge 0.8000$ | **VƯỢT TRỘI (PASS)** |
| **ROC-AUC** | 0.9208 | **0.9810** | — | **XUẤT SẮC** |

Kết quả hiển thị:
```text
-> QUALITY_GATE_PASSED: F1=0.8526 (ngưỡng 0.8), Acc=0.9556 (ngưỡng 0.9)
```

---

### Nhiệm vụ 5: Đóng gói Phát hành, Triển khai Sandbox & HTTP Smoke Test (CD)

#### 5.1. Đóng gói Release
Khi Quality Gate đã được phê duyệt, tiến hành đóng gói:
```bash
python pipeline.py package
```
Lệnh này tạo ra [release/model_release.zip](file:///release/model_release.zip) chứa đầy đủ model, serving code, schema và tệp chữ ký số [release/manifest.json](file:///release/manifest.json).

#### 5.2. Triển khai Sandbox và Chạy Smoke Test
Chạy script triển khai tự động:
```bash
PORT=8899 bash deploy.sh
```

**Diễn biến thực thi của `deploy.sh`:**
1. Giải nén `model_release.zip` vào thư mục `deployment/`.
2. Khởi động máy chủ FastAPI/Uvicorn trong nền trên cổng 8899.
3. Chờ đợi máy chủ sẵn sàng qua endpoint `/health`.
4. Gọi `smoke.py` gửi 2 request thực tế:
   - Thuê bao **SIM-01** (`sample_subscriber_sim01.json`): Dự đoán Churn = 0 (LOW Risk, xác suất rời mạng 0.2%).
   - Thuê bao **SIM-02** (`sample_subscriber_sim02.json`): Dự đoán Churn = 1 (CRITICAL Risk, xác suất rời mạng 99.9%).
   - Đo lường độ trễ: Đạt tiêu chuẩn viễn thông ($< 50\text{ms}$).
5. Ghi nhận biên lai [deployment/receipt.json](file:///deployment/receipt.json).
6. Tự động dọn dẹp và dừng máy chủ an toàn.
7. Thẩm định hoàn tất và in thông báo `LAB_COMPLETE`.

---

### Nhiệm vụ 6: Đưa lên GitHub Actions và Vận hành Tự động Hóa

Sau khi kiểm chứng thành công trên máy cục bộ, học viên đưa dự án lên GitHub cá nhân để trải nghiệm luồng CI/CD hoàn chỉnh trên đám mây.

#### 6.1. Khởi tạo Git và Push lên GitHub
1. Tạo một repository mới (trống, để ở chế độ **Public** hoặc **Private**) trên tài khoản GitHub cá nhân (ví dụ: `viettel-mlops-churn-cicd`).
2. Khởi tạo và đẩy mã nguồn lên:
   ```bash
   git init -b main
   git add .
   git commit -m "feat: complete MLOps CI/CD pipeline on GitHub Actions"
   git remote add origin https://github.com/<tai-khoan-cua-ban>/viettel-mlops-churn-cicd.git
   git push -u origin main
   ```

#### 6.2. Quan sát Luồng Chạy trên Tab Actions của GitHub
1. Mở trình duyệt, truy cập vào repository trên GitHub và bấm vào tab **Actions**.
2. Nhấp vào lượt chạy workflow mang tên **Viettel Churn MLOps CI/CD Pipeline**.
3. Quan sát giao diện trực quan hiển thị 6 Jobs thực thi tuần tự:
   - `1. Data Validation & Schema Gate`
   - `2. Automated Unit & Integration Tests`
   - `3. Model Training & Provenance Tracking`
   - `4. Automated Quality Gate Evaluation`
   - `5. Model Packaging & Checksum Manifest`
   - `6. Sandbox Deployment & HTTP Smoke Verification`
4. Cuộn xuống cuối trang để kiểm tra và tải về 4 Artifacts được lưu trữ:
   - `data-validation-report`
   - `test-reports`
   - `trained-model`
   - `evaluation-report`
   - `model-release`
   - `deployment-evidence`

#### 6.3. Diễn tập Kịch bản Từ chối (Negative Test với Workflow Dispatch)
Để chứng minh Cổng kiểm chuẩn (Quality Gate) thực sự bảo vệ môi trường sản xuất khỏi các mô hình không đạt tiêu chuẩn:
1. Trên tab **Actions**, chọn workflow **Viettel Churn MLOps CI/CD Pipeline** ở cột bên trái.
2. Bấm vào nút **Run workflow** (bên phải màn hình).
3. Tại ô **Ngưỡng F1-Score tối thiểu cho Cổng kiểm chuẩn**, nhập giá trị khắt khe: `0.98`.
4. Bấm **Run workflow**.

**Hiện tượng quan sát được:**
- Các Job `data_validation`, `unit_tests`, `train_model` đều hoàn thành (màu xanh).
- Đến Job `quality_gate`: Do $F1 = 0.8526 < 0.98$, Job này sẽ **báo lỗi (màu đỏ) và dừng lại**.
- Hai Job tiếp theo là `package_model` và `deploy_sandbox` bị **bỏ qua hoàn toàn (Skipped)**.
$\rightarrow$ **Kết luận:** Hệ thống đã ngăn chặn thành công việc đóng gói và chuyển giao mô hình không đạt tiêu chuẩn!

---

## 8. Hướng dẫn Xử lý Sự cố Thường gặp (Troubleshooting)

1. **Lỗi cổng mạng bị chiếm dụng khi chạy `deploy.sh` (`Address already in use`):**
   - *Nguyên nhân:* Cổng 8000 đang được tiến trình khác sử dụng.
   - *Khắc phục:* Truyền biến môi trường chỉ định cổng khác, ví dụ: `PORT=8899 bash deploy.sh`.
2. **Lỗi `package blocked: missing, rejected, or stale quality evidence`:**
   - *Nguyên nhân:* Bạn đã sửa code hoặc dữ liệu sau khi chạy `evaluate`, dẫn đến mã băm mô hình bị sai lệch.
   - *Khắc phục:* Chạy lại theo đúng trình tự: `python pipeline.py validate-data` $\rightarrow$ `python pipeline.py train` $\rightarrow$ `python pipeline.py evaluate` $\rightarrow$ `python pipeline.py package`.
3. **Workflow trên GitHub không tự động chạy khi push:**
   - *Nguyên nhân:* Tính năng GitHub Actions bị tắt trong mục **Settings $\rightarrow$ Actions $\rightarrow$ General** của repository.
   - *Khắc phục:* Bật chế độ **Allow all actions and reusable workflows** và lưu cài đặt.
4. **Không thấy nút "Run workflow" để nhập tham số:**
   - *Nguyên nhân:* Tệp `.github/workflows/ml-ci-cd.yml` chưa được merge vào nhánh mặc định (`main`). `workflow_dispatch` chỉ hiển thị trên giao diện GitHub khi tệp YAML đã tồn tại trên nhánh mặc định của repository.

---

## 9. Tài liệu Tham khảo

- [GitHub Actions Documentation: Workflow syntax](https://docs.github.com/en/actions/writing-workflows/workflow-syntax-for-github-actions)
- [Managing Artifacts in GitHub Actions](https://docs.github.com/en/actions/writing-workflows/choosing-what-your-workflow-does/storing-and-sharing-data-from-a-workflow)
- [FastAPI: Modern, Fast Web Framework for Python](https://fastapi.tiangolo.com/)
- [Scikit-Learn: Gradient Boosting Classifier Guide](https://scikit-learn.org/stable/modules/ensemble.html#gradient-boosted-trees)
