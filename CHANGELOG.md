# Changelog

Các mốc thay đổi chính của dự án **Nelumbo nucifera**.

## [1.0.0] — 2026-12-27

### Added
- Ứng dụng desktop **Lotus AI Studio** (`desktop/`, `vision/`, `automation/`, `simulation/`, `storage/`) xây dựng trên PySide6 + pyqtgraph: hỗ trợ camera macOS / Continuity Camera / video / băng tải mô phỏng, ổn định khung hình giữ màu, đếm qua vạch & lọc ROI, quản lý lô sản xuất trên SQLite và khóa liên động E-STOP.
- Firmware khung ESP32 (`firmware/esp32/`) giao tiếp JSON-line (`115200 baud` Serial / MQTT) kèm sơ đồ chân mô phỏng Wokwi.
- Bộ visual assets chuẩn hóa trong `docs/assets/`, hồ sơ repo (`LICENSE`, `CITATION.cff`, `CONTRIBUTING.md`, `pyproject.toml`, `.gitattributes`) và workflow CI GitHub Actions (`.github/workflows/ci.yml`).
- Script khử trùng lặp theo hash pixel RGB (`scripts/deduplicate_lotus.py`) chuyển về `scripts/` và bổ sung tham số `--report`.

### Changed
- Làm sạch cấu hình mặc định `configs/lotus_studio.json` (loại bỏ đường dẫn tuyệt đối và thông tin thiết bị cục bộ), hỗ trợ lưu/nạp đường dẫn model tương đối trong `AppController`.
- Gỡ database runtime `storage/lotus_studio.db` khỏi Git index và bổ sung rule bỏ qua `storage/*.db*` trong `.gitignore`.
- Cập nhật `requirements.txt` (bổ sung `PySide6`, `pyqtgraph`, `lap` và ghi chú `pyserial` / `paho-mqtt` tùy chọn).
- Viết lại `README.md` đầy đủ ảnh demo, biểu đồ benchmark chuẩn hóa, XAI và hướng dẫn triển khai.

### Removed
- Dọn các thư mục tạm rỗng ở root (`library-read-*`, `annotation_work/`) và bản sao trùng `lotus_review_decisions.json` (giữ bản gốc tại `reports/manual_review/`).

## [0.3.0] — 2026-12-15

### Added
- Chuẩn hóa dataset duy nhất **`yolo_dataset_rebalanced2048_colorpreserve`** (`1.067 train / 195 val / 39 test`, fingerprint `8aafcf23dfee54d1...`) với ảnh copy-paste PNG giữ nguyên màu nguồn và tắt HSV augmentation.
- Hoàn tất benchmark đối chứng 3 kiến trúc (`YOLOv8n`, `YOLO11n`, `YOLO26x`) ở `2048 × 2048`, chốt `YOLO11n ep48` làm mô hình chính (`val mAP@50:95 = 88,79%`, `test mAP@50:95 = 79,26%`, `op-F1 = 87,28%`).
- Báo cáo đối chứng tinh chỉnh `yolo11_refinement` (3 nhánh không vượt parent → `keep_parent`), phân tích đặc trưng ROI, giải thích mô hình (mask perturbation / occlusion), pipeline video pilot và web app kiểm định theo lô (`scripts/lotus_web_app.py`).
- Tổ chức lại 24 notebook vào `notebooks/{01_data,02_analysis,03_training,04_inference,archive}/`.

## [0.1.0–0.2.0] — 2026-12-04 to 2026-12-13

- Các vòng thử nghiệm lịch sử `v1_baseline` đến `v7_appearance_only` (giữ lại trong `runs/detect/` để truy vết; không so sánh trực tiếp với split chuẩn `rebalanced2048`).
