<div align="center">

# Nelumbo nucifera

**High-resolution detection, tracking, and appearance-based grading of lotus seeds (`2048 × 2048`).**

[![CI](https://github.com/nmtrucworking/Nelumbo-nucifera/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nmtrucworking/Nelumbo-nucifera/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](requirements.txt)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4.226-111F68?style=flat-square&logo=yolo&logoColor=white)](requirements.txt)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.x-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](requirements.txt)
[![PySide6](https://img.shields.io/badge/UI-PySide6-41CD52?style=flat-square&logo=qt&logoColor=white)](desktop/)
[![ESP32](https://img.shields.io/badge/Firmware-ESP32-E7352C?style=flat-square&logo=espressif&logoColor=white)](firmware/esp32/)
[![Dataset](https://img.shields.io/badge/Dataset-1%2C301%20imgs-0F5C4D?style=flat-square)](yolo_dataset_rebalanced2048_colorpreserve/)
[![License: MIT](https://img.shields.io/badge/License-MIT-6B7280?style=flat-square)](LICENSE)

[Kết quả chính](#kết-quả-thực-nghiệm) · [Lotus AI Studio](#lotus-ai-studio) · [Dataset chuẩn](#dataset-chuẩn) · [Giải thích mô hình](#phân-tích-đặc-trưng--xai) · [Cài đặt](#cài-đặt-và-chạy-thử) · [Notebook Colab](#notebook-và-quy-trình-colab)

</div>

<p align="center">
  <img src="docs/assets/detection_compare.jpg" alt="So sánh ảnh đầu vào có tạp chất và kết quả nhận diện YOLO11n epoch 48 ở 2048px" width="92%" />
  <br />
  <sub><em>Cảnh thực có tạp chất (đá, gạch, lạc, đậu, cành khô): mô hình <code>YOLO11n ep48 @ 2048 px</code> phát hiện đủ 11 hạt sen, không bắt nhầm tạp chất.</em></sub>
</p>

Hệ thống thị giác máy tính từ đầu đến cuối cho bài toán phân loại hạt sen (*Nelumbo nucifera*) theo 3 nhóm ngoại quan (`immature`, `mature`, `overripe`). Repo đóng gói cả phần nghiên cứu (dataset khóa hash, notebook huấn luyện/ablation, XAI) lẫn phần triển khai (ứng dụng desktop **Lotus AI Studio**, web app kiểm định theo lô, mô phỏng băng tải và firmware khung ESP32).

| Val thật mAP@50:95 | Test mAP@50:95 | Test Op-F1 (`conf=0.25`) | Nhầm `imm → mat` | Kích thước `best.pt` |
| :---: | :---: | :---: | :---: | :---: |
| **88,79%** | **79,26%** | **87,28%** | **3/61 (4,92%)** | **5,71 MB** (`2,61M`) |

<sub><em>Đo trên bộ chuẩn <code>yolo_dataset_rebalanced2048_colorpreserve</code> với mô hình chính <code>YOLO11n</code> epoch 48 ở độ phân giải <code>2048 × 2048</code>.</em></sub>

---

## Phân loại nhãn

| ID | Nhãn | Mô tả ngoại quan | Khay phân loại | Màu bbox |
| :---: | :--- | :--- | :--- | :--- |
| `0` | `immature` | Hạt tươi | Tray A | Xanh lá (`#16A34A`) |
| `1` | `mature` | Hạt già | Tray B | Vàng hổ phách (`#D97706`) |
| `2` | `overripe` | Hạt đen | Tray C | Tím (`#7C3AED`) |
| — | `recheck` | Track chưa đủ bằng chứng sau bỏ phiếu thời gian | Tray R (xem lại) | — |

Nhãn `0/1/2` là nhãn ngoại quan duyệt thủ công trên ảnh; không tự quy đổi sang ngày sau thụ phấn (DAP) hay độ chín sinh lý nếu không có phép đo độc lập.

---

## Lotus AI Studio

Ứng dụng desktop viết bằng **PySide6 + pyqtgraph** phục vụ kiểm tra trực tiếp qua camera/video, quản lý lô sản xuất, thống kê thời gian thực, mô phỏng cơ cấu phân loại băng tải và kết nối phần cứng ESP32.

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/studio_ui.png" alt="Giao diện kiểm tra trực tiếp Lotus AI Studio" width="100%" />
      <br />
      <sub><b>Kiểm tra trực tiếp</b> — stream video/camera, đếm qua vạch & lọc ROI, khóa WB giữ màu, nạp tự động <code>YOLO11n</code> chuẩn.</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/studio_simulation.png" alt="Giao diện mô phỏng băng tải Lotus AI Studio" width="100%" />
      <br />
      <sub><b>Mô phỏng băng tải</b> — dùng ảnh hạt sen cắt từ dataset, tính trễ gạt theo encoder/thời gian và định tuyến 4 khay A/B/C/R.</sub>
    </td>
  </tr>
</table>

---

## Dataset chuẩn

**`yolo_dataset_rebalanced2048_colorpreserve/`** là bộ dữ liệu chuẩn duy nhất cho toàn bộ thí nghiệm huấn luyện và đánh giá, khóa bằng fingerprint `8aafcf23dfee54d1...` trong `STANDARD.json`.

<p align="center">
  <img src="docs/assets/dataset_samples.jpg" alt="Mẫu ảnh 3 lớp, ảnh đa hạt thật và ảnh synthetic copy-paste giữ màu" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/dataset_distribution.png" alt="Phân bố ảnh và bbox thật theo split và lớp của dataset chuẩn" width="96%" />
</p>

| Split | Thật đơn hạt | Thật đa hạt | Synthetic đa hạt (PNG) | Tổng ảnh | Tổng bbox |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 413 | 54 | 600 | **1.067** | 10.331 |
| **Validation** | 103 | 12 | 80 | **195** | 1.386 |
| **Test** | 28 | 11 | 0 | **39** | 165 |
| **Tổng** | **544** | **77** | **680** | **1.301** | **11.882** |

- `data.yaml` dùng 1.067 ảnh train, **115 ảnh validation thật** (`val_real.txt`) và 39 ảnh test thật. 80 ảnh validation synthetic tách riêng ở `data_val_dense.yaml`.
- Ảnh synthetic đa hạt dùng copy-paste giữ nguyên kênh màu cutout nguồn (PNG lossless), không thêm WB/gamma/exposure/bóng đổ; quá trình train tắt hoàn toàn augmentation HSV (`hsv_h = hsv_s = hsv_v = 0.0`).
- `dataset/` chỉ lưu ảnh/JSON gốc, video và ảnh tạm để truy vết; không dùng trực tiếp làm export huấn luyện.

Tài liệu chi tiết: [README dataset](yolo_dataset_rebalanced2048_colorpreserve/README.md) · [statistics.csv](yolo_dataset_rebalanced2048_colorpreserve/statistics.csv) · [redistribution.csv](yolo_dataset_rebalanced2048_colorpreserve/provenance/yolo_dataset_rebalanced_base2048/redistribution.csv) · [kho ảnh gốc](dataset/README.md).

---

## Kết quả thực nghiệm

Tất cả số liệu chính thức đo trên cùng bộ chuẩn `rebalanced2048`, độ phân giải `2048 × 2048`, GPU NVIDIA A100-SXM4-80GB. Điểm vận hành chốt cứng tại `conf = 0.25`, `NMS IoU = 0.70`, `Match IoU = 0.50`.

<p align="center">
  <img src="docs/assets/benchmark_comparison.png" alt="Biểu đồ so sánh 3 kiến trúc YOLO trên dataset chuẩn" width="96%" />
</p>

| Chỉ số | YOLOv8n | YOLO11n (chọn) | YOLO26x |
| :--- | :---: | :---: | :---: |
| Tham số / Kích thước `best.pt` | 3,14M / 6,66 MB | **2,61M / 5,71 MB** | 58,82M / 113,30 MB |
| GFLOPs (`2048 px`) | 89,6 | **73,1** | 2.193,3 |
| Best epoch / Tổng epoch | 39 / 50 | **48 / 50** | 22 / 42 |
| Val thật (`115 ảnh`) — mAP@50 | **96,79%** | 96,64% | 94,45% |
| Val thật (`115 ảnh`) — mAP@50:95 *(tiêu chí chọn)* | 76,12% | **88,79%** | 84,22% |
| Test (`39 ảnh`) — mAP@50 | 91,13% | 90,80% | **91,17%** |
| Test (`39 ảnh`) — mAP@50:95 | 67,16% | **79,26%** | 77,75% |
| Test vận hành (`conf=0.25`) — P / R / F1 | 82,97 / **91,52** / 87,03 | **83,43** / **91,52** / **87,28** | 74,73 / 84,24 / 79,20 |
| Test nhầm `immature → mature` (`61 hạt tươi`) | **1/61 (1,64%)** | 3/61 (4,92%) | 15/61 (24,59%) |

<table>
  <tr>
    <td width="58%" align="center">
      <img src="runs/detect/rebalanced2048/yolo11n_lotus_appearance_v7_chroma_v2_rebalanced2048/results.png" alt="Đường cong huấn luyện YOLO11n rebalanced2048" width="100%" />
      <br />
      <sub><b>Training curves</b> — <code>YOLO11n</code> hội tụ ổn định tới epoch 48 (<code>val mAP@50:95 = 0.888</code>).</sub>
    </td>
    <td width="42%" align="center">
      <img src="runs/detect/rebalanced2048/yolo11n_lotus_appearance_v7_chroma_v2_rebalanced2048_test/confusion_matrix_normalized.png" alt="Ma trận nhầm lẫn YOLO11n trên tập test chuẩn" width="100%" />
      <br />
      <sub><b>Confusion matrix (normalized)</b> — tập test chuẩn (39 ảnh / 165 hạt).</sub>
    </td>
  </tr>
</table>

<details>
<summary><b>Xem thêm đường cong Precision–Recall và F1–Confidence trên tập test</b></summary>
<br />
<table>
  <tr>
    <td width="50%" align="center">
      <img src="runs/detect/rebalanced2048/yolo11n_lotus_appearance_v7_chroma_v2_rebalanced2048_test/BoxPR_curve.png" alt="PR curve YOLO11n test" width="100%" />
      <br />
      <sub><b>PR Curve</b> — <code>mAP@50 = 0.908</code> (immature 0.902 · mature 0.954 · overripe 0.868).</sub>
    </td>
    <td width="50%" align="center">
      <img src="runs/detect/rebalanced2048/yolo11n_lotus_appearance_v7_chroma_v2_rebalanced2048_test/BoxF1_curve.png" alt="F1 curve YOLO11n test" width="100%" />
      <br />
      <sub><b>F1–Confidence Curve</b> — đỉnh <code>0.89</code> tại <code>conf = 0.511</code>; điểm vận hành mặc định <code>0.25</code> ưu tiên recall.</sub>
    </td>
  </tr>
</table>
</details>

- **Ablation tinh chỉnh YOLO11n:** cả 3 nhánh fine-tune từ epoch 48 (`multi_scene600`, `multi_cls_only`, `pair_margin_cls`) không vượt mô hình gốc trên cổng validation thật (`val_real_multi` Macro-F1 và lỗi nhầm `imm → mat`), do đó giữ `YOLO11n ep48` làm mô hình chính.
- **Video pilot (`5 FPS`, cửa sổ bỏ phiếu `3,0s`):** tỷ lệ đổi nhãn giảm từ `5,44%` (raw) xuống `2,69%` sau theo dõi ByteTrack + bỏ phiếu có trọng số.

Xem toàn bộ bảng đối chứng và danh sách lượt chạy lịch sử đã loại tại [reports/MASTER_BENCHMARK_COMPARISON.md](reports/MASTER_BENCHMARK_COMPARISON.md) · [reports/yolo11_refinement/PLAN.md](reports/yolo11_refinement/PLAN.md) · [reports/media_pipeline/README.md](reports/media_pipeline/README.md) · [runs/detect/README.md](runs/detect/README.md).

---

## Phân tích đặc trưng & XAI

Tại sao toàn bộ pipeline khóa biến đổi màu sắc (`colorpreserve`, tắt HSV augmentation)? Thí nghiệm probe ROI và perturbation trực tiếp trên detector `YOLO11n ep48` cho thấy màu sắc bề mặt là tín hiệu phân biệt chủ đạo:

| Nhóm đặc trưng (trên ROI thật, `val = 248`) | Balanced Accuracy | Macro-F1 |
| :--- | :---: | :---: |
| **Color — Lab & HSV S/V (10 chiều)** | **90,56%** | **89,87%** |
| Surface Texture — GLCM + LBP + Grad (44 chiều) | 80,01% | 78,99% |
| Local Morphology — hai đầu hạt (14 chiều) | 69,69% | 69,20% |
| Shape + Hu Moments (14 chiều) | 46,30% | 46,60% |

<table>
  <tr>
    <td width="54%" align="center">
      <img src="runs/model_explainability/YOLO11n/val/yolo11n_lotus_appearance_v7_chroma_v2_rebalanced2048/ablation_summary.png" alt="Kết quả mask-based perturbation trên YOLO11n" width="100%" />
      <br />
      <sub><b>Mask-based perturbation (<code>n = 39</code>)</b> — khử màu hạt (<code>foreground_gray</code>) làm sụt mạnh điểm quyết định (median <code>0,9016</code>) và đổi lớp <b>76,92%</b> mẫu dù IoU khung bao vẫn <code>0,9859</code>; làm mờ toàn bộ nền ngoài GT giữ <b>100%</b> nhãn dự đoán.</sub>
    </td>
    <td width="46%" align="center">
      <img src="reports/lotus_hinh_minh_chung/02_chinh_van/10_occlusion_sensitivity.png" alt="Bản đồ độ nhạy che khuất trên hạt mature" width="100%" />
      <br />
      <sub><b>Occlusion sensitivity</b> — mẫu hạt <code>mature</code> dự đoán đúng (<code>conf = 0.96</code>).</sub>
    </td>
  </tr>
</table>

---

## Kiến trúc hệ thống

```mermaid
flowchart LR
    SRC["Camera / Video /<br/>Conveyor Simulator"] --> VIS["vision/<br/>Letterbox giữ màu · QC<br/>YOLO / RT-DETR · ByteTrack"]
    VIS --> DESK["desktop/<br/>Lotus AI Studio (PySide6)"]
    VIS --> WEB["scripts/lotus_web_app.py<br/>Batch Web UI"]
    VIS --> DB["storage/<br/>JSON config · SQLite"]
    VIS --> AUTO["automation/<br/>ROI · Line · Scheduler · E-STOP"]
    AUTO --> SIM["simulation/<br/>Virtual conveyor"]
    AUTO --> FW["firmware/esp32/<br/>JSON-line Serial / MQTT"]
```

<details>
<summary><b>Cấu trúc thư mục đầy đủ</b></summary>

```text
nelumbo-nucifera/
├── vision/                                     # Capture, tiền xử lý giữ màu, detector, tracking, line counter
├── desktop/                                    # Ứng dụng desktop Lotus AI Studio (PySide6)
├── automation/                                 # Hiệu chuẩn băng tải, scheduler, E-STOP, Serial/MQTT
├── simulation/                                 # Engine mô phỏng băng tải và mẫu hạt thật
├── storage/                                    # ConfigStore và LotusDatabase (SQLite tự tạo khi chạy)
├── firmware/esp32/                             # Firmware Arduino/ESP32 và sơ đồ chân Wokwi
├── configs/                                    # Cấu hình mặc định Lotus AI Studio (lotus_studio.json)
├── docs/assets/                                # Ảnh minh họa, biểu đồ chuẩn và screenshot UI cho README
├── scripts/                                    # CLI dữ liệu, tiền xử lý, media pipeline, web app, annotator
├── notebooks/                                  # 24 notebook chia theo 01_data → 04_inference & archive/
├── tests/                                      # Bộ kiểm thử tự động (unittest, 96 test cases)
├── yolo_dataset_rebalanced2048_colorpreserve/  # Dataset chuẩn duy nhất cho train/val/test
├── dataset/                                    # Kho ảnh/JSON gốc, video và ảnh tạm để truy vết
├── reports/                                    # Benchmark chuẩn hóa, phân tích ROI, XAI, manual review
├── runs/                                       # Checkpoint và hồ sơ thí nghiệm theo từng giai đoạn
├── dataset_registry.json                       # Khai báo dataset chuẩn và nguồn gốc
├── requirements.txt                            # Danh sách thư viện Python
├── lotus_studio.command                        # Launcher macOS cho Lotus AI Studio
├── lotus_app.command                           # Launcher macOS cho Web App phân loại lô
└── annotate.command                            # Launcher macOS cho công cụ gán nhãn bbox
```

</details>

---

## Cài đặt và chạy thử

Yêu cầu Python 3.11+ (khuyến nghị `.venv` tại gốc repo).

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# Tùy chọn nếu kết nối phần cứng ESP32 thật (Serial / MQTT):
.venv/bin/python -m pip install pyserial paho-mqtt
```

| Ứng dụng / Tác vụ | Lệnh chạy |
| :--- | :--- |
| **Lotus AI Studio** (Desktop PySide6) | `.venv/bin/python -m desktop.main` *(hoặc `./lotus_studio.command`)* |
| **Web App** (phân loại lô ảnh/video, xuất ZIP/CSV) | `.venv/bin/python -m scripts.lotus_web_app --host 127.0.0.1 --port 8765` *(hoặc `./lotus_app.command`)* |
| **Kiểm tra dataset chuẩn** (chỉ đọc, xác minh SHA-256) | `.venv/bin/python -m scripts.lotus_complete_dataset && .venv/bin/python -m scripts.lotus_dataset_statistics` |
| **Pipeline video pilot** (tracking + bỏ phiếu) | `.venv/bin/python -m scripts.lotus_media_pipeline --inputs dataset/mp4/test-01_01.mp4 --sample-fps 5 --duration 6 --device cpu` |
| **Công cụ gán nhãn bbox** | `.venv/bin/python scripts/lotus_annotator.py --folder dataset/test` *(hoặc `./annotate.command`)* |
| **Tìm ảnh trùng pixel** | `.venv/bin/python scripts/deduplicate_lotus.py --dataset dataset` |
| **Chạy toàn bộ unit tests** | `.venv/bin/python -m unittest discover -s tests` |

---

## Notebook và quy trình Colab

24 notebook được tổ chức tại [notebooks/README.md](notebooks/README.md) (ánh xạ đường dẫn tại [reports/NOTEBOOK_ORGANIZATION.md](reports/NOTEBOOK_ORGANIZATION.md)). Các notebook v3/v6 cũ nằm trong `notebooks/archive/` và giữ lệnh chặn thực thi.

| Mô hình | Notebook đầy đủ | Notebook core |
| :--- | :--- | :--- |
| **YOLO11n** | [lotus_yolo_training.ipynb](notebooks/03_training/full/lotus_yolo_training.ipynb) | [core_yolo11n_training.ipynb](notebooks/03_training/core/core_yolo11n_training.ipynb) |
| **YOLOv8n** | [lotus_yolov8_training.ipynb](notebooks/03_training/full/lotus_yolov8_training.ipynb) | [core_yolov8n_training.ipynb](notebooks/03_training/core/core_yolov8n_training.ipynb) |
| **YOLO26x** | [lotus_yolo26_training.ipynb](notebooks/03_training/full/lotus_yolo26_training.ipynb) | [core_yolo26x_training.ipynb](notebooks/03_training/core/core_yolo26x_training.ipynb) |
| **RT-DETR-X** | [lotus_rtdetr_training.ipynb](notebooks/03_training/full/lotus_rtdetr_training.ipynb) | [core_rtdetr_x_training.ipynb](notebooks/03_training/core/core_rtdetr_x_training.ipynb) |

Cả 8 notebook train đều khởi tạo qua 3 cell chuẩn trên Colab: **0A** (cài môi trường, mount Drive, kiểm tra GPU) → **0B** (clone/pull đúng commit) → **0C** (xác minh dataset chuẩn trên ổ local; tự khôi phục từ cache `/content/drive/MyDrive/lotus_cache/` theo fingerprint hoặc tải từ repo rồi tạo cache tar mới).

Với notebook tinh chỉnh YOLO11n, quá trình warm-start bắt buộc đi từ checkpoint `best.pt` epoch 48 đã xác minh SHA-256 (không tự khởi tạo lại từ COCO khi thiếu parent); bước 5B đối chiếu parent/candidate trên validation thật trước khi cho phép đánh giá test.

---

## Phần cứng ESP32 & Mô phỏng

- **Mô phỏng (`simulation/conveyor/`):** tạo dòng hạt sen từ ảnh cắt trong dataset, hỗ trợ đồng bộ xung encoder (`12 pulses/cm`) hoặc độ trễ thời gian.
- **Firmware (`firmware/esp32/`):** giao tiếp JSON-line (`115200 baud` qua Serial hoặc MQTT) với lệnh kích hoạt theo `track_id`, `tray`, `target_encoder_cm`, telemetry 5 Hz và E-STOP (Active LOW). Chế độ `sorting` trong Lotus AI Studio chỉ xuất lệnh cơ cấu khi có phần cứng kết nối hợp lệ và E-STOP đang mở. Xem sơ đồ chân tại [firmware/esp32/README.md](firmware/esp32/README.md).

---

## Giới hạn đánh giá

- **Tập test hiện tại (39 ảnh):** phân bổ lại từ dữ liệu đã dùng trong dự án (28 đơn hạt + 11 đa hạt), không phải holdout thu mới hoàn toàn và không so trực tiếp với benchmark 102 ảnh lịch sử.
- **Độc lập mẫu:** kiểm định tự động xác nhận không trùng pixel theo SHA-256; chưa đủ metadata mã hạt/lô/phiên chụp để chứng minh độc lập tuyệt đối ở mức thực nghiệm. Ảnh synthetic không tạo thêm mẫu chụp độc lập.
- **Vận hành thực tế:** số liệu video pilot hiện đo offline; lắp đặt trên băng tải thật cần thêm hiệu chuẩn cơ khí, buồng chiếu sáng ổn định và mạch ngắt nguồn E-STOP phần cứng độc lập với phần mềm.

---

## Trích dẫn, đóng góp và giấy phép

- **Trích dẫn:** thông tin citation chuẩn nằm trong [CITATION.cff](CITATION.cff) (nút *Cite this repository* ở thanh bên GitHub).
- **Đóng góp & lịch sử thay đổi:** xem [CONTRIBUTING.md](CONTRIBUTING.md) và [CHANGELOG.md](CHANGELOG.md).
- **Giấy phép:** mã nguồn dự án phát hành theo giấy phép [MIT](LICENSE). Lưu ý các gói phụ thuộc bên thứ ba (như `ultralytics`) tuân theo giấy phép riêng của nhà phát triển tương ứng.
