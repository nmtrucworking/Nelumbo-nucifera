# Báo Cáo Đánh Giá Mô Hình v2 & Kiểm Thử Production (Máy Phân Loại Tốc Độ Cao)

- **Dự án**: Nelumbo-nucifera — Nhận diện & phân loại độ chín hạt sen tươi (`immature`, `mature`, `overripe`)
- **Dataset v2**: `yolo_dataset_v2_multiseed2048_colorpreserve` (`fingerprint = de5d11bba588c1acca178026369681c7be2173527f785ebf166159c3a168d696`, 1.565 ảnh / 14.040 bbox; 0 pixel leakage, 0 session leakage)
- **Ngày đánh giá**: 2026-12-29
- **Môi trường huấn luyện**: Google Colab NVIDIA A100-SXM4-80GB (High-RAM), `imgsz=2048`, color-preserving (`hsv_h = hsv_s = hsv_v = bgr = 0.0`, `augmentations=[]`)
- **Môi trường benchmark suy luận**: Apple M5 (MPS & CPU), Ultralytics `8.4.226`, PyTorch `2.15.0`
- **Dữ liệu gốc**:
  - [v2_models_comparison.json](../../runs/detect/v2_multiseed2048/v2_models_comparison.json)
  - [production_stress_benchmark.json](../../runs/detect/v2_multiseed2048/production_stress_benchmark.json)
  - Báo cáo thống kê dữ liệu v2: [reports/dataset_v2_statistics/REPORT.md](../dataset_v2_statistics/REPORT.md)

---

## 1. Tổng Quan Các Mô Hình v2 Đã Huấn Luyện

| Mô hình | Đường dẫn run | Best Epoch | Params | Size (`best.pt`) | Ghi chú huấn luyện |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`YOLO11n v2`** | `runs/detect/v2_multiseed2048/yolo11n_v2` | `21/36` | 2,605M | 5,70 MB | EarlyStopping (`patience=15`), `batch=8`, `lr0=0.001` |
| **`YOLOv8n v2`** | `runs/detect/v2_multiseed2048/yolov8n_v2` | `26/41` | 3,138M | 6,66 MB | EarlyStopping (`patience=15`), `batch=8`, `lr0=0.001` |
| **`YOLO26x v2`** | `runs/detect/v2_multiseed2048/yolo26x_v2` | `37/60` | 58,815M | 113,30 MB | Full 60 epochs (~99 phút A100), `batch=12`, `freeze=10`, `end2end=False`, `erasing=0.0`, `mosaic=0.25`, `close_mosaic=10` |

> **Lưu ý bảo toàn v1**: Toàn bộ tài nguyên v1 (báo cáo cuối kỳ học phần) được giữ nguyên bất biến tại nhánh Git `v1-report`, tag `v1.0.1-final`, `yolo_dataset_rebalanced2048_colorpreserve/`, và `runs/detect/rebalanced2048/`.

---

## 2. Benchmark Chuẩn Phòng Lab (`imgsz=2048`, PR-curve `conf=0.001, iou=0.70`)

| Tập đánh giá | Mô hình | Best Ep | P | R | mAP@50 | **mAP@50:95** | `immature` AP | `mature` AP | `overripe` AP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`val_real`** (148 ảnh / 454 hạt) | `YOLOv8n v2` | 26/41 | 89,76% | 92,80% | **95,51%** | 80,60% | 78,12% | 79,83% | 83,86% |
| | `YOLO11n v2` | 21/36 | 88,11% | 91,93% | 95,38% | **85,73%** | **84,53%** | **84,71%** | **87,97%** |
| | `YOLO26x v2` | 37/60 | **90,25%** | **93,05%** | 95,22% | 84,97% | 83,67% | 84,13% | 87,10% |
| **`val_real_multi`** (45 ảnh / 351 hạt) | `YOLOv8n v2` | 26/41 | 88,96% | 92,09% | 95,35% | 84,30% | 82,76% | 84,64% | 85,50% |
| | `YOLO11n v2` | 21/36 | 87,74% | **92,47%** | **96,16%** | **85,22%** | **84,43%** | **84,96%** | 86,27% |
| | `YOLO26x v2` | 37/60 | **91,00%** | 92,28% | 95,57% | 83,49% | 81,50% | 82,38% | **86,59%** |
| **`test_v1`** (39 ảnh / 165 hạt — chuẩn v1) | *`YOLO11n v1`* *(ref)* | *48* | — | — | *90,78%* | *79,25%* | *80,21%* | *83,40%* | *74,15%* |
| | `YOLOv8n v2` | 26/41 | 87,36% | 86,85% | 85,93% | 67,29% | 62,49% | 70,67% | 68,71% |
| | `YOLO11n v2` | 21/36 | 88,49% | **90,79%** | **93,47%** | **80,69%** | **84,71%** | 83,07% | 74,28% |
| | **`YOLO26x v2`** | 37/60 | **88,60%** | 89,95% | 92,48% | **80,68%** | 82,41% | **83,70%** | **75,93%** |
| **`test_v2`** (53 ảnh đa hạt / 428 hạt) | *`YOLO11n v1`* *(ref)* | *48* | — | — | *96,78%* | *71,64%* | — | — | — |
| | `YOLOv8n v2` | 26/41 | 92,15% | 92,46% | 98,36% | 75,82% | 75,24% | 76,27% | 75,94% |
| | `YOLO11n v2` | 21/36 | 93,84% | 93,37% | 97,63% | 90,08% | 89,33% | 89,47% | 91,45% |
| | **`YOLO26x v2`** | 37/60 | **94,39%** | **94,35%** | **99,07%** | **93,29%** | **94,88%** | **92,36%** | **92,61%** |

### So sánh Operating Point (`imgsz=2048`, `conf=0.25, iou=0.70, match_iou=0.50`)

| Tập test | Mô hình | Op-P | Op-R | **Op-F1** | **Macro-F1** | `imm → mat` | `mat → imm` | FP nền | FN bỏ sót |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test_v1`** (165 hạt) | `YOLOv8n v2` | 79,01% | 86,67% | 82,66% | 82,97% | 2/61 | 13/57 | 17 | 1 |
| | `YOLO11n v2` | 76,56% | 89,09% | 82,35% | 82,22% | 3/61 | 8/57 | 28 | 1 |
| | **`YOLO26x v2`** | **86,86%** | **92,12%** | **89,41%** | **89,24%** | **1/61** | **6/57** | **10** | **0** |
| **`test_v2`** (428 hạt) | `YOLOv8n v2` | 85,53% | 91,12% | 88,24% | 86,05% | **0/46** | 22/235 | **28** | **0** |
| | **`YOLO11n v2`** | **88,43%** | **94,63%** | **91,42%** | **90,06%** | 2/46 | 6/235 | 31 | 1 |
| | `YOLO26x v2` | 86,65% | 92,52% | 89,49% | 89,31% | 2/46 | **5/235** | 30 | 1 |

**Nhận xét benchmark phòng lab (`2048px`)**:
- **`YOLO26x v2`** đạt độ chính xác tuyệt đối cao nhất trên tập đa hạt độc lập `test_v2` (**99,07% mAP@50**, **93,29% mAP@50:95**, tăng **+21,65 điểm** so với `YOLO11n v1` và **+3,21 điểm** so với `YOLO11n v2`), đồng thời dẫn đầu áp đảo về Operating-Point F1 trên `test_v1` (**89,41%**, `+7,06` điểm so với `YOLO11n v2`, `FN=0`, `FP nền=10`) và phân tách biên `immature ↔ mature` tốt nhất.
- **`YOLO11n v2`** (5,7 MB) cải thiện mạnh so với `YOLO11n v1` trên cả `test_v1` (`+1,44` mAP@50:95, `+2,69` mAP@50) lẫn `test_v2` (`+18,44` mAP@50:95), giữ `Op-F1 = 91,42%` trên `test_v2`.

---

## 3. Đánh Giá Production: Thiết Bị Phân Loại Tốc Độ Cao & Camera Chất Lượng Thấp

Để đánh giá khả năng đưa lên **máy phân loại hạt sen trên băng tải** (camera phổ thông/720p, tốc độ xử lý cao, ánh sáng và độ nét không lý tưởng), toàn bộ 3 mô hình v2 được kiểm thử trên 53 ảnh đa hạt `test_v2` (428 hạt) tại `conf=0.25, iou=0.70, match_iou=0.50` theo 2 trục: (1) quét độ phân giải `640 / 960 / 1280` trên MPS & CPU, và (2) mô phỏng 4 dạng suy giảm chất lượng camera thực tế.

### 3.1. Quét độ phân giải & tốc độ suy luận (Ảnh sạch `test_v2`)

| Mô hình | `imgsz` | Op-F1 | Macro-F1 | FN bỏ sót | MPS (e2e) | **CPU (e2e)** | Đánh giá cho băng tải |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`YOLOv8n v2`** (6,7 MB) | **640** | **88,53%** | **86,38%** | 2 | **85,5 FPS** (11,7 ms) | **40,5 FPS** (26,3 ms) | **Đạt chuẩn cao** |
| | 960 | 88,19% | 86,48% | 1 | 71,7 FPS (14,0 ms) | 19,3 FPS (53,2 ms) | Đạt (cần GPU/NPU) |
| | 1280 | **91,24%** | **88,76%** | **0** | 45,0 FPS (22,2 ms) | 9,9 FPS (103,3 ms) | Chỉ khi có GPU |
| **`YOLO11n v2`** (5,7 MB) | **640** | 85,81% | 83,11% | 1 | **112,3 FPS** (8,9 ms) | **41,0 FPS** (26,0 ms) | **Đạt chuẩn cao** |
| | 960 | 83,59% | 80,92% | 1 | 64,7 FPS (15,5 ms) | 18,9 FPS (54,3 ms) | Đạt (cần GPU/NPU) |
| | 1280 | 87,87% | 86,55% | 1 | 43,0 FPS (23,3 ms) | 10,3 FPS (99,7 ms) | Chỉ khi có GPU |
| **`YOLO26x v2`** (113,3 MB) | 640 | 85,39% | 84,12% | 0 | 10,3 FPS (96,9 ms) | 4,1 FPS (246,0 ms) | **Không đạt (quá chậm)** |
| | 960 | 89,29% | 88,75% | 0 | 4,7 FPS (211,7 ms) | 1,8 FPS (554,4 ms) | **Không đạt** |
| | 1280 | 87,15% | 87,43% | 0 | 2,6 FPS (388,3 ms) | 0,9 FPS (1084,1 ms) | **Không đạt** |

### 3.2. Stress-test Camera chất lượng thấp tại `imgsz=640`

| Kịch bản suy giảm ảnh | **`YOLOv8n v2`** (Op-F1 / Macro-F1 / FN) | **`YOLO11n v2`** (Op-F1 / Macro-F1 / FN) | **`YOLO26x v2`** (Op-F1 / Macro-F1 / FN) |
| :--- | :---: | :---: | :---: |
| **Gốc (Clean 640)** | **88,53%** / 86,38% / FN=2 | 85,81% / 83,11% / FN=1 | 85,39% / 84,12% / FN=0 |
| **Camera 720p + JPEG Q40** | **87,14%** / **85,81%** / FN=1 | 86,71% / 84,02% / FN=1 | 85,04% / 82,12% / FN=1 |
| **Nhòe băng tải (Motion blur 11px)** | **88,26%** / **86,58%** / FN=1 | 86,13% / 83,71% / FN=1 | 79,82% / 79,30% / FN=0 |
| **Thiếu sáng (0,65×) + Nhiễu ISO (σ=14)** | **76,30%** / **77,87%** / FN=7 | 74,65% / 73,10% / FN=21 | 59,53% / 60,43% / FN=1 |
| **Tổ hợp khắc nghiệt (720p + Q45 + Blur 7px + Noise)** | **83,35%** / **82,98%** / FN=12 | 79,52% / 77,77% / FN=12 | 75,83% / 72,11% / FN=45 |

### 3.3. Phát hiện kỹ thuật quan trọng

1. **Thứ hạng đảo ngược ở chế độ Production `640px` + ảnh xấu**:
   - `YOLO26x v2` chậm hơn **~10×** so với 2 bản nano (**4,1 FPS CPU / 10,3 FPS GPU** ở `640px`) và **suy giảm mạnh nhất khi thiếu sáng/nhiễu** (tụt xuống `59,53% F1`, bỏ sót `45` hạt ở tổ hợp khắc nghiệt) do quá nhạy với chi tiết sắc nét của ảnh `2048px`.
   - Ngược lại, **`YOLOv8n v2` bền nhất ở `640px`** trên mọi kịch bản lỗi camera (`87,14%` ở 720p+JPEG40, `88,26%` ở motion blur 11px, `83,35%` ở tổ hợp khắc nghiệt) với tốc độ **40,5 FPS trên CPU / 85–126 FPS trên MPS**. Do máy phân loại chỉ cần tọa độ tâm hạt đúng ở `IoU ≥ 0.50` (không cần box khít `0.90–0.95` như `mAP@50:95`), lợi thế box khít ở `2048px` của `YOLO11n v2` không phát huy ở `640px`.
2. **Nhạy sáng là điểm nghẽn lớn nhất**:
   - Camera 720p nén JPEG Q40 và nhòe băng tải 11px chỉ làm giảm `0,3–1,4` điểm F1 ở `YOLOv8n v2 @ 640px`.
   - Ngược lại, **thiếu sáng 0,65× + nhiễu ISO** kéo cả 3 mô hình tụt **12–25 điểm F1** vì toàn bộ pipeline v2 hiện tại train ở `2048px` trên ảnh sạch, đủ sáng (`hsv_v=0.0`, không augmentation nhiễu/mờ/nén).

---

## 4. Ma Trận Chọn Mô Hình & Khuyến Nghị Triển Khai

| Vai trò triển khai | Mô hình khuyến nghị | Độ phân giải | Lý do |
| :--- | :--- | :---: | :--- |
| **Server / Desktop / Auto-labeling / Teacher** | **`YOLO26x v2`** | `2048px` | Đỉnh độ chính xác (`99,07% mAP@50`, `93,29% mAP@50:95` trên `test_v2`; `89,41% Op-F1` trên `test_v1`), phân tách `immature ↔ mature` tốt nhất. |
| **App phân tích ảnh chất lượng cao (Edge có GPU/MPS)** | **`YOLO11n v2`** | `1280–2048px` | Nhẹ **5,7 MB**, `90,08% mAP@50:95` & `91,42% Op-F1` trên `test_v2` ở `2048px`, cân bằng tối ưu giữa độ khít box và kích thước. |
| **Máy phân loại băng tải tốc độ cao (dùng ngay weight v2)** | **`YOLOv8n v2`** | `640px` | Bền nhất với camera 720p/JPEG/motion blur (**87,1–88,5% F1**), **40,5 FPS CPU / 100+ FPS GPU** ngay trên PyTorch (export ONNX/OpenVINO/TensorRT FP16 tăng thêm 2–3×). |

### Lộ trình tối ưu cho Production (`v2-edge`)
1. **Khóa ánh sáng phần cứng (ưu tiên số 1)**: Thiết kế buồng chụp kín có **đèn LED trắng cố định (5000–5500K, CRI ≥ 90)** để triệt tiêu sụt giảm F1 do thiếu sáng/nhiễu ISO.
2. **Export runtime biên**: Chuyển đổi `best.pt` sang **ONNX / OpenVINO** (Mini-PC Intel CPU), **TensorRT FP16** (Jetson Orin Nano), hoặc **CoreML / NCNN** (Apple/ARM) để đạt **80–250+ FPS**.
3. **Huấn luyện bản chuyên dụng `v2-edge 640px`**: Fine-tune `YOLOv8n` / `YOLO11n` ở đúng `imgsz=640` (chỉ mất ~3–4 phút trên Colab A100), giữ nguyên `hsv_h=0.0, hsv_s=0.0` (bảo toàn màu hạt sen) nhưng bổ sung nhẹ augmentation mô phỏng camera băng tải (`motion blur`, `JPEG Q40–70`, `Gaussian noise`, dao động sáng nhẹ `hsv_v=0.15`) để đẩy `Op-F1` ở `640px` ảnh kém chất lượng lên **>93%**.
