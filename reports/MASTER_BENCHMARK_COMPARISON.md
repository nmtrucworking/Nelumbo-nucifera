# Bản So Sánh Tổng Thể & Chuẩn Hóa Số Liệu Đưa Vào Báo Cáo — *Nelumbo nucifera*

Tài liệu này chuẩn hóa toàn bộ kết quả thực nghiệm trong dự án theo cùng hệ quy chiếu, giải thích lý do các lần chạy/test trước đây có thông số khác nhau, chốt các bảng số liệu chính thức nên đưa vào báo cáo và lọc bỏ các lượt chạy thử/trùng lặp/lỗi thời không cần báo cáo.

Các bảng CSV máy đọc tương ứng:
- [master_rebalanced2048_models.csv](master_rebalanced2048_models.csv) — Bảng so sánh chính 3 kiến trúc trên bộ chuẩn.
- [master_yolo11_refinement_ablation.csv](master_yolo11_refinement_ablation.csv) — Bảng đối chứng 3 nhánh tinh chỉnh từ Parent `YOLO11n`.
- [master_roi_probes_summary.csv](master_roi_probes_summary.csv) — Bảng phân tích đặc trưng ROI trên bộ chuẩn.

---

## 1. Tại sao các lần test trong dự án có thông số khác nhau?

Qua đối chiếu toàn bộ `experiment.json`, `args.yaml` và `run_metadata.json` trong `runs/`, sự khác biệt thông số giữa các lần test đến từ **5 nguyên nhân kỹ thuật rõ ràng**:

1. **Thay đổi tập dữ liệu & phân bổ lại ảnh đa hạt (Split Shift — quan trọng nhất):**
   - *Giai đoạn đầu (`v1`–`v2`):* chạy trên 5 hoặc 54 ảnh lẻ ở `640 px`, chưa cố định split.
   - *Giai đoạn `v3_appearance` → `v6_hardneg` → `v7_appearance_only`:* đánh giá trên **102 ảnh test cũ (`959 hạt`, 72,55% ảnh nhiều hạt)** trong khi tập `train` thật chỉ có `2/415` ảnh nhiều hạt (`0,48%`). Chênh lệch phân phối này khiến F1 trên test thấp (`0,41–0,72`) và lỗi nhầm `immature → mature` rất cao (`12,3%–88,9%`).
   - *Giai đoạn chuẩn hiện hành (`rebalanced2048_colorpreserve`, fingerprint `8aafcf23dfee54d1...`):* 77 ảnh đa hạt thật được phân bổ lại thành `54 train / 12 val / 11 test`, kết hợp 680 ảnh copy-paste PNG giữ màu nguồn (`600 train + 80 val`). Tập **Validation thật có 115 ảnh (`249 hạt`)**, tập **Test chuẩn có 39 ảnh (`165 hạt`: 28 đơn hạt + 11 đa hạt)**.
2. **Hai giao thức đo lường khác nhau trên cùng một checkpoint:**
   - **Chỉ số đường cong PR (`model.val()`, cột `mAP@50`, `mAP@50:95`):** quét toàn dải ngưỡng tin cậy từ `conf = 0.001`, `NMS IoU = 0.70`, `max_det = 1000` (lưu ý: `results.csv` lúc đang train dùng `max_det = 300` nên lệch nhẹ `0,03–0,20` điểm % so với lượt `.val()` độc lập của `best.pt`).
   - **Chỉ số tại điểm vận hành thực tế (`model.predict()`, cột `op_precision`, `op_recall`, `op_f1`):** chốt cứng ngưỡng triển khai **`conf = 0.25`, `NMS IoU = 0.70`, `Match IoU = 0.50`**, ghép 1–1 để đếm chính xác từng hạt nhầm lớp (`immature ↔ mature`) và bbox dư nền. Các lượt chạy notebook cũ trước ngày 15/12 dùng `NMS IoU = 0.45` nên ra tổng số bbox dự đoán khác với giao thức chuẩn `0.70`.
3. **Khác độ phân giải đầu vào (`imgsz`):** Các bản lịch sử từng chạy rời rạc ở `640`, `800`, `960`, `1280` và `2048 px` (ví dụ trong `v6_hardneg`, `YOLO26x` chạy ở `960 px`, `YOLOv8n` ở `1280 px`, chỉ `YOLO11n` ở `2048 px`). Chỉ từ nhóm **`rebalanced2048`** cả 3 kiến trúc mới đồng nhất **`2048 × 2048 px`**.
4. **Khác cấu hình siêu tham số của mô hình lớn `YOLO26x`:** Trên bộ chuẩn `rebalanced2048`, `YOLOv8n` và `YOLO11n` đối xứng hoàn toàn (`batch = 8, epochs = 50, freeze = 0, mosaic = 0.50`). Riêng `YOLO26x` (`58,82M` tham số) phải dùng `batch = 4, epochs = 45 (dừng sớm ở 42), freeze = 10, mosaic = 0.25` để vừa bộ nhớ GPU và chống quá khớp.
5. **Khác phạm vi tập train ở các nhánh tinh chỉnh (`yolo11_refinement`):** 3 nhánh fine-tune từ `YOLO11n` epoch 48 chỉ huấn luyện trên view rút gọn **804 ảnh** (`54 real_multi + 600 synthetic_multi + 150 real_single`) với `lr0 = 5e-5`.

> **Nguyên tắc lập báo cáo:** Chỉ lấy nhóm **`rebalanced2048`** (cùng fingerprint `8aafcf23dfee54d1...` và cùng `2048 px`) làm **Bảng kết quả chính**. Tuyệt đối không trộn điểm test trên 102 ảnh lịch sử vào bảng 39 ảnh test chuẩn hiện hành.

---

## 2. Bảng Kết Quả Chính Thức (Đưa vào phần Kết quả thực nghiệm)

**Hệ quy chiếu chung:** Dataset chuẩn `yolo_dataset_rebalanced2048_colorpreserve` (`1.067 train / 115 val thật / 39 test thật`), ảnh `2048 × 2048`, tắt hoàn toàn biến đổi màu (`hsv_h = hsv_s = hsv_v = 0.0`), GPU NVIDIA A100-SXM4-80GB.

### Bảng 2A — So sánh tổng thể 3 kiến trúc Detector trên Dataset chuẩn

| Tiêu chí / Chỉ số | YOLOv8n | **YOLO11n (Mô hình chọn)** | YOLO26x |
|---|---:|---:|---:|
| **Tham số / Kích thước `best.pt`** | 3,138 M / 6,66 MB | **2,605 M / 5,71 MB** | 58,815 M / 113,30 MB |
| **GFLOPs (tại `2048 px`)** | 89,6 | **73,1** | 2.193,3 |
| **Cấu hình train (`batch` / `freeze` / `mosaic`)** | `8` / `0` / `0.50` | **`8` / `0` / `0.50`** | `4` / `10` / `0.25` |
| **Số epoch chạy (Best epoch) / Thời gian** | 50 (`ep 39`) / 26,02 phút | **50 (`ep 48`) / 26,34 phút** | 42 (`ep 22`) / 64,19 phút |
| **Val thật (`115 ảnh`) — mAP@50** | **96,79%** | 96,64% | 94,45% |
| **Val thật (`115 ảnh`) — mAP@50:95** *(tiêu chí chọn)* | 76,12% | **88,79%** | 84,22% |
| **Test chuẩn (`39 ảnh`) — mAP@50** | 91,13% | 90,80% | **91,17%** |
| **Test chuẩn (`39 ảnh`) — mAP@50:95** | 67,16% | **79,26%** | 77,75% |
| **Test Điểm vận hành (`conf=0.25`) — Precision** | 82,97% | **83,43%** | 74,73% |
| **Test Điểm vận hành (`conf=0.25`) — Recall** | **91,52%** | **91,52%** | 84,24% |
| **Test Điểm vận hành (`conf=0.25`) — F1** | 87,03% | **87,28%** | 79,20% |
| **Test Lỗi nhầm `immature → mature`** (`61 hạt tươi`) | **1/61 (1,64%)** | 3/61 (4,92%) | 15/61 (24,59%) |

### Bảng 2B — Phân rã theo từng lớp và từng nhóm cảnh trên tập Test chuẩn (`39 ảnh / 165 hạt`)

| Nhóm phân rã | Chỉ số | YOLOv8n | **YOLO11n (Chọn)** | YOLO26x |
|---|---|---:|---:|---:|
| **Theo lớp (`mAP@50:95` / `F1` PR-curve)** | `0: immature` — Hạt tươi (`61 hạt`) | 61,17% / 88,84% | **80,21% / 90,23%** | 75,28% / 81,95% |
| | `1: mature` — Hạt già (`57 hạt`) | 73,19% / **90,79%** | **83,37%** / 89,31% | 81,80% / 83,11% |
| | `2: overripe` — Hạt đen (`47 hạt`) | 67,11% / 87,94% | 74,21% / **88,95%** | **76,17%** / 86,99% |
| **Theo mật độ & bối cảnh (`op_F1` tại `conf=0.25`)** | Đơn hạt sạch — `clean_single` (`28 ảnh`) | **89,66%** | 85,25% | 84,75% |
| | **Đa hạt sạch — `clean_multi` (`7 ảnh`)** | 87,56% | **89,30%** | 80,00% |
| | Có tạp chất ngoài — `with_impurities` (`4 ảnh`) | **83,33%** | 82,86% | 72,22% |

---

## 3. Bảng Đối Chứng Tinh Chỉnh YOLO11n (Đưa vào mục Ablation / Thảo luận)

| Biến thể | Tham số cập nhật | `val_real` (`115 ảnh`) mAP@50:95 | `val_real` Macro-F1 | `val_real_multi` (`12 ảnh`) mAP@50:95 | `val_real_multi` Macro-F1 | Nhầm `imm → mat` (`val_real_multi`) | FP nền / ảnh (`val_real_multi`) | Quyết định |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Parent YOLO11n (ep 48)** | 2.605.369 (toàn mạng) | 88,79% | **90,59%** | 85,46% | **90,76%** | **1/39** | **0,67** | **GIỮ LÀM MÔ HÌNH CHÍNH** |
| `FT multi_scene600` (Runs 14) | 2.605.369 (toàn mạng, 20 ep) | **89,12%** | 90,53% | 84,89% | 90,38% | 2/39 | 0,75 | `keep_parent` (giảm mAP đa hạt thật) |
| `FT multi_cls_only` (Runs 15) | 64.297 (chỉ đầu phân lớp BCE) | 89,05% | 89,93% | **85,52%** | 89,46% | 2/39 | 0,83 | `keep_parent` (giảm Macro-F1 > 0,5%) |
| `FT pair_margin_cls` | 64.297 (đầu cls + PairMargin) | 88,78% | 89,93% | 85,48% | 89,46% | 2/39 | 0,83 | `keep_parent` (không vượt Parent) |

---

## 4. Bảng Bổ Trợ: Phân Tích Đặc Trưng ROI, Giải Thích Mô Hình (XAI) & Video Pilot

### 4A — Khả năng phân biệt nội tại của các nhóm đặc trưng trên ROI thật (`train = 1.064`, `val = 248` ROI đạt QC)

| Nguồn phân tích | Nhóm đặc trưng (Số chiều) | Val Balanced Accuracy | Val Macro-F1 | Ý nghĩa đưa vào báo cáo |
|---|---|---:|---:|---|
| `lotus_appearance_training.ipynb` | **Color — Lab & HSV S/V (10)** | **90,56%** | **89,87%** | Tín hiệu chủ đạo phân biệt 3 lớp ngoại quan → cơ sở khóa biến đổi màu (`colorpreserve`). |
| `lotus_surface_texture_analysis.ipynb` | **Surface Texture — GLCM + LBP + Grad (44)** | **80,01%** | **78,99%** | Tín hiệu mạnh thứ hai, vượt baseline độ sáng đơn thuần (`70,17%`, `+9,85` điểm %). |
| `lotus_local_morphology_analysis.ipynb` | **Local Morphology — Hai đầu hạt (14)** | **69,69%** | **69,20%** | Bổ sung đáng kể cho hình học toàn cục (`+24,24` điểm % khi kết hợp 21 chiều). |
| `lotus_shape_geometry_analysis.ipynb` | **Shape + Hu Moments (14)** | **46,30%** | **46,60%** | Vượt `Dummy` (`33,33%`, 95% CI `[+7,1%, +19,4%]`) nhưng chồng lấn lớn, không đủ đứng riêng. |

### 4B — Giải thích quyết định Detector `YOLO11n` (`val`, `2048 px`, `n = 39` hạt dự đoán đúng)
- **`identity`:** `mean_drop = 0,0000`, giữ `100%` lớp và `IoU = 1,0000`.
- **`foreground_gray` (khử màu hạt, giữ độ sáng):** điểm quyết định sụt **`0,6810`** (median **`0,9016`**), làm **`76,92%`** số hạt bị đổi lớp dự đoán dù khung bao vẫn giữ `IoU = 0,9859`.
- **`outside_gt_blur` (làm mờ toàn bộ nền ngoài GT):** giữ **`100%`** lớp dự đoán (`0%` đổi lớp, `mean_drop = 0,0609`).

### 4C — Kiểm thử Pipeline Video Pilot theo tần suất lấy mẫu (`test-01_01.mp4`, 6 giây đầu, `YOLO11n` ep48, `2048 px`)

| FPS mục tiêu (Thực tế) | Số frame xử lý | Cửa sổ bỏ phiếu (`3,0s`) | `raw_switch_rate` | `stable_switch_rate` | Số track xác nhận |
|---|---:|---:|---:|---:|---:|
| `2 FPS` (`2,00`) | 12 | 6 quan sát | 20,92% (109/521) | 10,75% (56/521) | 75 |
| **`5 FPS` (`4,99`) — Mặc định** | **30** | **15 quan sát** | **5,44% (89/1.636)** | **2,69% (44/1.636)** | **86** |
| `10 FPS` (`9,98`) | 60 | 30 quan sát | 4,45% (154/3.458) | 1,21% (42/3.458) | 80 |

---

## 5. Tiến Hóa Lịch Sử (Chỉ nêu ngắn ở mục Phương pháp nếu cần giải thích lý do làm lại Dataset)

| Giai đoạn Dataset | Phân bố ảnh đa hạt thật (`Train / Val / Test`) | Chính sách màu Synthetic | Val mAP@50:95 | Test mAP@50:95 | Test Nhầm `imm → mat` | Bài học rút ra |
|---|---|---|---:|---:|---:|---|
| `v3_appearance` (Cũ) | `2 / 1 / 74` (Test `102 ảnh`) | Không có synthetic đa hạt | 96,40% | 58,58% | 153/260 (58,85%) | Train chỉ có hạt đơn không khái quát được cảnh cụm hạt. |
| `v6_hardneg` (Cũ) | `2 / 1 / 74` (Test `102 ảnh`) | Đổi màu/WB theo lớp + tạp chất giả | 98,30% | 70,27% | 127/260 (48,85%) | Ghép đa hạt giúp tăng mAP nhưng dịch màu synthetic gây nhầm hạt tươi thành già. |
| `v7_chroma` (Cũ, `batch=1`) | `2 / 1 / 74` (Test `102 ảnh`) | Nhân sáng đồng nhất, thiếu đa hạt thật | 96,20% | 30,40% | 83/260 (31,92%) | Chỉ dựa vào synthetic mà không có ảnh đa hạt thật trong train/val làm hỏng chọn mốc model. |
| **`rebalanced2048` (Chuẩn)** | **`54 / 12 / 11` (Test `39 ảnh`)** | **Giữ nguyên BGR nguồn (PNG) + `HSV=0`** | **88,79%** | **79,26%** | **3/61 (4,92%)** | **Val phản ánh đúng độ khó thực tế; lỗi nhầm `imm → mat` giảm mạnh.** |

---

## 6. Danh Mục Các Lượt Chạy / Test Không Quan Trọng — Nên Loại Bỏ Khỏi Báo Cáo

| Nhóm loại bỏ | Các thư mục / lượt chạy cụ thể | Lý do loại bỏ khỏi báo cáo |
|---|---|---|
| **1. Lượt train sơ khai `640–960 px` trên dataset v1–v4 đã nghỉ** | `v1_baseline/*`, `v2_multiseed/*`, `v3_color/*` (trong đó `yolo11n_lotus_color_v3` dừng ở 5 epoch), `v4_instance_color/*` | Dùng bộ nhãn và độ phân giải cũ (`640/960 px`), chưa có quy trình chuẩn hóa EXIF/letterbox `2048 px` và kiểm định SHA256. |
| **2. Lượt chạy nháp / gián đoạn / lệch kích thước trong `v3` & `v5`** | `v3_appearance/yolov8n_..._interrupted_check` (`1 epoch`), `yolo26x_..._v3_crop2048` & `-2` & `_mps960` (không có `best.pt`), `-6` (`1280 px`), `-7` (`800 px`); `v5_hardneg/*` | Lượt kiểm tra kỹ thuật dừng sớm, thiếu trọng số hoàn chỉnh hoặc bản trung gian `v5` đã được thay thế hoàn toàn bởi `v6_hardneg`. |
| **3. Bản sao trùng lặp hoặc biến thể phụ của `v6` / `v7`** | `runs/detect/last/*`, `runs/detect/v8_/*`, toàn bộ thư mục hậu tố `*_reports`, `*_test_local`, `v7_appearance_only/yolo26x_..._chroma_v2_crop2048` (chưa đánh giá test) | Trùng hoặc chỉ lặp lại nhánh `YOLO26x hardneg_v6` với số epoch khác (`45` vs `60`), dễ gây nhầm tên `v8_` là thế hệ dataset mới. |
| **4. Điểm Test của các nhánh Refinement không được chọn** | `yolo11_refinement/*_test_diagnostic` (`multi_scene600`, `multi_cls_only`) | Đã bị loại ở bước cổng Validation (`keep_parent`); đưa điểm test của candidate bị loại lên bảng chính sẽ vi phạm kỷ luật chống chọn mô hình trên tập test. |
| **5. Các lượt `predict`, `predict_single`, `compare`, `video` cũ (04/12 – 09/12)** | `runs/predict/lotus_test_20261204_*`, `20261208_*`; `runs/predict_single/20261204_*`..`20261207_*`; `runs/compare/*`; `runs/video/20261208_*`, `20261209_*` | Chạy trên tập ảnh cũ (`5`, `54`, hoặc `102` ảnh), dùng checkpoint cũ và `NMS IoU = 0.45` chưa đồng bộ. Chỉ giữ lượt chạy mới ngày `15/12/2026` nếu cần hình minh họa. |
| **6. Pilot lấy mẫu video cửa sổ cố định cũ** | `runs/pipeline/sampling_pilot_{2,5,10}fps` | Dùng cố định `15 observations` cho mọi FPS (khiến cửa sổ thời gian thực bị lệch thành `7,5s / 3,0s / 1,5s`); đã được thay bằng `sampling_time_window_{2,5,10}fps` (cố định đúng `3,0 giây`). |
