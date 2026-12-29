# Báo cáo Bộ Dữ Liệu v2 — *Nelumbo nucifera* (`2048 × 2048`, giữ màu)

- **Thư mục chuẩn v2:** `yolo_dataset_v2_multiseed2048_colorpreserve/`
- **Chính sách (Policy):** `lotus_v2_multiseed_session_disjoint_colorpreserve_v1`
- **Fingerprint v2 (SHA-256):** `de5d11bba588c1acca178026369681c7be2173527f785ebf166159c3a168d696`
- **Nền v1 bất biến (Base):** `yolo_dataset_rebalanced2048_colorpreserve/` (`8aafcf23dfee54d1da819de69dd7e4ccf0d5e66857979d0ff0705042ffc796c1`)
- **Ngày tạo báo cáo:** `2026-12-29`

---

## 1. Tóm tắt nâng cấp v1 → v2

Bộ dữ liệu **v2** giữ nguyên 100% dữ liệu chuẩn **v1** (đặc biệt giữ nguyên từng byte tập `test_v1` gồm 39 ảnh để đối chứng trực tiếp) và bổ sung **264 ảnh đa hạt thật đợt 2** (`2.158` bbox mới, 100% đa hạt từ `2–15` hạt/ảnh) được phân bổ theo **8 phiên chụp EXIF độc lập** nhằm loại trừ rò rỉ dữ liệu.

| Hạng mục | v1 (`rebalanced2048`) | v2 (`multiseed2048`) | Thay đổi |
| :--- | ---: | ---: | :--- |
| Train — Tổng ảnh | 1067 | **1245** | +178 |
| Train — Ảnh thật đa hạt | 54 | **232** | +178 (+329.6%) |
| Train — Bbox ảnh thật | 1067 | **2592** | +1525 (+142.9%) |
| Val — Ảnh thật (val_real) | 115 | **148** | +33 |
| Val — Ảnh thật đa hạt (val_real_multi) | 12 | **45** | +33 (+275.0%) |
| Val — Bbox ảnh thật | 249 | **454** | +205 (+82.3%) |
| Test v1 — Benchmark đối chứng | 39 | **39** | 0 (giữ nguyên từng byte) |
| Test v2 — Holdout đa hạt độc lập | 0 | **53** | +53 ảnh (428 bbox) |
| Toàn bộ — Ảnh thật đa hạt | 77 | **341** | +264 (+342.9%) |
| Toàn bộ — Tổng ảnh / Tổng bbox | 1301 / 11882 | **1565 / 14040** | +264 ảnh / +2,158 bbox |

![Tổng quan Dataset v2](dataset_v2_overview.png)

---

## 2. Phân bổ ảnh và bbox theo split

### 2A. Toàn bộ Dataset v2 (ảnh thật + synthetic giữ màu PNG)

| Split | Đơn hạt thật | Đa hạt thật | Synthetic PNG | Tổng ảnh | Tổng bbox | Bbox/ảnh (TB) | `immature` | `mature` | `overripe` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 413 | 232 | 600 | **1245** | **11,856** | 9.52 | 4,521 (38.13%) | 4,484 (37.82%) | 2,851 (24.05%) |
| `val` | 103 | 45 | 80 | **228** | **1,591** | 6.98 | 616 (38.72%) | 546 (34.32%) | 429 (26.96%) |
| `test_v1` | 28 | 11 | 0 | **39** | **165** | 4.23 | 61 (36.97%) | 57 (34.55%) | 47 (28.48%) |
| `test_v2` | 0 | 53 | 0 | **53** | **428** | 8.07 | 46 (10.75%) | 235 (54.91%) | 147 (34.35%) |
| **Tổng** | **544** | **341** | **680** | **1,565** | **14,040** | **8.97** | **5,244** | **5,322** | **3,474** |

### 2B. Riêng phần ảnh chụp thật (không tính 680 ảnh synthetic)

| Split | Ảnh thật | Đa hạt thật (% ảnh thật) | Bbox thật | Bbox/ảnh (TB / Med) | Min–Max | `immature` | `mature` | `overripe` |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `train` | 645 | 232 (36.0%) | **2,592** | 4.02 / 1.0 | 1–29 | 463 (17.86%) | 1461 (56.37%) | 668 (25.77%) |
| `val` | 148 | 45 (30.4%) | **454** | 3.07 / 1.0 | 1–26 | 125 (27.53%) | 185 (40.75%) | 144 (31.72%) |
| `test_v1` | 39 | 11 (28.2%) | **165** | 4.23 / 1.0 | 1–30 | 61 (36.97%) | 57 (34.55%) | 47 (28.48%) |
| `test_v2` | 53 | 53 (100.0%) | **428** | 8.07 / 8.0 | 2–15 | 46 (10.75%) | 235 (54.91%) | 147 (34.35%) |
| **Tổng thật** | **885** | **341 (38.5%)** | **3,639** | **4.11** | **1–30** | **695** | **1938** | **1006** |

---

## 3. Phân nhóm 8 phiên chụp EXIF đợt 2 (chống rò rỉ dữ liệu)

264 ảnh đa hạt mới (`dataset/multiseed_v2/`, đã loại 103 bản Live Photo `*_mov.jpg` bị lệch màu và 8 ảnh move nhầm) được phân tách thành **8 phiên chụp độc lập** (cách nhau `> 120 giây` theo EXIF `DateTimeOriginal` hoặc khác nguồn thiết bị). **Toàn bộ ảnh trong cùng một phiên chỉ đi vào đúng một split:**

| Phiên chụp | Split | Thiết bị | Khung giờ (26/12) | Ảnh | Bbox | `immature` | `mature` | `overripe` |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `r2_session_00_other` | `val` | unknown | không có EXIF | 33 | 205 | 52 | 85 | 68 |
| `r2_session_01_1352` | `test_v2` | iPhone 11 | 13:52–13:58 | 24 | 180 | 44 | 65 | 71 |
| `r2_session_02_1409` | `train` | iPhone 11 | 14:09–14:10 | 3 | 32 | 12 | 8 | 12 |
| `r2_session_03_1517` | `train` | iPhone 11 | 15:17–15:29 | 26 | 246 | 16 | 108 | 122 |
| `r2_session_04_1535` | `train` | iPhone 11 | 15:35–15:54 | 57 | 498 | 32 | 288 | 178 |
| `r2_session_05_1603` | `test_v2` | iPhone 11 | 16:03–16:11 | 29 | 248 | 2 | 170 | 76 |
| `r2_session_06_1636` | `train` | iPhone 11 | 16:36–16:43 | 41 | 276 | 37 | 223 | 16 |
| `r2_session_07_1721` | `train` | iPhone 11 | 17:21–17:35 | 51 | 473 | 68 | 403 | 2 |

![Phiên chụp EXIF, mật độ hạt và hình học bbox Dataset v2](dataset_v2_sessions_and_geometry.png)

---

## 4. Tiền xử lý `2048 × 2048` & Hình học BBox (ảnh thật)

- **Chính sách tiền xử lý (`safe_square_train_crop_else_letterbox_v1`):**
  - `train` (178 ảnh đợt 2): **153** ảnh cắt vuông an toàn chứa trọn mọi bbox + lề 2%; **25** ảnh tự chuyển sang letterbox để không cắt hạt.
  - `val` (33 ảnh đợt 2): **33/33** ảnh letterbox toàn khung (100% không dùng nhãn thật khi tiền xử lý).
  - `test_v2` (53 ảnh đợt 2): **53/53** ảnh letterbox toàn khung.
  - Không áp dụng cân bằng trắng, đổi gamma/HSV hay nén suy hao màu; JPEG đầu ra chất lượng `97`, `subsampling=0`.

| Split (ảnh thật) | Bbox thật | Cạnh ngắn Min | P10 | Median | P90 | Max | Diện tích Median (px²) | Bbox `< 16 px` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 2,592 | 8.8 px | 203.2 px | **297.8 px** | 388.1 px | 531.6 px | 101,879 | 2 |
| `val` | 454 | 4.0 px | 155.4 px | **227.4 px** | 304.3 px | 382.0 px | 59,820 | 1 |
| `test_v1` | 165 | 57.9 px | 185.4 px | **234.2 px** | 334.4 px | 392.6 px | 64,660 | 0 |
| `test_v2` | 428 | 121.9 px | 178.1 px | **231.9 px** | 274.8 px | 320.5 px | 61,944 | 0 |

---

## 5. Kiểm định toàn vẹn & chống rò rỉ

Kết quả chạy `.venv/bin/python -m scripts.lotus_v2_dataset` và `tests/test_lotus_v2_dataset.py`:
- **Toàn vẹn file & nhãn:** `1.565/1.565` ảnh và nhãn khớp SHA-256 trong `complete_manifest.json` và `STANDARD.json`.
- **Chống trùng lặp pixel (`pixel_sha256`):** `0` ảnh trùng nội bộ, `0` ảnh trùng giữa `train` / `val` / `test_v1` / `test_v2`.
- **Chống rò rỉ phiên chụp (`group`):** `0` phiên chụp giao cắt giữa các split.
- **Chống rò rỉ synthetic:** 600 ảnh synthetic `train` chỉ lấy cutout từ `train` v1; 80 ảnh synthetic `val` chỉ lấy từ `val` v1; `test_v1` và `test_v2` có `0` ảnh synthetic.
- **Tương thích ngược v1:** `test_v1` (39 ảnh / 165 bbox) khớp 100% từng byte với `yolo_dataset_rebalanced2048_colorpreserve/images/test`.

---

## 6. Ý nghĩa & giới hạn cần nêu khi báo cáo kết quả v2

1. **Khắc phục nút thắt đa hạt thật của v1:** `train` tăng từ `54` lên **232 ảnh đa hạt thật** (+330%) và `val_real_multi` tăng từ `12` lên **45 ảnh đa hạt thật** (+275%), giảm mạnh phụ thuộc vào ảnh ghép synthetic.
2. **Có tập holdout độc lập thật sự (`test_v2`):** 53 ảnh / 428 hạt từ 2 phiên chụp hoàn toàn chưa từng xuất hiện trong v1 hay quá trình train/val v2, giải quyết hạn chế lớn nhất được ghi nhận ở README v1.
3. **Lưu ý phân bố lớp ở đợt 2:** Lớp `mature` chiếm tỷ trọng cao hơn trong ảnh đợt 2 (`62,6%` số bbox đợt 2; riêng `test_v2` có `46` hạt tươi / `235` hạt già / `147` hạt đen). Khi so sánh mô hình v2, nên báo cáo song song **Macro-F1 / Recall từng lớp** (đặc biệt tỷ lệ nhầm `immature ↔ mature`) trên cả `test_v1` và `test_v2` thay vì chỉ nhìn `mAP@50` tổng.
4. **Hồ sơ tệp đi kèm:** `v2_split_summary.csv`, `v2_vs_v1_comparison.csv`, `v2_session_summary.csv`, `v2_bbox_geometry.csv`, `statistics_v2.json`, `dataset_v2_overview.{png,svg}`, `dataset_v2_sessions_and_geometry.{png,svg}`.
