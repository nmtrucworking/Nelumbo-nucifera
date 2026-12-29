# Dataset v2 — Multi-seed 2048 Color-Preserving

Dataset huấn luyện & đánh giá phiên bản **v2** cho *Nelumbo nucifera* (`2048 × 2048 px`, giữ màu nguồn, không HSV augmentation).
Bộ dữ liệu v1 (`yolo_dataset_rebalanced2048_colorpreserve/`) được giữ nguyên bất biến cho báo cáo cuối kỳ học phần.

## Tổng quan phân bổ

| Split | Thật đơn hạt | Thật đa hạt | Synthetic đa hạt (PNG) | Tổng ảnh | Tổng bbox | `immature` | `mature` | `overripe` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 413 | 232 | 600 | 1245 | 11856 | 4521 | 4484 | 2851 |
| `val` | 103 | 45 | 80 | 228 | 1591 | 616 | 546 | 429 |
| `test_v1` | 28 | 11 | 0 | 39 | 165 | 61 | 57 | 47 |
| `test_v2` | 0 | 53 | 0 | 53 | 428 | 46 | 235 | 147 |

## Chính sách chia phiên chụp đợt 2 (chống rò rỉ dữ liệu)

Toàn bộ 264 ảnh đa hạt thật đợt 2 (`dataset/multiseed_v2/`) được gom thành **8 phiên chụp độc lập theo EXIF** (cách nhau > 120 giây) và phân bổ nguyên phiên:

| Phiên chụp | Split | Ảnh | Bbox | `immature` | `mature` | `overripe` |
|---|---|---:|---:|---:|---:|---:|
| `r2_session_02_1409` | `train` | 3 | 32 | 12 | 8 | 12 |
| `r2_session_03_1517` | `train` | 26 | 246 | 16 | 108 | 122 |
| `r2_session_04_1535` | `train` | 57 | 498 | 32 | 288 | 178 |
| `r2_session_06_1636` | `train` | 41 | 276 | 37 | 223 | 16 |
| `r2_session_07_1721` | `train` | 51 | 473 | 68 | 403 | 2 |
| `r2_session_00_other` | `val` | 33 | 205 | 52 | 85 | 68 |
| `r2_session_01_1352` | `test_v2` | 24 | 180 | 44 | 65 | 71 |
| `r2_session_05_1603` | `test_v2` | 29 | 248 | 2 | 170 | 76 |

## Tập cấu hình YAML đánh giá song song

- `data.yaml`: cấu hình chuẩn v2 (`train`: 1.245 ảnh, `val`: 148 ảnh thật qua `val_real.txt`, `test`: `images/test_v2`).
- `data_test_v1.yaml`: đánh giá trên đúng **39 ảnh test v1** (byte-for-byte giống v1) để đối chứng trực tiếp **v2 vs v1**.
- `data_test_v2.yaml`: đánh giá trên **53 ảnh đa hạt thật độc lập hoàn toàn** (2 phiên chụp tách biệt, 428 hạt).
- `data_test_combined.yaml`: đánh giá gộp cả 92 ảnh test thật (`test_v1` + `test_v2`).
- `data_val_real_multi.yaml`: đánh giá chuyên biệt trên **45 ảnh validation đa hạt thật** (gồm 33 ảnh khác camera).
- `data_val_dense.yaml`: 80 ảnh validation synthetic mật độ cao.
- `data_train_real_only.yaml`: cấu hình ablation chỉ train trên **645 ảnh thật** (không dùng synthetic).

## Xác minh toàn vẹn

```bash
.venv/bin/python -m scripts.lotus_v2_dataset
```

- **Policy:** `lotus_v2_multiseed_session_disjoint_colorpreserve_v1`
- **v2 Fingerprint:** `de5d11bba588c1acca178026369681c7be2173527f785ebf166159c3a168d696`
- **v1 Base Fingerprint:** `8aafcf23dfee54d1da819de69dd7e4ccf0d5e66857979d0ff0705042ffc796c1`
