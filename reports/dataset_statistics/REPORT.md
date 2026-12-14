# Thống kê đơn hạt / đa hạt — 14/12/2026

Dataset huấn luyện YOLO hiện hành là hỗn hợp: ảnh thật từ `yolo_dataset_v3_crop2048` và ảnh tổng hợp từ export `yolo_dataset_v7_appearance_chroma_v2_2048`. Ba run v7 đã nhập có cùng số lượng ảnh theo split; YOLO11n dùng policy chroma_v1, hai run YOLO26x dùng chroma_v2.

## 1. Ảnh thật: đếm trực tiếp từ nhãn đã kiểm chứng

Đơn hạt = đúng 1 bbox hạt sen; đa hạt = từ 2 bbox trở lên; âm tính = 0 bbox. Đây là số đối tượng được gán nhãn, không bảo đảm mọi hạt nhìn thấy đều đã có nhãn.

| Split | Ảnh | Đơn hạt | Đa hạt | Tỷ lệ đa hạt | Bbox | Bbox/ảnh | Min–max |
|---|---:|---:|---:|---:|---:|---:|---|
| train | 415 | 413 | 2 | 0.48% | 417 | 1.005 | 1–2 |
| val | 104 | 103 | 1 | 0.96% | 105 | 1.010 | 1–2 |
| test | 102 | 28 | 74 | 72.55% | 959 | 9.402 | 1–30 |
| Tổng | 621 | 544 | 77 | 12.40% | 1481 | 2.385 | — |

Không có ảnh âm tính trong bộ cơ sở này.

## 2. Thành phần dataset v7 đã dùng để train

Nguồn: `synthesis_counts` trong `experiment.json` của cả ba run v7; số liệu này ghi lại lúc train, không phải lần quét đầy đủ export v7 trên máy hiện tại.

| Split | Ảnh thật | Ảnh tổng hợp | Tổng | Tỷ lệ tổng hợp |
|---|---:|---:|---:|---:|
| train | 415 | 600 | 1015 | 59.11% |
| val_combined | 104 | 80 | 184 | 43.48% |
| test | 102 | 0 | 102 | 0.00% |

Ảnh train thật: 413 đơn hạt + 2 đa hạt. Validation thật: 103 đơn hạt + 1 đa hạt. Test: 28 đơn hạt + 74 đa hạt; không thêm ảnh tổng hợp vào test.

**Chưa xác minh được số đơn hạt/đa hạt chính xác của 600 ảnh train tổng hợp và 80 ảnh validation tổng hợp**, cũng như tổng bbox của toàn bộ v7: export v7 và nhãn tương ứng chưa có local. Bộ sinh có chế độ `sparse_small` chọn mục tiêu 1–4 hạt; do đó không thể gọi toàn bộ 600 ảnh là đa hạt chỉ dựa vào tên pipeline. Các run ghi nhận 0 ảnh `hard_negative_only`; trường này không tự chứng minh mọi ảnh đều đa hạt.

## 3. Bbox theo lớp trong bộ ảnh thật

| Split | immature (tươi) | mature (già) | overripe (đen) |
|---|---:|---:|---:|
| train | 138 | 183 | 96 |
| val | 34 | 46 | 25 |
| test | 260 | 359 | 340 |
| Tổng | 432 | 588 | 461 |

## 4. Ý nghĩa đối với đánh giá

- Ảnh thật train gần như toàn bộ là đơn hạt (99,52%); test chủ yếu đa hạt (72,55%). Đây là chênh lệch phân phối cần nêu khi báo cáo kết quả.
- 59,11% ảnh train v7 là ảnh tổng hợp; số lượng ảnh tăng không đồng nghĩa có thêm hạt/lô/phiên chụp độc lập. Cutout được tái sử dụng từ nguồn thật.
- Mosaic lúc train có thể tạo thêm cảnh nhiều đối tượng, nhưng không làm tăng số tệp trong dataset. Bảng trên không cộng ảnh tăng cường động.
- Ba lớp mô tả ngoại quan; không suy ra độ chín sinh học nếu thiếu dữ liệu đo độc lập.

## Nguồn và tái lập

- Bộ cơ sở: `yolo_dataset_v3_crop2048/manifest.json`; fingerprint `4781d161e406f57d8b11fbfa5f68990b5e85e241629248c023fd1bc9f23add5d`.
- Đã chạy `audit_dataset` trước khi thống kê: hash ảnh, nhãn và cách ly split hợp lệ.
- Hồ sơ run: `runs/detect/v7_appearance_only/*/experiment.json`.
- Bộ sinh: `scripts/lotus_dense_synthesis.py`.
- Chạy lại: `.venv/bin/python -m scripts.lotus_dataset_statistics`.

CSV đi kèm: `base_split_statistics.csv`, `base_per_image.csv` (621 dòng ảnh), `v7_run_composition.csv`. JSON giữ fingerprint và hồ sơ từng run.
