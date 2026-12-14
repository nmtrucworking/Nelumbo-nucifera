# Phát hiện và phân loại hạt sen — Nelumbo nucifera

## Dataset chuẩn duy nhất

**`yolo_dataset_rebalanced2048_colorpreserve/`** là dataset chuẩn để huấn luyện và đánh giá. Bộ được chốt bằng fingerprint trong `STANDARD.json`. Các notebook chỉ đọc và xác minh; không tiền xử lý, chia lại split hay tạo lại copy-paste khi mở/chạy train.

| Split | Thật đơn hạt | Thật đa hạt | Synthetic đa hạt | Tổng ảnh |
|---|---:|---:|---:|---:|
| Train | 413 | 54 | 600 | 1.067 |
| Validation | 103 | 12 | 80 | 195 |
| Test | 28 | 11 | 0 | 39 |
| **Tổng** | **544** | **77** | **680** | **1.301** |

`data.yaml` dùng 1.067 ảnh train, **115 ảnh validation thật**, 39 ảnh test. 80 ảnh validation synthetic được đánh giá riêng bằng `data_val_dense.yaml`; `data_val_combined.yaml` cho validation kết hợp. Mỗi ảnh synthetic có ít nhất 2 bbox. Synthetic giữ màu cutout nguồn, lưu PNG; không thêm WB/gamma/exposure/bóng/AO/làm mềm. Tắt HSV và mặc định Albumentations trong notebook train.

[README dataset](yolo_dataset_rebalanced2048_colorpreserve/README.md) · [thống kê CSV](yolo_dataset_rebalanced2048_colorpreserve/statistics.csv) · [split cũ/mới](yolo_dataset_rebalanced2048_colorpreserve/provenance/yolo_dataset_rebalanced_base2048/redistribution.csv)

## Thư mục được giữ

- `yolo_dataset_rebalanced2048_colorpreserve/`: export chuẩn, gồm ảnh, nhãn, manifest, cấu hình và metadata nguồn.
- `dataset/`: ảnh/JSON gốc, video và ảnh tạm để truy vết, gán nhãn; không phải export train thứ hai.
- `runs/`: checkpoint và kết quả thí nghiệm cũ; không dùng làm nguồn training.

Đã xóa các export chroma, colorpreserve trước phân bổ, base trung gian, v3 crop/dense và `dataset_processed`. Chỉ metadata được lưu tại `provenance/`, không sao lưu thêm ảnh của các bản này. Xem [báo cáo tinh gọn](reports/canonical_dataset_cleanup.json).

## Kiểm tra bộ chuẩn

```bash
.venv/bin/python -m scripts.lotus_complete_dataset
.venv/bin/python -m scripts.lotus_dataset_statistics
```

Hai lệnh chỉ đọc/kiểm tra bộ chuẩn, không tạo dataset khác. CLI tiền xử lý/tổng hợp lịch sử yêu cầu đường dẫn đầu ra tường minh; xây revision mới bằng helper hoàn chỉnh cần `--build-new --base ... --output ...`. Không xây đè thư mục có `STANDARD.json`.

## Huấn luyện

| Model | Notebook đầy đủ | Notebook core |
|---|---|---|
| YOLO11n | [lotus_yolo_training.ipynb](lotus_yolo_training.ipynb) | [core_yolo11n_training.ipynb](core_training/core_yolo11n_training.ipynb) |
| YOLOv8n | [lotus_yolov8_training.ipynb](lotus_yolov8_training.ipynb) | [core_yolov8n_training.ipynb](core_training/core_yolov8n_training.ipynb) |
| YOLO26x | [lotus_yolo26_training.ipynb](lotus_yolo26_training.ipynb) | [core_yolo26x_training.ipynb](core_training/core_yolo26x_training.ipynb) |
| RT-DETR-X | [lotus_rtdetr_training.ipynb](lotus_rtdetr_training.ipynb) | [core_rtdetr_x_training.ipynb](core_training/core_rtdetr_x_training.ipynb) |

Run mới lưu tại `runs/detect/rebalanced2048`. Chưa train model trên bộ chuẩn này. Colab đọc bộ chuẩn của commit đang checkout; nếu chưa có trên remote, cần cung cấp thư mục chuẩn trước, pipeline không tự tạo bộ thay thế.

## Nhãn và giới hạn đánh giá

0 `immature`: hạt tươi; 1 `mature`: hạt già; 2 `overripe`: hạt đen. Đây là nhãn ngoại quan, chưa có dữ liệu sinh lý xác nhận độ chín sinh học.

Ảnh đa hạt đã phân bổ lại 54/12/11; ảnh đơn hạt giữ split cũ. Test hiện tại gồm 39 ảnh từ dữ liệu đã được sử dụng trong dự án; không gọi là holdout chưa từng xem và không so trực tiếp với benchmark 102 ảnh cũ. Metadata nhóm hiện chỉ xác nhận độc lập theo pixel; chưa đủ mã hạt/lô/phiên chụp để chứng minh độc lập thực nghiệm. Synthetic không tạo thêm mẫu chụp độc lập.

Notebook xây dựng, so sánh và hình bài báo v3/v6 được giữ làm tài liệu lịch sử, đã chặn thực thi để không tạo lại export đã bỏ hoặc trộn điểm benchmark cũ vào split hiện hành.

## Gán nhãn ảnh gốc

```bash
.venv/bin/python scripts/lotus_annotator.py --folder dataset/test
```

Sửa nguồn không tự cập nhật bộ chuẩn đã chốt. Khi duyệt lại nhãn, tạo revision mới có chủ đích và ghi rõ thay đổi. Không đổi class hoặc màu hạt để ép khớp dự đoán.
