# Các phiên bản thí nghiệm (`runs/detect/`)

## Nhóm hiện hành (Dataset chuẩn `rebalanced2048`)

- `rebalanced2048/`: các lượt huấn luyện và đánh giá chính thức trên dataset chuẩn `yolo_dataset_rebalanced2048_colorpreserve` (`2048 × 2048`, giữ màu nguồn, `HSV = 0`), gồm YOLOv8n, **YOLO11n (epoch 48 — mô hình chọn)** và YOLO26x.
- `yolo11_refinement/`: 3 nhánh đối chứng tinh chỉnh từ YOLO11n epoch 48 (`multi_scene600`, `multi_cls_only`, `pair_margin_cls`). Cả 3 nhánh đều dừng ở cổng validation (`keep_parent`), giữ nguyên YOLO11n epoch 48 làm mô hình chính.

Chi tiết bảng đối chiếu và lý do lựa chọn xem tại [reports/MASTER_BENCHMARK_COMPARISON.md](../../reports/MASTER_BENCHMARK_COMPARISON.md).

## Nhóm lịch sử (Dataset v1–v7, chỉ giữ để truy vết)

- `v7_appearance_only/`: thí nghiệm chroma v2 trước khi phân bổ lại ảnh đa hạt.
- `v6_hardneg/`: thí nghiệm hard-negative trên split 102 ảnh test cũ (`v7_` là symlink trỏ về nhóm này).
- `v5_hardneg/`: bản trung gian trước `v6_hardneg`.
- `v4_instance_color/`: thử nghiệm chuẩn hóa màu từng đối tượng.
- `v3_appearance/`: thí nghiệm crop 2048 giai đoạn đầu và các lượt chạy thử/dừng sớm.
- `v3_color/`, `v2_multiseed/`, `v1_baseline/`: các thử nghiệm sơ khai ở `640–960 px`.
- `last/`, `v8_/`: bản sao/nhánh phụ của `YOLO26x` giai đoạn cũ, không phải thế hệ dataset mới.

`organization_manifest.json` lưu đường dẫn trước/sau và SHA-256 checkpoint của đợt sắp xếp `v1`–`v6`. Các thư mục lịch sử không dùng để so sánh trực tiếp với split hiện hành `rebalanced2048`.
