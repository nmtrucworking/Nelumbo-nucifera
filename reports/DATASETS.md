# Dataset hiện hành

Chỉ dùng `yolo_dataset_rebalanced2048_colorpreserve/data.yaml` để train. Bộ chuẩn có 1.301 ảnh và được chốt trong `STANDARD.json`. `dataset/` giữ nguồn gốc. Các export trung gian và đối chứng đã xóa; metadata ở `yolo_dataset_rebalanced2048_colorpreserve/provenance/`.

Xem `reports/canonical_dataset_cleanup.json` để biết từng thư mục đã xóa và số byte loại bỏ. 8 notebook train chỉ đọc bộ chuẩn, không tự tạo lại dataset.
