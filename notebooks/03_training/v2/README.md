# Notebooks Huấn luyện v2 (`yolo_dataset_v2_multiseed2048_colorpreserve`)

Thư mục này chứa bộ notebook huấn luyện riêng cho **v2** (bổ sung 264 ảnh đa hạt thật đợt 2, chia nguyên 8 phiên chụp EXIF). Toàn bộ notebook v1 ở `../core/` và `../full/` cùng kết quả `runs/detect/rebalanced2048/` được giữ nguyên bất biến.

## Danh sách notebook v2

| Notebook | Mô hình | Vai trò | Thư mục lưu run |
| :--- | :--- | :--- | :--- |
| [v2_yolo11n_training.ipynb](v2_yolo11n_training.ipynb) | `YOLO11n` (`2048 px`, `batch=8`) | Mô hình chính sản xuất | `runs/detect/v2_multiseed2048/` |
| [v2_yolov8n_training.ipynb](v2_yolov8n_training.ipynb) | `YOLOv8n` (`2048 px`, `batch=8`) | Đối chứng baseline đối xứng | `runs/detect/v2_multiseed2048/` |
| [v2_yolo26x_training.ipynb](v2_yolo26x_training.ipynb) | `YOLO26x` (`2048 px`, `batch=4`) | Ưu tiên độ chính xác / Teacher | `runs/detect/v2_multiseed2048/` |

## Chuẩn bị dữ liệu nhanh cho Google Colab

Dataset v2 gồm **1.565 ảnh (`14.040` bbox)**, fingerprint cố định:
`de5d11bba588c1acca178026369681c7be2173527f785ebf166159c3a168d696`.

1. **Cách nhanh nhất (không cần đẩy ~2 GB ảnh lên GitHub trước):** đóng gói 1 file `.tar` duy nhất trên máy:
   ```bash
   .venv/bin/python -m scripts.lotus_v2_dataset --export-tar outputs/
   ```
   Tải file `outputs/yolo_dataset_v2_multiseed2048_colorpreserve_de5d11bba588c1ac.tar` lên `/content/drive/MyDrive/lotus_cache/` trên Google Drive.
2. Mở notebook v2 trên Colab, chạy tuần tự **0A → 0B → 0C** (cell `0C` tự giải nén từ Drive vào ổ local runtime và kiểm toàn vẹn SHA-256).
3. Đặt `RUN_TRAIN = True` để huấn luyện; chốt mô hình qua Validation 3 tầng (`val_real`, `val_real_multi`, `val_dense`) rồi mới bật `FINAL_MODEL_SELECTED = True` và `RUN_TEST = True` để đánh giá song song trên **`test_v1` (39 ảnh đối chứng v1)** và **`test_v2` (53 ảnh đa hạt độc lập mới)**.
