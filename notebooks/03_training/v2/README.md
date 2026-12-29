# Huấn luyện Model v2 (`yolo_dataset_v2_multiseed2048_colorpreserve`)

Chỉ cần dùng **1 notebook duy nhất**: [lotus_v2_train.ipynb](lotus_v2_train.ipynb) — thiết kế tuyến tính **5 bước**, không có các cờ khóa thừa (`RUN_TRAIN = False`, `FINAL_MODEL_SELECTED = False`...):

1. **Bước 1:** Cài thư viện, mount Drive, tải Dataset v2 vào `/content/yolo_dataset_v2_multiseed2048_colorpreserve` (tự cache về Google Drive cho các lần sau).
2. **Bước 2:** Chọn `MODEL` (`'YOLO11n'` | `'YOLOv8n'` | `'YOLO26x'`) và bấm Run để huấn luyện ngay (khóa màu `hsv=0.0`, `augmentations=[]`).
3. **Bước 3:** Đánh giá 3 tập Validation (`val_real` 148 ảnh, `val_real_multi` 45 ảnh, `val_dense` 80 synth).
4. **Bước 4:** Đánh giá Test đối chứng song song `test_v1` (39 ảnh v1) vs `test_v2` (53 ảnh đa hạt độc lập mới).
5. **Bước 5:** Đóng gói `.zip` (`best.pt` + biểu đồ + CSV) và tự lưu lên `/content/drive/MyDrive/lotus_exports_v2/`.

*(Toàn bộ notebook và kết quả v1 ở `../core/`, `../full/`, `runs/detect/rebalanced2048/` được giữ nguyên bất biến.)*
