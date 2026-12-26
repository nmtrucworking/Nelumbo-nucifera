# Hướng dẫn đóng góp

Cảm ơn bạn đã quan tâm đến dự án **Nelumbo nucifera**. Vì đây là repo kết hợp nghiên cứu thị giác máy tính và phần mềm vận hành, mọi thay đổi cần tuân thủ các nguyên tắc tái lập dữ liệu bên dưới.

## Nguyên tắc bảo toàn dữ liệu

1. **Không sửa trực tiếp bộ chuẩn đã khóa:** `yolo_dataset_rebalanced2048_colorpreserve/` được kiểm định bằng SHA-256 trong `STANDARD.json`. Không ghi đè ảnh, nhãn hoặc tự động tái sinh synthetic bên trong thư mục này.
2. **Tạo revision mới khi thay đổi nhãn:** mọi cập nhật nhãn trên `dataset/` cần xuất ra thư mục revision mới có chủ đích (dùng `--build-new --base ... --output ...`) kèm ghi chú thay đổi.
3. **Không trộn kết quả lịch sử với benchmark hiện hành:** giữ tách biệt số liệu split 102 ảnh test cũ (`v1`–`v7`) và split chuẩn `rebalanced2048` (`39` ảnh test).
4. **Không chọn mô hình trên tập test:** mọi quyết định chọn checkpoint hoặc siêu tham số phải thực hiện trên validation thật (`val_real` / `val_real_multi`).

## Thiết lập môi trường phát triển

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Kiểm tra trước khi mở Pull Request

```bash
# 1. Xác minh dataset chuẩn (chỉ đọc)
.venv/bin/python -m scripts.lotus_complete_dataset

# 2. Chạy toàn bộ unit tests (headless Qt)
QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests

# 3. Kiểm tra whitespace / định dạng diff
git diff --check
```

## Quy ước commit & nhánh

- Tạo nhánh theo mục đích: `feat/...`, `fix/...`, `docs/...`, `refactor/...`.
- Không commit trọng số mô hình (`*.pt`, `*.onnx`), file tạm, database cục bộ (`storage/*.db`) hoặc đường dẫn tuyệt đối cá nhân trong file cấu hình.
- Với thay đổi giao diện **Lotus AI Studio**, đính kèm ảnh chụp màn hình kiểm tra trong Pull Request.
