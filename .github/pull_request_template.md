## Tóm tắt thay đổi

<!-- Mô tả ngắn gọn mục đích của PR và các module chịu ảnh hưởng. -->

## Loại thay đổi

- [ ] Bug fix
- [ ] Tính năng mới (`vision/`, `desktop/`, `automation/`, `simulation/`, `scripts/`)
- [ ] Tài liệu / Báo cáo / Visual assets
- [ ] Refactor / Dọn dẹp cấu trúc
- [ ] Dataset revision mới (không sửa đè `yolo_dataset_rebalanced2048_colorpreserve/`)

## Kiểm tra trước khi gửi

- [ ] `python -m scripts.lotus_complete_dataset` đạt (không sửa dataset chuẩn đã khóa hash)
- [ ] `QT_QPA_PLATFORM=offscreen python -m unittest discover -s tests` đạt
- [ ] `git diff --check` sạch
- [ ] Không chứa trọng số (`*.pt`, `*.onnx`), file SQLite runtime hoặc đường dẫn tuyệt đối cá nhân

## Ảnh chụp / bằng chứng (nếu thay đổi UI hoặc kết quả đánh giá)

<!-- Đính kèm ảnh chụp hoặc trích dẫn bảng số liệu kiểm chứng. -->
