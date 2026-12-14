# Tinh chỉnh YOLO11n — giữ nguyên dataset chuẩn

## Mốc hiện có

Parent: YOLO11n best.pt epoch 48, SHA256 `0b26503e2a420fb4db3a7c94ffe34feaae374ba29575c47fdbfa637058a8a79c`.
Dataset không đổi: `8aafcf23dfee54d1da819de69dd7e4ccf0d5e66857979d0ff0705042ffc796c1`.

Đã chạy lại chẩn đoán bằng checkpoint thật trên CPU, 2048 px, 115 ảnh validation thật / 249 bbox; conf=0.25, NMS IoU=0.7, matching IoU=0.5. Không đọc test trong bước tinh chỉnh.

- Immature → mature: 2/73 (2.74%).
- Mature → immature: 14/100 (14.00%).
- Macro-F1 tại điểm vận hành: 90.59%; precision 88.46%; recall 92.37%.

Lỗi hiện trội trên validation là mature → immature. Không tập trung tăng một lớp đến mức làm chiều ngược lại xấu đi. CSV chi tiết từng ảnh ở `baseline_validation_operating_point_per_image.csv`.

## Sửa bước đánh giá

evaluate_validation_operating_point trước đây chỉ dùng iterdir trên thư mục phẳng; dataset chuẩn chia vào real_single/real_multi/synthetic_multi nên không tìm được ảnh. Đã sửa đọc cặp ảnh/nhãn từ complete_manifest; val chỉ 115 ảnh thật, val_dense chỉ 80 synthetic, val_combined là cả hai. Từ chối train/test. Nhãn thiếu gây lỗi thay vì coi là nền âm tính.

## Hai profile, cùng parent và ngân sách

| Tham số | continue_control | gentle_geometry (mặc định) |
|---|---:|---:|
| Initial weights | Parent epoch48 | Parent epoch48 |
| Epochs / patience | 20 / 8 | 20 / 8 |
| Batch / imgsz | 8 / 2048 | 8 / 2048 |
| lr0 / lrf | 0.00005 / 0.1 | 0.00005 / 0.1 |
| Warmup | 1 epoch | 1 epoch |
| Freeze | 0 | 0 |
| Rotation / translate / scale | 15 / 0.08 / 0.5 | 5 / 0.02 / 0.15 |
| Mosaic / close | 0.5 / 10 | 0 / 0 |
| HSV / Albumentations | 0 / tắt | 0 / tắt |
| Seed / deterministic | 42 / True | 42 / True |

Giả thuyết: 600 cảnh đa hạt đã có offline, nên giai đoạn fine-tune có thể hưởng lợi khi giảm thêm biến đổi hình học online. Đây là giả thuyết cần đo, không phải hiệu quả đã được chứng minh. Các loss weights được giữ nguyên (box 7.5, cls 1.0, dfl 1.5).

## Cách chạy

Mở `lotus_yolo_training.ipynb`. Chạy 0A–0C để chuẩn bị môi trường/dataset. Phần 1 chọn REFINEMENT_PROFILE. Parent lấy từ checkpoint local hoặc ZIP benchmark trên `/content/drive/MyDrive/lotus_exports`; đối chiếu SHA256. Nếu thiếu, đặt PARENT_WEIGHTS_OVERRIDE đến file đã tải lên. Không tự dùng yolov11 pretrained COCO thay thế.

Phần 4 warm-start parent, resume=False và optimizer mới. Lưu run riêng ở `runs/detect/yolo11_refinement`, không sửa checkpoint parent. Phần 5/5B đánh giá lại cả parent và candidate trên cùng GPU, cùng 115 ảnh validation thật. Chạy profile đối chứng riêng nếu cần phân biệt lợi ích của việc chỉ tiếp tục train với giảm augmentation.

## Quy tắc chọn công bố trước

mAP@50:95 và macro-F1 không được giảm quá 0,5 điểm phần trăm; hai chiều nhầm immature ↔ mature không tăng; cần có ít nhất một chỉ số tốt hơn để thay parent. Đây là guard kỹ thuật, không phải kiểm định ý nghĩa thống kê. Candidate không đạt sẽ ghi keep_parent trong validation_selection.json.

Test mặc định tắt; phần test yêu cầu người chạy chốt model và candidate đã qua guard. Checkpoint đã fine-tune chưa được huấn luyện ở máy này: local không có CUDA/MPS; không có kết quả cải thiện mới để công bố. Kết quả CPU ở trên chỉ là chẩn đoán parent, không phải kết quả fine-tune.
