# YOLO26x — run nhập từ Downloads/runs 13

## Xác nhận

Hồ sơ ghi YOLO26x (`yolo26x.pt`), không phải YOLOv8n. Fingerprint khớp dataset chuẩn và hai run đã nhập trước. Đã đối chiếu SHA256 119 tệp, gồm best.pt với benchmark_specs; không ghi đè run khác.

Hoàn tất 42/45 epochs; best epoch 22; A100 80GB; 64.19 phút. Dùng weights/best.pt thay vì mặc định dùng last.pt.

## So sánh ba cấu hình

| Model | Val mAP@50:95 | Test mAP@50 | Test mAP@50:95 | Immature → mature (điểm vận hành) |
|---|---:|---:|---:|---:|
| YOLOv8n | 76.12% | 91.13% | 67.16% | 1/61 (1.64%) |
| YOLO11n | 88.79% | 90.80% | 79.26% | 3/61 (4.92%) |
| YOLO26x | 84.22% | 91.17% | 77.75% | 15/61 (24.59%) |

## Chẩn đoán YOLO26x

- 39 ảnh test, 165 bbox thật; 186 dự đoán tại điểm vận hành.
- 139 đối tượng đúng, 26 sai lớp, 0 bỏ sót hình học và 21 dự đoán không ghép GT. Sai lớp được tính vào cả FP và FN theo lớp, không coi 0 bỏ sót hình học là recall phân lớp 100%.
- Precision điểm vận hành 74,73%; recall 84,24%; F1 79,20%.
- Immature → mature: 15/61 (24,59%); mature → immature: 4/57 (7,02%).
- Đa hạt sạch: 11/32 immature bị dự đoán mature (34,38%), trên subset chỉ 7 ảnh.
- Có tạp chất: 2/6 immature bị dự đoán mature; mẫu quá ít để suy ra tỷ lệ ổn định.
- Validation confusion-rate export: 14/73 immature → mature (19,18%). Đây là nguồn confusion-matrix khác với bảng điểm vận hành test, không trộn thành cùng tỷ lệ.

## Khác biệt cấu hình cần giữ khi diễn giải

| Model | Batch | Epochs thực tế / giới hạn | Freeze | Mosaic / close_mosaic | Tham số M | Thời gian phút |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8n | 8 | 50/50 | 0 | 0.5/10 | 3.138 | 26.02 |
| YOLO11n | 8 | 50/50 | 0 | 0.5/10 | 2.605 | 26.34 |
| YOLO26x | 4 | 42/45 | 10 | 0.25/8 | 58.815 | 64.19 |

Hai run nano có cùng cấu hình kiểm soát; YOLO26x khác batch, giới hạn epochs, freeze và mosaic. Không quy chênh lệch hoàn toàn cho kiến trúc hoặc kích thước model. Cả ba chỉ có một run, deterministic=False.

YOLO11n hiện có validation mAP@50:95 cao nhất và lỗi immature→mature thấp hơn YOLO26x trong các run đã đo. Điều này hỗ trợ ưu tiên YOLO11n theo validation; không chứng minh model lớn luôn kém hơn. Không suy ra lỗi còn lại do bước tăng màu vì run dùng source_color_identity_v1 và HSV=0. Cần kiểm tra các ROI sai và tín hiệu ảnh nguồn trước khi quy nguyên nhân.

## Hội tụ

results.csv: best epoch 22 ghi val mAP@50:95 84,079%; epoch 42 còn 81,913%. Train box loss 0,55836 → 0,38785, val box loss 0,40519 → 0,61883; có dấu hiệu quá khớp cuối run. Re-evaluation best.pt ghi 84,221%, khác nhẹ số trong epoch log; giữ nguyên các nguồn.

## Giới hạn

Test gồm 39 ảnh từng được sử dụng trong lịch sử dự án. Không so trực tiếp với benchmark cũ 102 ảnh, không tiếp tục chỉnh cấu hình theo test rồi gọi là đánh giá độc lập. Subset đa hạt/tạp chất nhỏ. Nguồn Downloads giữ nguyên; chưa chạy lại model hoặc thay đổi dataset.
