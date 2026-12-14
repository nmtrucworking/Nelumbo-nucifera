# Đánh giá runs15 — 14/12/2026

Đã sao chép 136 tệp, 59.289.467 bytes từ `/Users/nguyenminhtruc-mac/Downloads/runs 15` vào `runs/`, đối chiếu SHA256 từng tệp; giữ nguyên nguồn. Manifest: `../runs15_import.json`.

## Xác nhận lượt train

Checkpoint thực tế YOLO11n, xác minh bằng load_registered; class0 immature, class1 mature, class2 overripe. Run `yolo11n_ft_multi_cls_only_ep48_e50`. Parent epoch48 được giữ nguyên. Best SHA256 `d7f250e4af1885f05e6cffa307228c7e8ebd7a9fd920fb1656c45765c7e8ddca`, khớp benchmark_specs và validation_selection.

- Cấu hình50 epochs, patience12; kết thúc18 epochs, best epoch6. completed=True. Best6 +patience12 khớp thời điểm kết thúc18, phù hợp early stopping; không coi đây là lỗi chỉ chạy18/50.
- trainability.json ghi64.297 trainable /2.605.369 tổng tham số, profile multi_cls_only. Freeze args đúng backbone/neck0..22 và23.cv2. Không tiếp tục cập nhật toàn mạng như runs14.
- View804 ảnh (54 real_multi +600 synthetic_multi +150 real_single), manifest và fingerprint khớp hoàn toàn view local. Không thay dataset chuẩn.
- A100,2048px,batch8,AdamW lr0=5e-5; HSV/Albumentations tắt. Train khoảng7,03 phút.
- Source commit `99e1e7d7b6503b2ce991fc7bb82676a96a6ea0b5`.
- Có best.pt và các checkpoint định kỳ epoch0.pt,epoch5.pt,epoch10.pt,epoch15.pt; không có last.pt trong gói nhận. Chỉ số epoch trong tên checkpoint nội bộ có thể bắt đầu từ0; best_epoch trong bảng dùng kết quả export và results.csv.

## So sánh validation

| Chỉ số | Parent epoch48 | Runs14 toàn mạng | Runs15 nhánh phân lớp |
|---|---:|---:|---:|
| mAP50–95 ảnh thật115 ảnh | 88,7857% | 89,1199% | 89,0515% |
| Macro-F1 ảnh thật | 90,5888% | 90,5277% | 89,9326% |
| Immature → mature ảnh thật | 2/73 | 3/73 | 3/73 |
| Mature → immature ảnh thật | 14/100 | 13/100 | 14/100 |
| mAP50–95 đa hạt thật12 ảnh | 85,4628% | 84,8915% | 85,5216% |
| Macro-F1 đa hạt thật | 90,7625% | 90,3760% | 89,4572% |
| Immature → mature đa hạt thật | 1/39 | 2/39 | 2/39 |
| Mature → immature đa hạt thật | 7/54 | 6/54 | 7/54 |
| Bbox FP nền /ảnh đa hạt thật | 0,6667 | 0,7500 | 0,8333 |

Nguồn: validation_selection.json, validation_operating_point.csv và parent_validation_operating_point.csv; conf0.25,NMS IoU0.7,matching IoU0.5 ở điểm vận hành. results.csv có train-validator mAP tốt nhất0.89093 tại epoch6; bảng dùng validation riêng best.pt0.8905149, không gộp hai lượt đo. benchmark_summary có thể dùng confusion matrix .val để ghi tỷ lệ nhầm, khác .predict một nhãn/bbox; bảng trên dùng nhất quán operating_point.

## Kết luận

**keep_parent**. Gain mAP đa hạt thật chỉ +0,0588 điểm phần trăm, trong khi macro-F1 nhóm này giảm1,3053 điểm phần trăm (vượt tolerance0,5 điểm) và immature → mature tăng một bbox. Macro-F1115 ảnh cũng giảm0,6562 điểm phần trăm, vượt tolerance. Guard không đạt dù real_multi_gain=True nhờ mAP tăng. Tại điểm vận hành đã định, chưa có bằng chứng cải thiện mục tiêu phân loại đa hạt.

Không thay parent và không nới guard để chọn candidate. Không dùng điểm test để đưa ra kết luận chọn model hoặc cấu hình tiếp; benchmark headline ghi test_evaluated=False. Tập test lịch sử đã được xem ở các lần trước, không được mô tả là đánh giá mù mới. Chỉ12 ảnh đa hạt thật nên chênh lệch nhỏ chưa chứng minh ý nghĩa thống kê hay chất lượng video. Lượt này đã có ngân sách50/12 và best từepoch6; tăng epoch thêm một cách đơn lẻ chưa có căn cứ từ kết quả này.

Bảng máy đọc: `runs15_comparison.csv`. Không huấn luyện hay chỉnh thêm cấu hình trong thao tác nhập kết quả.
