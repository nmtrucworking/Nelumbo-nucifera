# Đánh giá runs 14 — 14/12/2026

Đã nhập 132 tệp (33.947.159 bytes) từ Downloads vào `runs/detect/yolo11_refinement/`, kiểm chứng SHA256 từng tệp. Bản gốc Downloads được giữ nguyên; không phải thao tác move đã xoá nguồn.

## Xác nhận mô hình và lượt chạy

- Checkpoint thực tế: YOLO11n, xác minh bằng bộ nạp kiến trúc; không phải YOLOv8.
- Run: `yolo11n_ft_multi_scene600_ep48`; parent YOLO11n epoch48 đã xác minh.
- Best SHA256: `56bc6afed1c9f240c8fc05c364fa6abf1a8c24bb8a09f77a4e0868d748fdedcb`, khớp validation_selection.json và benchmark_specs.json.
- Dataset chuẩn: `8aafcf23dfee54d1da819de69dd7e4ccf0d5e66857979d0ff0705042ffc796c1`.
- Train view: 54 real_multi + 600 synthetic_multi + 150 real_single = 804 ảnh; fingerprint khớp view local `451dff91cb83e67466395929075980821b7594197d2cae0b96d9d3cdee1aff64`.
- Train A100, input2048, batch8, AdamW lr0=5e-5, HSV/Albumentations tắt.
- Cấu hình **20 epochs / patience8**, hoàn tất đủ 20; đây chưa phải thử nghiệm 50/12 trong notebook local hiện tại.
- Best epoch17, thời gian train khoảng 8,16 phút; best.pt có trong gói, không có last.pt.
- Source commit `f8ef47bc2007fa918a576fb71d84788d82cec9ea`.

## So sánh validation cùng điều kiện

| Chỉ số | Parent epoch48 | Runs14 candidate |
|---|---:|---:|
| mAP50–95 thật, 115 ảnh | 88,7857% | 89,1199% |
| Macro-F1 thật, conf0.25 | 90,5888% | 90,5277% |
| Immature → mature thật | 2/73 | 3/73 |
| Mature → immature thật | 14/100 | 13/100 |
| mAP50–95 đa hạt thật, 12 ảnh | 85,4628% | 84,8915% |
| Macro-F1 đa hạt thật, conf0.25 | 90,7625% | 90,3760% |
| Immature → mature đa hạt thật | 1/39 | 2/39 |
| Mature → immature đa hạt thật | 7/54 | 6/54 |
| Bbox FP nền / ảnh đa hạt thật | 0,6667 | 0,7500 |
| mAP50–95 synthetic, 80 ảnh | 94,6619% | 95,4631% |

Nguồn: validation_selection.json; parent_validation_operating_point.csv; validation_operating_point.csv. Điểm vận hành dùng conf0.25, NMS IoU0.7, matching IoU0.5. Tỷ lệ nhầm trong benchmark_summary có thể đến từ confusion matrix của .val(), khác với chẩn đoán .predict() một nhãn/bbox; không dùng lẫn hai cách đo. results.csv ghi mAP train-validator tốt nhất 0.89347 tại epoch17; bảng trên dùng lượt validation riêng của best.pt (0.891199), không trộn hai giá trị. Args train có max_det300; lượt validation riêng dùng max_det1000 và conf0.001.

## Kết luận

Giữ **keep_parent** đúng quyết định đã lưu. Gain aggregate mAP +0,3342 điểm phần trăm và synthetic +0,8012 điểm phần trăm không bù được giảm mAP đa hạt thật −0,5713 điểm phần trăm cùng tăng immature → mature. real_multi_gain=True phản ánh mature → immature giảm một bbox, không có nghĩa toàn bộ guard đạt.

Không có bằng chứng lượt này cải thiện mục tiêu video đa hạt. Chỉ 12 ảnh đa hạt thật và 39 bbox immature ở nhóm này: tăng một lỗi tương ứng 2,56 điểm phần trăm, nên chưa suy rộng thành kết luận thống kê. Chưa có đánh giá video đi kèm chứng minh cải thiện tracking/phân loại theo thời gian.

Test đã được chạy dưới vai trò `diagnostic_candidate_not_promoted`, recommended_model=keep_parent; benchmark headline không nhập điểm test candidate. Không dùng test để chọn cấu hình tiếp và không mô tả tập test đã xem là đánh giá mù mới. Checkpoint parent không bị thay thế. Lượt này chưa kiểm chứng tác động ngân sách50/12; tăng epochs vẫn là giả thuyết, không phải cách sửa đã được xác nhận.

Manifest nhập: `../runs14_import.json`. Bảng máy đọc: `runs14_comparison.csv`.
