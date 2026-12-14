# YOLO11n — run nhập từ Downloads/runs 12

## Danh tính và kiểm chứng

Thư mục được thông báo là YOLOv8 nhưng `experiment.json`, `args.yaml` và `benchmark_summary.csv` ghi YOLO11n (`yolo11n.pt`). Nhập theo danh tính trong hồ sơ, không đổi tên/nhãn model để khớp thông báo.

Đã đối chiếu SHA256 117 tệp; best.pt khớp benchmark_specs. Dataset fingerprint `8aafcf23dfee54d1da819de69dd7e4ccf0d5e66857979d0ff0705042ffc796c1` khớp bộ chuẩn và run YOLOv8n trước.

Hoàn tất 50 epochs trên A100 80GB; best epoch 48; thời gian 26.34 phút. Dùng weights/best.pt.

## So sánh trên cùng bộ dữ liệu

| Chỉ số | YOLOv8n — runs 11 | YOLO11n — runs 12 | Chênh lệch điểm % |
|---|---:|---:|---:|
| Validation mAP@50:95 | 76.12% | 88.79% | +12.67 |
| Test mAP@50 | 91.13% | 90.80% | -0.33 |
| Test mAP@75 | 83.28% | 90.30% | +7.02 |
| Test mAP@50:95 | 67.16% | 79.26% | +12.11 |
| Test precision tại điểm vận hành | 82.97% | 83.43% | +0.46 |
| Test recall tại điểm vận hành | 91.52% | 91.52% | +0.00 |
| Test F1 tại điểm vận hành | 87.03% | 87.28% | +0.25 |

Các trường kiểm soát đã đối chiếu: source_commit, dataset_fingerprint, base_dataset_fingerprint, synthesis_policy, photometry_policy, seed, imgsz, batch, epochs, patience, workers, cache, deterministic, amp, augmentation, ultralytics, torch, synthesis_counts.
Khác biệt trong các trường trên: **không có**.

## Nhầm lớp và cảnh nhiều hạt

- Immature → mature tại điểm vận hành: YOLOv8n 1/61 (1.64%), YOLO11n 3/61 (4.92%).
- Mature → immature: 4/57 và 4/57.
- Cả hai có 151/165 đối tượng đúng theo phép ghép tại điểm vận hành, 13 sai lớp, 1 bỏ sót; dự đoán không ghép GT giảm 18 → 17.
- Đa hạt sạch: mAP@50:95 70.71% → 82.99% (7 ảnh/103 bbox).
- Có tạp chất: mAP@50:95 63.12% → 70.03% (4 ảnh/34 bbox).

## Diễn giải và giới hạn

YOLO11n có kết quả tốt hơn ở mAP@75 và trung bình nhiều ngưỡng IoU, trong khi mAP@50 và số đúng/sai lớp tại điểm vận hành không cải thiện tương ứng. Điều này gợi ý cần xem kỹ chất lượng định vị/ranking ở IoU chặt; không thể coi mức tăng mAP@50:95 là mức tăng accuracy phân loại màu.

Đây là một run mỗi kiến trúc, deterministic=False, cùng seed nhưng không phải phép đo độ biến thiên qua nhiều seed. Chưa kết luận kiến trúc luôn tốt hơn hoặc biện pháp giữ màu gây ra chênh lệch. Test chỉ có 39 ảnh đã từng được sử dụng trong dự án; các subset nhỏ và không độc lập theo lịch sử. Không lựa chọn tiếp siêu tham số dựa trên test này rồi vẫn gọi là đánh giá giữ lại chưa từng sử dụng.

Dòng best epoch trong results.csv ghi validation mAP@50:95 88,805%, lần re-evaluation best.pt ghi 88,786%; khác nhẹ được giữ nguyên theo nguồn. Confusion matrix CSV và bảng điểm vận hành có số đếm khác nhau; không trộn các ngưỡng/cách matching.

Nguồn Downloads được giữ nguyên. Không thực thi hoặc train lại checkpoint trong lần nhập này.
