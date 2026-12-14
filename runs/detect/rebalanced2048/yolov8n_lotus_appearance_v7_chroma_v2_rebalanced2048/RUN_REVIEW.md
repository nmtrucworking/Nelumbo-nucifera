# YOLOv8n — lần train đầu trên dataset chuẩn đã phân bổ lại

## Xác nhận run

- Hoàn tất 50 epochs trên A100 80 GB; imgsz 2048, batch 8; thời gian 26,02 phút.
- Fingerprint khớp dataset chuẩn: `8aafcf23dfee54d1da819de69dd7e4ccf0d5e66857979d0ff0705042ffc796c1`.
- 1.067 train; 115 validation thật; 80 validation synthetic đánh giá riêng; 39 test thật.
- Policy `source_color_identity_v1`; HSV bằng 0 và Albumentations mặc định tắt.
- Checkpoint nên dùng: `weights/best.pt`, best epoch 39; SHA256 khớp hồ sơ export.

## Chỉ số

| Tập | mAP@50 | mAP@50:95 |
|---|---:|---:|
| Validation thật | 96.79% | 76.12% |
| Test thật | 91.13% | 67.16% |

## Chẩn đoán

Ở điểm vận hành của `test_subset_summary.csv`: 165 bbox thật, 182 dự đoán; 151 đúng lớp/vị trí theo phép ghép của bộ đánh giá, 13 sai lớp, 1 bỏ sót và 18 dự đoán không ghép được GT. Precision 82,97%, recall 91,52%, F1 87,03%. Không thay các giá trị này bằng precision/recall tối ưu trên đường cong AP.

- Immature → mature: **1/61 = 1,64%**.
- Mature → immature: **4/57 = 7,02%**.
- Nhóm đa hạt sạch chỉ 7 ảnh, 103 bbox; mAP@50:95 70,71%.
- Nhóm có tạp chất chỉ 4 ảnh, 34 bbox; mAP@50:95 63,12%. Không suy ra ưu thế ổn định từ các subset nhỏ.

Trong results.csv, epoch 39 có validation mAP@50:95 76.00%; epoch 50 còn 73.19%. Train box loss giảm 0.46126 → 0.4015 nhưng val box loss tăng 0.96343 → 1.14364. Đây là dấu hiệu cần theo dõi quá khớp ở cuối run, chưa đủ để quy nguyên nhân riêng cho augmentation hoặc màu.

## Giới hạn diễn giải

- Chưa có run đối chứng cùng split/cấu hình để chứng minh giữ màu làm giảm nhầm lớp. Không so trực tiếp điểm với các run trên 102 ảnh test cũ.
- `confusion_matrix_test.csv` ghi 3 immature→mature trong khi bảng điểm vận hành ghi 1. Hai nguồn cho số đếm khác nhau; cần đối chiếu ngưỡng confidence và cách matching trước khi gộp, không coi chúng là cùng một tỷ lệ.
- mAP@50:95 validation re-evaluation của best.pt (76,12%) khác nhẹ dòng epoch 39 trong results.csv (76,01%). Giữ nguyên cả hai nguồn, không sửa số liệu.
- Source Downloads được giữ nguyên. Đã đối chiếu SHA256 toàn bộ 117 tệp nhập, không nạp thực thi checkpoint hoặc train lại.
