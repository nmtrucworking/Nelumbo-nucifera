# Dataset giữ màu nguồn — 14/12/2026

Dùng `data.yaml` để train YOLO/RT-DETR. Ảnh 2048×2048, ba lớp: 0 immature, 1 mature, 2 overripe.

| Split | Thật đơn hạt | Thật đa hạt | Copy-paste đa hạt | Tổng ảnh | Tổng bbox |
|---|---:|---:|---:|---:|---:|
| train | 413 | 54 | 600 | 1067 | 10331 |
| val | 103 | 12 | 80 | 195 | 1386 |
| test | 28 | 11 | 0 | 39 | 165 |

## Cấu trúc và cấu hình

- `images/{train,val,test}/{real_single,real_multi,synthetic_multi}`: ảnh theo nhóm. Test không có synthetic.
- `labels/` có cấu trúc tương ứng; ảnh và nhãn luôn di chuyển cùng nhau.
- `data.yaml`: train đầy đủ, validation chỉ 115 ảnh thật, test thật. `data_val_combined.yaml` giữ tùy chọn validation kết hợp.
- `data_val_real.yaml`: validation chỉ 115 ảnh thật, dùng `val_real.txt`.
- `data_val_dense.yaml`: validation chỉ 80 ảnh copy-paste.
- `complete_manifest.json`: bbox, hash, split, nguồn từng cutout/nền, seed và fingerprint.
- `statistics.csv`: thống kê theo nhóm/lớp; `per_image.csv`: toàn bộ danh sách ảnh.

## Quy tắc xây dựng

77 ảnh thật đa hạt được chuyển vào `real_multi` trong export mới. Ảnh gốc và bộ cơ sở được giữ nguyên để tái lập; ảnh đa hạt được phân bổ lại có chủ đích: 54 train / 12 validation / 11 test. 621 ảnh thật đã được bổ sung đầy đủ, không đổi pixel hoặc bbox; ảnh đơn hạt giữ split cũ.

680 ảnh mới được tạo bằng copy-paste: tách nền hạt bằng GrabCut, ghép alpha và che khuất, giữ màu cutout gốc: không đổi WB, hue/saturation, gamma, exposure, không thêm bóng/AO hoặc làm mềm cảm biến; synthetic lưu PNG lossless. Nguồn train chỉ tạo train; nguồn validation chỉ tạo validation; không lấy test làm nguồn. Mỗi ảnh được nhận bắt buộc có ít nhất 2 bbox; cảnh không đạt được thử lại tối đa 30 lần với seed xác định.

Synthetic tái sử dụng hạt và nền đã có, không phải mẫu chụp độc lập mới. Tập train hiện có 54 ảnh thật đa hạt; cần bổ sung ảnh nhiều hạt chụp thật từ phiên/lô riêng để kiểm chứng khả năng khái quát. Tính đúng bbox tự động chưa thay thế việc duyệt chất lượng mask và độ tự nhiên toàn bộ cảnh.

## Tái lập và xác minh

Bộ này là chuẩn đã chốt trong `STANDARD.json`. Chạy `.venv/bin/python -m scripts.lotus_complete_dataset` chỉ đọc/kiểm tra, không tạo hoặc sửa ảnh/nhãn. Notebook train không tạo lại preprocessing, base hoặc synthetic. Khi sửa nguồn phải tạo revision mới có chủ đích.

Policy: `lotus_complete_strict_multiseed_source_color_v1`. Fingerprint: `8aafcf23dfee54d1da819de69dd7e4ccf0d5e66857979d0ff0705042ffc796c1`.

Notebook train đã chuyển sang dataset này và tên run mới `_rebalanced2048`. Chưa huấn luyện model trên bộ mới; các checkpoint cũ không được coi là kết quả của dataset mới.

Giữ màu nghĩa là bước photometry trả lại đúng giá trị RGB/BGR đầu vào của cutout sau biến đổi hình học. Nội suy khi resize/xoay và trộn alpha ở biên vẫn có thể thay đổi pixel; không cam kết toàn bộ ảnh ghép giống màu tuyệt đối ảnh nguồn.


## Split mới và khả năng so sánh

74 ảnh đa hạt từ test cũ đã được phân bổ lại cùng 3 ảnh đa hạt cũ. 51 ảnh từ test cũ chuyển vào train, 12 chuyển vào validation, 11 giữ ở test. 3 ảnh đa hạt train/validation cũ đi vào train mới. Không đưa ảnh train crop theo bbox sang evaluation mới.
Test mới có 39 ảnh thật (28 đơn + 11 đa hạt). Đây là split mới của dữ liệu đã từng được sử dụng trong dự án, không phải holdout chưa từng xem. Không so trực tiếp điểm test mới với điểm trên 102 ảnh test cũ. Phải train lại model theo split mới trước khi đánh giá.
Copy-paste được tạo lại hoàn toàn từ nguồn của split mới. Không tái sử dụng ảnh synthetic cũ có thể chứa hạt từ validation/test mới. Ánh xạ split nằm ở `provenance/yolo_dataset_rebalanced_base2048/redistribution.csv`.

## Sau tinh gọn

Đây là export huấn luyện duy nhất còn giữ. `dataset/` là nguồn gốc. Các export cũ và `dataset_processed` đã xóa; `provenance/` chỉ giữ manifest/CSV, không giữ bản sao ảnh. Notebook lịch sử v3/v6 được chặn thực thi; notebook train và phân tích hiện hành đọc bộ chuẩn trực tiếp.
