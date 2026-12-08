# Các phiên bản thí nghiệm

- `v1_baseline`: YOLO11n baseline.
- `v2_multiseed`: nhiều hạt, gồm kết quả test/predict notebook đầu tiên.
- `v3_color`: thí nghiệm màu, gồm test/predict notebook lượt 2.
- `v3_appearance`: appearance/accuracy với ảnh crop 2048 và các lượt chạy thử/dừng sớm.
- `v4_instance_color`: màu từng đối tượng, gồm test/predict notebook lượt 3.
- `v5_hardneg`: hard negative v5, train/validation/test và báo cáo.
- `v6_hardneg`: bản mới nhất, nhập từ `runs 7`, gồm YOLO11n, YOLOv8n, YOLO26x.
- `latest`: liên kết tương đối trỏ tới `v6_hardneg`.

Tên lượt chạy được giữ nguyên bên trong nhóm. `organization_manifest.json` ghi đường dẫn trước/sau, số file và SHA-256 checkpoint để đối chiếu. Ba lượt notebook cũ được ghép theo thứ tự và thời điểm xuất kết quả. Metadata cũ được giữ nguyên như hồ sơ lịch sử; đường dẫn tuyệt đối trong đó có thể thuộc máy train.

Notebook compare và video tìm checkpoint qua `scripts.lotus_models.default_checkpoint`, ưu tiên v6 rồi v5 rồi v3. Compare v6 dùng ba model YOLO có checkpoint; chưa có RT-DETR-X v6. Cấu hình train giữa ba checkpoint v6 khác nhau, vì vậy đây là so sánh checkpoint, chưa phải phép đo có kiểm soát để xếp hạng kiến trúc.
