# Kết quả pair_margin_cls

Đã nhập11 tệp/6.359.749 bytes từ gói checkpoint Downloads, đối chiếu SHA256, giữ nguyên nguồn. Đây là YOLO11n, không phải YOLOv8; kiến trúc kiểm chứng bằng bộ nạp. Có best.pt cùng contract/objective/args/results/selection và operating-point CSV; gói export nhanh không chứa toàn bộ hình đánh giá, checkpoint định kỳ hoặc last.pt. Không coi thiếu các artifact này là train thất bại.

Best SHA256 `6eaedd1a4330cf520c1043d81688955311fd90bd7ff7dad2a9aadf0b8e9a86ae` khớp selection. Dataset chuẩn và view804 ảnh khớp manifest local. Pair-margin weight0.25, margin0.5; warmup_bias_lr=5e-5 được áp dụng;64.297 trainable parameters. Budget50/patience12, kết thúc18, best6; notebook đã gửi ghi rõ EarlyStopping12 epochs. Source commit `37488152fedbe626183a4abd5ed4738e48a945b3`.

| Validation | Parent epoch48 | Runs15 BCE | Pair-margin |
|---|---:|---:|---:|
| mAP50–95 thật115 ảnh |88,7857%|89,0515%|88,7844%|
| Macro-F1 thật |90,5888%|89,9326%|89,9326%|
| Immature → mature thật |2/73|3/73|3/73|
| mAP50–95 đa hạt thật12 ảnh |85,4628%|85,5216%|85,4821%|
| Macro-F1 đa hạt thật |90,7625%|89,4572%|89,4572%|
| Immature → mature đa hạt thật |1/39|2/39|2/39|
| Mature → immature đa hạt thật |7/54|7/54|7/54|
| Bbox FP nền/ảnh đa hạt thật |0,6667|0,8333|0,8333|

Nguồn: selection và operating_point của từng run; conf0.25, NMS IoU0.7, match IoU0.5. Không đọc hay dùng test để chọn model. mAP dùng validation riêng best.pt, không trộn với mAP trong results.csv.

## Kết luận

**keep_parent**. Pair-margin tăng mAP đa hạt thật chỉ0,0193 điểm phần trăm so với parent, trong khi F1 nhóm này giảm1,3053 điểm phần trăm, immature → mature tăng1/39 →2/39. Các chỉ số điểm vận hành trên ảnh thật trùng runs15; thay đổi confidence/AP chưa chuyển thành kết quả phân lớp tốt hơn tại conf đã chọn.

Giả thuyết chỉnh warmup và thêm ranking loss chưa tạo lợi ích theo guard. Không đủ căn cứ nói warmup0.1 là nguyên nhân các lần trước không cải thiện; chưa có lượt pair_margin_control để tách tác động warmup khỏi objective mới. Không tự tăng margin hoặc hạ guard để chọn candidate. Chỉ12 cảnh đa hạt thật là mẫu nhỏ; cần phân biệt hạn chế dữ liệu/nhãn/đặc trưng với tối ưu loss. Checkpoint parent vẫn giữ nguyên.

Manifest nhập: `pair_margin_import.json`; bảng so sánh: `pair_margin_comparison.csv`. Chẩn đoán CPU độc lập được ghi riêng, không thay CSV gốc.

CPU2048 kiểm chứng độc lập trên12 ảnh real_multi đã hoàn tất: số GT, hai chiều nhầm, macro-F1 và FP nền/ảnh khớp CSV Colab (sai số dưới1e-9). Kết quả: `pair_margin_cpu_validation.csv`; không đánh giá test.
