# Hạt sen — kiểm tra dữ liệu và cấu hình ngoại quan v7

Giữ YOLO Detection để vẽ bbox và phân biệt `immature` (hạt tươi), `mature` (hạt già), `overripe` (hạt đen). Bỏ mục tiêu tối ưu riêng loại vật thể ngoại lai và bỏ pipeline tổng hợp tạp chất. Không đổi annotation, split hoặc trọng số cũ.

## Dữ liệu đã kiểm tra

| Split | Ảnh | Hạt tươi | Hạt già | Hạt đen | Ảnh nhiều hạt |
|---|---:|---:|---:|---:|---:|
| Train | 415 | 138 | 183 | 96 | 2 |
| Validation | 104 | 34 | 46 | 25 | 1 |
| Test | 102 | 260 | 359 | 340 | 74 |

Đã kiểm tra toàn bộ hash ảnh export, nhãn YOLO so với manifest, file dư/thiếu và trùng hash/group qua các split. Đã đối chiếu hash ảnh và JSON nguồn `dataset_processed/2048` với manifest: không phát hiện thay đổi. Không quét lại ảnh nguồn thô `dataset/` trong khảo sát này. Test chỉ đọc hash và metadata annotation, không decode pixel hoặc trích xuất đặc trưng.

Train/validation có 522 bbox, một bbox chạm mép cần duyệt. Với input 1024, cạnh ngắn bbox có median 189 px, percentile 5% là 132 px, nhỏ nhất 22 px; đây là cơ sở chọn 1024 thay cho 2048 ở baseline mới. Phân bố này chỉ áp dụng train/validation, không bảo đảm hạt nhỏ trong ảnh nhiều hạt được phát hiện tốt. Số hạt theo lớp train lệch tối đa 1,91 lần; chưa cần oversample hoặc đổi nhãn.

Có 283 cặp train–validation với khoảng cách pHash ≤6; đây là **ứng viên duyệt**, không phải 283 cặp trùng đã xác nhận. Contact sheet 12 cặp gần nhất cho thấy nền và bố cục giống nhau dễ gây cảnh báo, có cả hạt khác màu/hướng. Chưa đủ căn cứ để xóa hoặc gộp ảnh. Cần mã hạt/lô/phiên chụp để xác nhận độc lập nhóm; hiện mới bảo đảm chống trùng pixel chính xác. Không tự chia lại dữ liệu vì sẽ phá khả năng so sánh với lịch sử.

## Đặc trưng đã trích xuất

27 đặc trưng mỗi ROI: 10 màu Lab/SV (median, IQR), 13 texture (LBP uniform, gradient, độ lệch chuẩn xám), 4 hình dạng (tỷ lệ bbox, fill, circularity, solidity). GrabCut không dùng class, kích thước ROI tối đa 256; texture chuẩn hóa về 96×96. Đặc trưng hình dạng là ước lượng từ mask, không phải đo hình học thật hay đơn vị mm. Texture vẫn có thể mang thông tin màu/ánh sáng, không xem các nhóm là độc lập hoàn toàn.

522/522 ROI qua QC tự động, **chưa duyệt mask thủ công**. `mask_preview/` và `mask_review_template.csv` phục vụ rà soát; file review chưa được đưa vào phép fit tự động. Các kết quả sau chỉ mang tính thăm dò trên split hiện có.

StandardScaler và LogisticRegression (C=1, class_weight=balanced) chỉ fit train; không tìm siêu tham số. Các probe dùng cùng 417 ROI train và 105 ROI validation.

| Probe | Balanced accuracy | Macro-F1 |
|---|---:|---:|
| Dummy | 33,3% | 20,3% |
| Màu | 94,3% | 93,7% |
| Texture | 86,0% | 85,1% |
| Hình dạng | 50,8% | 49,7% |
| Kết hợp | 95,7% | 94,7% |

Đây là phân loại khi **đã biết bbox thật**, không phải mAP/accuracy YOLO, không chứng minh YOLO dùng các đặc trưng này. Màu có tín hiệu mạnh nên giảm augmentation màu; hình dạng đơn lẻ yếu nên không chọn shape-only. Chưa có deep embedding vì chưa train checkpoint v7. Các feature chỉ phục vụ chẩn đoán, không được đưa thêm vào đầu vào YOLO.

![Probe comparison](probe_comparison.png)

## Cấu hình và triển khai theo notebook hiện có

Notebook báo cáo chính: `notebooks/02_analysis/lotus_appearance_training.ipynb`. Giữ YOLO11n/YOLOv8n/YOLO26x và input 2048 của dự án; các notebook train tương ứng và core_training đã chuyển sang profile v7. Giữ cảnh nhiều hạt/che khuất/ánh sáng/cảm biến để phục vụ video; chỉ tắt vật thể ngoại lai và cảnh hard-negative/negative bằng `include_distractors=False`.

Export mới `yolo_dataset_v7_appearance_chroma2048`, policy `dense_cut_paste_appearance_chroma_v1`, 415 real + 600 synth train, 104 val_real + 80 val_dense. Cache mới có fingerprint riêng; không ghi đè export/checkpoint v6. Test không làm nguồn cutout/nền. Chưa tạo full export v7 local; notebook train sẽ tạo trên Colab.

Cấu hình khởi đầu đặt trực tiếp trong notebook: batch 1, workers 2, cache=False, AMP, deterministic=True, 100 epochs tối đa, patience 25; AdamW lr0 0.001, weight_decay 0.0005, cosine LR, warmup 3. `hsv_h=0`, `hsv_s=0.0`, `hsv_v=0.10`; translate 0.02, scale 0.15, flip 0.5. Tắt mosaic/mixup/cutmix/copy-paste/erasing vì đã có cảnh đa hạt có kiểm soát. Giữ loss định vị và ba lớp. Đây là giả thuyết, chưa chứng minh tối ưu. Input 1024 chỉ là phân tích kích thước ROI ở phần trước, không thay đổi input train 2048 hiện có.

Chọn checkpoint bằng validation val_combined và báo cáo tách val_real/val_dense; dùng test sau khi chốt. Phân tích feature là cơ sở giảm augmentation màu, không đưa feature thủ công vào đầu vào YOLO.

## Sau train: video nhiều hạt

Giữ `notebooks/04_inference/lotus_yolo_video_test.ipynb`: checkpoint v7 → letterbox → YOLO → ByteTrack → vote nhãn theo track. Trước tiên chạy thử 120 frame để kiểm tra luồng, sau đó chạy hết video theo protocol đã chốt bằng validation. Notebook xuất MP4, thống kê frame/track, bảng số lượng và tốc độ; thêm hash checkpoint/video và hồ sơ train để truy xuất nguồn.

Không có GT bbox/class/ID theo frame thì chỉ báo cáo định tính, ổn định nhãn và tốc độ; số track không đồng nghĩa số hạt thật, có thể đổi ID/đếm lặp. Không tuning trên video giữ cho đánh giá cuối. Model vẫn có thể nhận nhầm ngoại lai tự nhiên; v7 không tối ưu riêng mục tiêu đó.

## Giới hạn kế thừa và xác minh

Ảnh tổng hợp không tăng số hạt/phiên chụp độc lập. Nhánh v7 chroma đã bỏ cắt bóng mask và photometry theo lớp; nhánh v6 cũ giữ nguyên để đối chứng. V7 dùng ánh sáng trung tính, nhân cùng hệ số BGR, tránh clipping riêng kênh và chỉ mô phỏng sensor nhẹ. Hiệu quả trên detector chưa được xác nhận trước train. Test cũ đã dùng trong lịch sử, không gọi là hoàn toàn chưa sử dụng.

Đã chạy khảo sát CPU và notebook báo cáo; chưa train YOLO v7 hoặc chạy checkpoint v7 trên video. Cần train Colab để xác nhận bộ nhớ, hội tụ và chất lượng detector. Bộ kiểm tra gồm hồi quy v6 và chế độ v7 nhiều hạt không gọi hàm sinh tạp chất.

Xác minh cuối: 30 unit/integration tests đạt; notebook báo cáo chạy toàn bộ cell và lưu bảng/biểu đồ. Các notebook train/video v7 hợp lệ về schema/cú pháp và cấu hình augmentation hợp lệ qua Ultralytics 8.4.226. Chưa xác minh train GPU trên Colab.

Bản sửa immature→mature: xem mục 5b của notebook khoa học. Mã nguồn v7 không còn điều chỉnh saturation/gamma theo nhãn; validation báo thêm lỗi hai chiều, precision/F1 từng lớp và macro-F1 tại điểm vận hành. Không tự sửa nhãn hoặc checkpoint cũ.

Kiểm chứng chroma fix trên 18 cutout train × 12 seed: ở bước photometry riêng, median độ lệch saturation immature từ 24,5 (legacy) xuống 1 mức uint8 (chroma_v1), mature từ 18 xuống 1. Median circular Hue drift P95 immature/mature từ 4° xuống 2°. Không bao gồm alpha/JPEG; không phải kết quả YOLO. Chi tiết trong chroma_fix_audit.csv và mục 5b notebook. Bộ 32 tests đạt; validation mở rộng được kiểm tra lại riêng.
