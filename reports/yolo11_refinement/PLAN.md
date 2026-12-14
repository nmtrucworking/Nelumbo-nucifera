# Tinh chỉnh YOLO11n — giữ nguyên dataset chuẩn

## Lượt hiện hành: pair_margin_cls — đổi mục tiêu học và sửa warmup bias

Sau runs14/15 chưa qua guard, không tiếp tục đổi tỷ lệ ảnh hoặc tăng epochs. Kiểm tra loss native8.4.226 xác nhận classification BCE độc lập theo lớp; bổ sung objective phân biệt trực tiếp immature/mature ở các anchors đã được TAL gán positive. Đây là thử nghiệm kỹ thuật, không hứa hẹn cải thiện hay đóng góp nghiên cứu mới.

**Phát hiện cấu hình:** args.yaml của cả runs14/15 ghi lr0=0.00005 nhưng warmup_bias_lr=0.1. Native trainer khởi động nhóm bias từ warmup_bias_lr, tức mức đầu gấp2000 lần lr0; đây là lệch có thật trong cấu hình, chưa chứng minh là nguyên nhân sai lớp. Profile mới đặt warmup_bias_lr=5e-5. `pair_margin_control` có cùng sửa warmup và toàn bộ hyperparameters/dữ liệu/freeze, chỉ dùng BCE gốc; profile này là đối chứng cho objective mới. So sánh duy nhất với runs15 thay cảwarmup lẫnloss nên không thể xác định tác động từng yếu tố.

Objective trên một positive immature: BCE +0.25*t_immature*softplus(0.5 +z_mature −z_immature); chiều mature đối xứng. t là soft assignment target native, không phải nhãn validation. Auxiliary đặt ở phần tử lớp đúng trong tensor loss; tổng vẫn được native YOLO chuẩn hóa bằng target_scores_sum và nhân cls gain. Background và overripe anchors không có auxiliary; BCE, TAL, bbox/DFL, optimizer và inference giữ cơ chế native. Pair softplus có gradient hữu hạn và được tính float32 dưới AMP. Đây là khuyến khích margin, không phải ràng buộc cứng hoặc bảo đảm calibration.

| Thiết lập | Lượt mới |
|---|---|
| Profile | pair_margin_cls; đối chứng pair_margin_control |
| Parent | Epoch48 đã xác minh SHA; không khởi tạo từ candidate bị loại |
| Train | Đúng cùng804 sample IDs/hashes như runs15;54 multi thật+600 synthetic+150 single thật |
| Phạm vi cập nhật | Detect.cv3,64.297 tham số; giữ frozen BN stats |
| Budget |50 epochs /patience12;checkpoint mỗi5 epochs |
| lr0 /warmup_bias_lr |5e-5 /5e-5 |
| Pair margin /weight |0.5 logit /0.25 |
| Màu | Không đổi pixel nguồn;HSV/Albumentations tắt |
| Guard | Giữ nguyên115 real,12 real_multi,80 synthetic;không hạ ngưỡng |
| Test | Tắt, không dùng chọn hyperparameters |

Run mới `yolo11n_ft_pair_margin_cls_ep48_e50`. Helper phiên bản6, thêm `scripts/lotus_pair_margin.py`; root/core tự reload module. experiment.json và objective.json ghi objective chính xác. Callbacks cài criterion sau khi native EMA đã khởi tạo và xóa criterion khỏi EMA trước validation/save; training-only class không vào .pt. Validation loss vẫn BCE chuẩn, training cls_loss gồm BCE+aux, không so trực tiếp hai đường loss như cùng objective.

Đã kiểm tra native trainer1 epoch trên fixture2 ảnh64px ởCPU, objective active và trainability đúng;best.pt không chứa tham chiếu module loss tùy chỉnh, load/predict bằng YOLO chuẩn thành công. Các fixture chỉ là kiểm thử tích hợp và đã xóa, không phải dataset mới/kết quả chất lượng2048. Unit tests kiểm tra weight0 tương đươngBCE, background/overripe không đổi, gradient đẩy đúng cảhai chiều, logits cực trị hữu hạn. Còn phải chạy Colab2048 và kiểm định thực tế;12 cảnh validation đa hạt vẫn là hạn chế lớn. Không tự sửa nhãn để làm candidate qua guard.

Nguồn kỹ thuật đối chiếu: mã cài đặt Ultralytics8.4.226 (v8DetectionLoss,BaseTrainer) và https://docs.ultralytics.com/usage/engine/ .

## multi_cls_only — lượt trước, runs15 không đạt guard — giới hạn cập nhật vào nhánh phân lớp

Runs14 học toàn mạng với view804 ảnh: synthetic mAP tăng nhưng mAP đa hạt thật giảm 0.854628 → 0.848915; immature → mature đa hạt tăng 1/39 → 2/39. Parent epoch48 vẫn được chọn. Không xem hay dùng điểm test để thiết kế lượt này.

Giả thuyết: giới hạn thích nghi vào nhánh phân lớp để hạn chế làm lệch backbone/neck và nhánh bbox. Đây chưa phải bằng chứng đặc trưng/định vị bị trôi là nguyên nhân. Giữ đúng 804 ảnh và nhãn như runs14, không thêm/sửa pixel, không đưa validation/test vào train. Profile `multi_cls_only` đóng băng modules0..22 và Detect.cv2 của YOLO11n; chỉ Detect.cv3 trainable, DFL vẫn frozen mặc định. Tham số native freeze của Ultralytics8.4.226 cũng giữ frozen BatchNorm running statistics ở eval; nguồn đã đối chiếu mã cài đặt và tài liệu https://docs.ultralytics.com/modes/train/ .

| Tham số | Cấu hình mới |
|---|---|
| Initial weights | Parent epoch48, SHA256 đối chiếu |
| Phạm vi train | Detect.cv3 — 64.297/2.605.369 tham số (2,47%) |
| Train view | 54 real_multi +600 synthetic_multi +150 real_single, đúng cùng sample IDs với runs14 |
| Epochs / patience | Tối đa50 /12 |
| Checkpoint định kỳ | Mỗi5 epochs, ngoài best/last |
| lr0 / lrf / warmup | 5e-5 /0.1 /1 epoch |
| Optimizer / imgsz / batch | AdamW /2048 /8 |
| HSV / Albumentations | 0 /tắt |
| Geometry | Giữ gentle_geometry |
| Selection | Giữ guard real toàn bộ, real_multi, synthetic; test mặc định tắt |

Run mới `yolo11n_ft_multi_cls_only_ep48_e50`, root/core đồng bộ; helper phiên bản5 được kiểm tra để tránh dùng module cached cũ. Callback on_train_start đối chiếu tensor trainable và native freeze patterns; sai phạm vi sẽ dừng. Ghi `trainability.json` để kiểm chứng trong ZIP. Tham số bbox frozen không bảo đảm mAP không đổi: thay đổi confidence/nhãn có thể đổi NMS và tập detection cuối.

Profile `multi_scene600` vẫn có thể chạy làm đối chứng toàn mạng ở cùng50/12; không suy riêng tác động freeze bằng so sánh duy nhất với runs14 chỉ20/8. Dataset chuẩn và danh sách view cũ không bị chỉnh. Fingerprint view mới ghi trong `training_views/multi_cls_only_seed42/training_view.json`; khác tên profile nhưng cùng sample IDs/hashes của runs14.

Kiểm tra triển khai: nạp parent thực trên CPU, mô phỏng native freeze, chạy native BaseTrainer._model_train rồi một bước loss/backward/AdamW với batch2 ở64px. Nhánh classification đổi; tất cả trọng số và buffers ngoài cv3 bitwise không đổi; 69 BatchNorm ở phần frozen đang eval. Guard từ chối khi cố bật trainable ở backbone. Đây là smoke test kỹ thuật, **không phải lượt fine-tune2048 hoặc kết quả chất lượng**. Local không có CUDA/MPS; chưa có checkpoint mới đã train theo profile này. Validation chỉ12 cảnh đa hạt thật nên không đại diện đầy đủ video; giữ nguyên guard thay vì hạ ngưỡng để promote.

## multi_scene600 — lượt trước, kết quả runs14 không đạt guard

Thông tin mục tiêu sử dụng đã rõ: frame video chứa nhiều hạt. Do đó real_mix150 không còn là mặc định; giảm synthetic xuống 150 và giữ 413 single làm lệch mục tiêu cảnh. Profile mặc định root/core nay là **multi_scene600** (helper phiên bản 4).

| Loại ảnh train | Số ảnh | Tỷ trọng ảnh |
|---|---:|---:|
| Đa hạt thật | 54 | 6,72% |
| Đa hạt tổng hợp | 600 | 74,63% |
| Đơn hạt thật | 150 | 18,66% |
| Tổng | 804 | 100% |

654/804 = 81,34% ảnh đa hạt. Giữ toàn bộ real_multi và synthetic_multi train; single chọn 50/lớp theo SHA256(seed:id), không xem validation để chọn. Parent epoch48 đã được train trên toàn bộ 413 single thật; 263 ảnh single còn lại không bị xoá, chỉ không được lấy trong lượt thích nghi cuối. Đây là giả thuyết về thành phần fine-tune theo miền sử dụng, không phải tỷ lệ tối ưu đã xác nhận. Các siêu tham số ngoài ngân sách train giữ nguyên gentle_geometry; không bật biến đổi màu. Ngân sách hiện hành tăng lên tối đa 50 epochs, patience=12 (trước đó 20/8). Vì đồng thời đổi thành phần train và ngân sách, không quy toàn bộ chênh lệch kết quả cho riêng tỷ lệ ảnh. Không lấy frame test video đưa vào train.

Fingerprint view: `451dff91cb83e67466395929075980821b7594197d2cae0b96d9d3cdee1aff64`. File `training_views/multi_scene600_seed42/training_view.json` ghi danh sách và thống kê. Bbox synthetic vẫn chiếm 9264/10068 = 92,01%; 54 cảnh thật là hạn chế dữ liệu rõ rệt. Số ảnh/bbox không đo được độc lập mẫu, mức che khuất, kích thước hạt, chuyển động hoặc độ giống video.

Validation thật gồm 103 single + 12 multi; chỉ số gộp có thể che khuất lỗi trên multi. Bổ sung YAML/TXT tham chiếu riêng 12 real_multi và điểm vận hành `val_real_multi`. Với profile này, candidate phải cải thiện mAP/F1 hoặc nhầm lớp trên nhóm đa hạt thật, đồng thời không tăng nhầm hai chiều; mAP và F1 của nhóm không giảm quá 0,5 điểm %. Các guard aggregate và dense trước đó vẫn áp dụng. Không quyết định bằng test và không chuyển dữ liệu test qua train. 12 ảnh là mẫu nhỏ; cần validation cảnh video thật độc lập theo phiên quay, không dùng các frame gần nhau ở hai split để chứng minh chất lượng thực tế.

Early stopping theo fitness mặc định Ultralytics, không theo guard nhầm lớp. best.pt vẫn cần qua guard validation sau train; chưa có bằng chứng 50 epochs là tối ưu.

Run mới: `yolo11n_ft_multi_scene600_ep48`. Chưa train ở môi trường local không có CUDA/MPS. Nạp dữ liệu và kiểm thử được thực hiện với Ultralytics 8.4.226; không công bố kết quả cải thiện trước khi có lượt train/validation mới.

## real_mix150 — đề xuất trước, chưa train, đã bỏ làm mặc định

Notebook đã nhận cho thấy gentle_geometry hoàn tất 20 epochs. mAP validation thật tăng 0.887857 → 0.895292, nhưng immature → mature tăng 2/73 → 4/73; mature → immature giảm 14/100 → 11/100. Candidate giữ vai trò thử nghiệm, parent epoch48 vẫn là mốc. Không có bằng chứng chỉ tăng epochs sẽ giải quyết đánh đổi này.

Giả thuyết mới: giảm mức chi phối của ảnh copy-paste trong giai đoạn thích nghi cuối. So với gentle_geometry, **chỉ thay thành phần train**, giữ toàn bộ hyperparameters và parent. Tỷ lệ 150/600 synthetic là lựa chọn thử nghiệm đã công bố trước khi có kết quả, chưa phải tỷ lệ tối ưu đã được xác nhận.

| Thành phần | gentle_geometry trước | real_mix150 mới |
|---|---:|---:|
| Ảnh train thật đơn hạt | 413 | 413 |
| Ảnh train thật đa hạt | 54 | 54 |
| Ảnh train tổng hợp | 600 | 150 |
| Tổng ảnh train | 1067 | 617 |
| Bbox thật | 1067 | 1067 |
| Bbox tổng hợp | 9264 | 2123 |
| Validation thật / synthetic | 115 / 80 | 115 / 80 |
| Test (không dùng tinh chỉnh) | 39 | 39 |

Không loại ảnh khỏi bộ chuẩn, không thay nhãn, không copy ảnh. Helper tạo YAML/TXT bên ngoài dataset, tham chiếu ảnh có sẵn; Ultralytics hỗ trợ TXT đường dẫn ảnh: https://docs.ultralytics.com/datasets/detect/ . 150 synthetic chọn bằng thứ tự SHA256(seed:id), không dùng lỗi hay nhãn validation để chọn. Fingerprint view: `1b2d45c21362e5a1a75391ed117f7b78cf68a05daa4c19554133f727a9ec6b2a`. Danh sách portable và số bbox từng lớp/nguồn: `training_views/real_mix150_seed42/training_view.json`; thông tin này cũng được lưu trong experiment.json và benchmark export.

Giữ 2048 px, batch8, lr0=5e-5, cls=1.0, freeze=0, 20 epochs/patience8, HSV/Albumentations tắt, seed42. Số lượt cập nhật optimizer sẽ ít hơn do ít ảnh; so sánh này cố định epochs/lượt nhìn từng ảnh thật, không cố định tổng bước optimizer. Không thể suy ra nguyên nhân chỉ từ một run/seed. 150 ảnh synthetic vẫn đóng góp 66.55% bbox, nên không mô tả đây là cân bằng bbox.

Guard cũ giữ nguyên, thêm giới hạn giảm tối đa 0.01 mAP50–95 trên val_dense so với parent. Cả parent/candidate đánh giá cùng 80 ảnh synthetic; chúng chỉ là guard phụ, không chứng minh tổng quát hóa sang cảnh đa hạt thật. Không chấp nhận giảm nhầm lớp bằng cách bỏ sót hạt: macro-F1 và mAP thật vẫn bị kiểm soát.

Chạy notebook root hoặc core từ đầu sau khi đồng bộ helper phiên bản 3. Run mới `yolo11n_ft_real_mix150_ep48`; không dùng recovery notebook cho lượt train mới. Chưa train lượt này ở máy local: PyTorch 2.15.0 không có CUDA/MPS. Tập validation chỉ có 73 bbox immature; một lỗi tương ứng 1.37 điểm %. Lặp tinh chỉnh nhiều lần có thể overfit validation; cần giữ test kín đến khi ngừng chọn cấu hình và bổ sung cảnh chụp độc lập để đánh giá sau cùng.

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

| Tham số | continue_control | gentle_geometry (lượt trước) |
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

Mở `notebooks/03_training/full/lotus_yolo_training.ipynb`. Chạy 0A–0C để chuẩn bị môi trường/dataset. Phần 1 chọn REFINEMENT_PROFILE. Parent lấy từ checkpoint local hoặc ZIP benchmark trên `/content/drive/MyDrive/lotus_exports`; đối chiếu SHA256. Nếu thiếu, đặt PARENT_WEIGHTS_OVERRIDE đến file đã tải lên. Không tự dùng yolov11 pretrained COCO thay thế.

Phần 4 warm-start parent, resume=False và optimizer mới. Lưu run riêng ở `runs/detect/yolo11_refinement`, không sửa checkpoint parent. Phần 5/5B đánh giá lại cả parent và candidate trên cùng GPU, cùng 115 ảnh validation thật. Chạy profile đối chứng riêng nếu cần phân biệt lợi ích của việc chỉ tiếp tục train với giảm augmentation.

## Quy tắc chọn công bố trước

mAP@50:95 và macro-F1 không được giảm quá 0,5 điểm phần trăm; hai chiều nhầm immature ↔ mature không tăng; cần có ít nhất một chỉ số tốt hơn để thay parent. Đây là guard kỹ thuật, không phải kiểm định ý nghĩa thống kê. Candidate không đạt sẽ ghi keep_parent trong validation_selection.json.

Test mặc định tắt. Candidate qua guard có thể đánh giá dưới vai trò model được chọn. Nếu guard không đạt hoặc thiếu quyết định, yêu cầu test thủ công vẫn được chạy nhưng ghi rõ diagnostic, không tự promote và không nhập vào headline benchmark của model được chọn. Checkpoint đã fine-tune chưa được huấn luyện ở máy này: local không có CUDA/MPS; không có kết quả cải thiện mới để công bố. Kết quả CPU ở trên chỉ là chẩn đoán parent, không phải kết quả fine-tune.

## Kết quả đã nhận từ runs14

Lượt multi_scene600 đã train ở Colab với **20 epochs/patience8**, best epoch17; chưa sử dụng ngân sách50/12. Đã nhập/checksum đầy đủ; kiểm chứng checkpoint là YOLO11n. Không đạt guard: mAP đa hạt thật 0.854628 → 0.848915; immature → mature đa hạt 1/39 → 2/39. Giữ parent, không thay mô hình phục vụ video. Xem [RUNS14_REVIEW.md](RUNS14_REVIEW.md). Các câu “chưa train local” ở trên mô tả môi trường local; hiện đã nhận được kết quả Colab và checkpoint candidate.

## Kết quả đã nhận từ runs15

Đã nhận checkpoint Colab profile multi_cls_only, ngân sách50/patience12, kết thúc18, best6. Đã nhập136 tệp và xác minh checksum/kiến trúc/view train. mAP đa hạt thật0.855216 nhỉnh hơn parent0.854628 nhưng macro-F1 giảm0.907625 →0.894572 và immature → mature1/39 →2/39; không đạt guard, tiếp tục giữ parent. Xem [RUNS15_REVIEW.md](RUNS15_REVIEW.md). Các mô tả “chưa có kết quả” phía trên là trạng thái trước khi nhận runs15; không phải trạng thái hiện tại.

## Đã nhận kết quả pair_margin_cls

Đã nhận best.pt Colab và hồ sơ export nhanh. Cả sửa warmup và auxiliary loss được áp dụng, nhưng chưa cải thiện guard; giữ parent. mAP multi thật0.854821 gần parent0.854628; F1 multi0.894572 thấp hơn parent0.907625; nhầm immature → mature2/39 so với1/39. Xem [PAIR_MARGIN_RESULT.md](PAIR_MARGIN_RESULT.md). Các ghi chú chưa có kết quả trước đó phản ánh trạng thái lịch sử, hiện đã nhận checkpoint này.
