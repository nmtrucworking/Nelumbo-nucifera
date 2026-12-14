# Nhập run từ Downloads — 14/12/2026

Đã kiểm tra 27 nguồn (ZIP và thư mục giải nén), nhập các tệp còn thiếu và giữ riêng các snapshot khác nội dung. 1.464 tệp đích duy nhất đã được đối chiếu SHA256 với nguồn. 79 tệp nhập trùng đã được gỡ; không ghi đè run cũ.

## Các run v7 mới trong repo

| Run | Epoch trong results.csv | Policy trong experiment.json | Checkpoint |
|---|---:|---|---|
| `yolo11n_lotus_appearance_v7_chroma_crop2048-2` | 80 | `dense_cut_paste_appearance_chroma_v1` | `weights/best.pt` |
| `yolo26x_lotus_appearance_v7_chroma_v2_crop2048` | 45 | `dense_cut_paste_appearance_chroma_v2` | `weights/best.pt` |
| `yolo26x_lotus_appearance_v7_chroma_v3_crop2048` | 47 | `dense_cut_paste_appearance_chroma_v2` | `weights/best.pt` |

Bản YOLO26x chroma_v3 chính lấy từ gói export `20261214_082432`; bản `082017` được giữ tại `runs/imports/snapshots/`. Các phần đánh giá khác nội dung được bảo toàn cùng gói snapshot, không trộn các tệp xung đột vào kết quả cũ. Các gói báo cáo riêng nằm tại `runs/imports/reports/`. Run Colab cũ còn thiếu `yolo26x_lotus_accuracy_v3_crop2048-7` được nhập vào `runs/detect/v3_appearance/`.

Tên run không đủ để xác định phiên bản dữ liệu: chroma_v3 dùng policy `dense_cut_paste_appearance_chroma_v2`. Hồ sơ `experiment.json` và fingerprint mới là thông tin đối chiếu. Việc có checkpoint v7 không có nghĩa export dataset v7 đã được tải về máy.

## Trạng thái chuyển nguồn

Đã sao chép và kiểm chứng dữ liệu trong repo. Chưa xóa được 27 nguồn ở Downloads: thao tác unlink thử trên một ZIP đã được xác minh trả về `PermissionError: Operation not permitted`. Vì thế đây chưa phải thao tác move hoàn tất; các bản gốc vẫn còn nguyên.

Chi tiết nguồn → tệp đích, SHA256, các xung đột và vị trí bản cũ nằm trong `reports/downloaded_runs_import.json`. Các tệp trọng số được giữ nguyên, không nạp thực thi hoặc huấn luyện lại.

## Runs 14 — YOLO11n multi_scene600

Đã nhập 132 tệp / 33.947.159 bytes vào `runs/detect/yolo11_refinement/`, kiểm chứng SHA256; giữ nguyên nguồn Downloads. Checkpoint thực tế YOLO11n (không phải YOLOv8), 20/20 epochs, best epoch17; cấu hình 50/12 local chưa được dùng. View train804 ảnh khớp fingerprint; quyết định keep_parent vì mAP đa hạt thật giảm và nhầm immature → mature tăng. Test được gắn diagnostic, không promote. Chi tiết: [RUNS14_REVIEW.md](yolo11_refinement/RUNS14_REVIEW.md), [manifest nhập](runs14_import.json).

## Runs15 — YOLO11n multi_cls_only

Đã nhập136 tệp/59.289.467 bytes, kiểm chứng SHA256 và giữ nguồn Downloads. Mô hình thực tế YOLO11n; cấu hình50/12, hoàn tất18 epochs, best6. View804 ảnh khớp local;64.297 tham số classification trainable. Candidate không đạt guard vì F1 giảm và nhầm immature → mature tăng; giữ parent. [Báo cáo](yolo11_refinement/RUNS15_REVIEW.md), [manifest](runs15_import.json).

## Pair-margin checkpoint

Đã nhập11 tệp/6.359.749 bytes từ `yolo11n_ft_pair_margin_cls_ep48_e50_checkpoint` vào run YOLO11n tương ứng; SHA256 đã đối chiếu, giữ nguồn. Best epoch6, train18/50, keep_parent. [Báo cáo](yolo11_refinement/PAIR_MARGIN_RESULT.md), [manifest](yolo11_refinement/pair_margin_import.json).
