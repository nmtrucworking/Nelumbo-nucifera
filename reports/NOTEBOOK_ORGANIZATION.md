# Phân tích và tổ chức notebook

## Cơ sở phân nhóm

Đã đọc các cell Markdown/code, cấu hình đường dẫn, dữ liệu đầu vào/đầu ra, guard lịch sử và tham chiếu giữa notebook. Phạm vi gồm 24 notebook nguồn và 5 bản thực thi dưới runs. 20 notebook nguồn thuộc workflow hiện hành hoặc công cụ hỗ trợ; 4 notebook đã có RuntimeError chặn dataset lịch sử. Không đồng nhất trạng thái workflow với việc đã xác minh toàn bộ nội dung khoa học.

## Những điểm cần phân biệt

- `lotus_appearance_training` thực hiện probe ROI và đọc cấu hình, không phải notebook train detector. Đặt trong analysis và giữ tên cũ để bảo toàn truy vết.
- Full/core có phần cấu hình trùng theo chủ đích. Không xóa một bản dựa trên sự giống nhau về tên; kiểm tra hiện có bảo đảm cấu hình YOLO11n tương ứng đồng nhất.
- Construction/compare/paper_figures/core_status_report dùng export cũ đã nghỉ. Đưa vào archive và giữ guard; không dùng số liệu cũ làm bằng chứng cho split chuẩn mới.
- Single-image, batch prediction và video test có mục đích chẩn đoán khác nhau. Pipeline media là điểm vào cho quy trình ảnh/video mới; chưa gộp code các notebook vì khác giao thức đầu vào và đầu ra.
- Các narrative còn số liệu như 102 ảnh test hoặc 104 ảnh validation trong một số notebook. Đây là dấu vết phiên bản cũ, cần tái tính và biên tập trước khi dùng làm kết quả hiện hành. Việc dọn cấu trúc không xác nhận các con số đó.
- Bản thực thi trong runs chứa log/output theo thời điểm; giữ nguyên vị trí và byte để không mất quan hệ với run.

## Thay đổi đã thực hiện

- Di chuyển 24 notebook vào các nhóm ghi trong danh mục, không xóa nội dung/cell/output.
- Cập nhật bootstrap tìm repo qua thư mục cha hoặc LOTUS_ROOT cho 20 notebook ngoài archive, thay giả định chỉ chạy từ root/core_training.
- Sửa sparse checkout Colab sang /notebooks/, đường dẫn notebook được đọc bằng code và liên kết Markdown giữa notebook.
- Cập nhật README, tham chiếu báo cáo liên quan và các test đang mở notebook bằng đường dẫn cũ.
- Giữ dataset, trọng số, scripts nghiệp vụ và runs tại chỗ; không thay giao thức train/validation/test.

## Ánh xạ trước và sau

| Trước | Sau | Số cell | Output nhúng |
|---|---|---:|---:|
| `lotus_bbox_annotation.ipynb` | [`notebooks/01_data/lotus_bbox_annotation.ipynb`](../notebooks/01_data/lotus_bbox_annotation.ipynb) | 19 | 0 |
| `lotus_dataset_stats.ipynb` | [`notebooks/01_data/lotus_dataset_stats.ipynb`](../notebooks/01_data/lotus_dataset_stats.ipynb) | 13 | 8 |
| `lotus_appearance_training.ipynb` | [`notebooks/02_analysis/lotus_appearance_training.ipynb`](../notebooks/02_analysis/lotus_appearance_training.ipynb) | 25 | 24 |
| `lotus_shape_geometry_analysis.ipynb` | [`notebooks/02_analysis/lotus_shape_geometry_analysis.ipynb`](../notebooks/02_analysis/lotus_shape_geometry_analysis.ipynb) | 22 | 19 |
| `lotus_surface_texture_analysis.ipynb` | [`notebooks/02_analysis/lotus_surface_texture_analysis.ipynb`](../notebooks/02_analysis/lotus_surface_texture_analysis.ipynb) | 23 | 21 |
| `lotus_local_morphology_analysis.ipynb` | [`notebooks/02_analysis/lotus_local_morphology_analysis.ipynb`](../notebooks/02_analysis/lotus_local_morphology_analysis.ipynb) | 22 | 22 |
| `lotus_model_explainability.ipynb` | [`notebooks/02_analysis/lotus_model_explainability.ipynb`](../notebooks/02_analysis/lotus_model_explainability.ipynb) | 22 | 11 |
| `lotus_yolo_training.ipynb` | [`notebooks/03_training/full/lotus_yolo_training.ipynb`](../notebooks/03_training/full/lotus_yolo_training.ipynb) | 30 | 0 |
| `lotus_yolov8_training.ipynb` | [`notebooks/03_training/full/lotus_yolov8_training.ipynb`](../notebooks/03_training/full/lotus_yolov8_training.ipynb) | 26 | 0 |
| `lotus_yolo26_training.ipynb` | [`notebooks/03_training/full/lotus_yolo26_training.ipynb`](../notebooks/03_training/full/lotus_yolo26_training.ipynb) | 26 | 0 |
| `lotus_rtdetr_training.ipynb` | [`notebooks/03_training/full/lotus_rtdetr_training.ipynb`](../notebooks/03_training/full/lotus_rtdetr_training.ipynb) | 24 | 0 |
| `core_training/core_yolo11n_training.ipynb` | [`notebooks/03_training/core/core_yolo11n_training.ipynb`](../notebooks/03_training/core/core_yolo11n_training.ipynb) | 25 | 0 |
| `core_training/core_yolov8n_training.ipynb` | [`notebooks/03_training/core/core_yolov8n_training.ipynb`](../notebooks/03_training/core/core_yolov8n_training.ipynb) | 18 | 0 |
| `core_training/core_yolo26x_training.ipynb` | [`notebooks/03_training/core/core_yolo26x_training.ipynb`](../notebooks/03_training/core/core_yolo26x_training.ipynb) | 18 | 0 |
| `core_training/core_rtdetr_x_training.ipynb` | [`notebooks/03_training/core/core_rtdetr_x_training.ipynb`](../notebooks/03_training/core/core_rtdetr_x_training.ipynb) | 18 | 0 |
| `yolo11_recovery.ipynb` | [`notebooks/03_training/recovery/yolo11_recovery.ipynb`](../notebooks/03_training/recovery/yolo11_recovery.ipynb) | 13 | 0 |
| `lotus_media_pipeline.ipynb` | [`notebooks/04_inference/lotus_media_pipeline.ipynb`](../notebooks/04_inference/lotus_media_pipeline.ipynb) | 10 | 6 |
| `lotus_yolo_test_single.ipynb` | [`notebooks/04_inference/lotus_yolo_test_single.ipynb`](../notebooks/04_inference/lotus_yolo_test_single.ipynb) | 13 | 0 |
| `lotus_yolo_predict_test.ipynb` | [`notebooks/04_inference/lotus_yolo_predict_test.ipynb`](../notebooks/04_inference/lotus_yolo_predict_test.ipynb) | 12 | 0 |
| `lotus_yolo_video_test.ipynb` | [`notebooks/04_inference/lotus_yolo_video_test.ipynb`](../notebooks/04_inference/lotus_yolo_video_test.ipynb) | 8 | 0 |
| `lotus_dataset_construction.ipynb` | [`notebooks/archive/lotus_dataset_construction.ipynb`](../notebooks/archive/lotus_dataset_construction.ipynb) | 48 | 26 |
| `lotus_yolo_compare.ipynb` | [`notebooks/archive/lotus_yolo_compare.ipynb`](../notebooks/archive/lotus_yolo_compare.ipynb) | 26 | 5 |
| `lotus_paper_figures.ipynb` | [`notebooks/archive/lotus_paper_figures.ipynb`](../notebooks/archive/lotus_paper_figures.ipynb) | 33 | 1 |
| `core_training/core_status_report.ipynb` | [`notebooks/archive/core_status_report.ipynb`](../notebooks/archive/core_status_report.ipynb) | 12 | 4 |

Manifest máy đọc được: [notebook_inventory.json](notebook_inventory.json), gồm SHA256 trước/sau và SHA256 các bản thực thi giữ nguyên.

## Giới hạn kiểm chứng

Kiểm tra cấu trúc JSON, cú pháp qua IPython cho cell có magic, liên kết notebook, bootstrap ở từng thư mục, cấu hình sparse checkout và bộ unit test của dự án. Không thực thi train, inference toàn bộ, gán nhãn hoặc cell phân tích nặng; chưa kiểm chứng một phiên Colab mới trên remote sau khi push.

## Kết quả kiểm tra sau di chuyển

- 81 unit test của dự án: đạt.
- 24 notebook: JSON hợp lệ, giữ nguyên số cell và số output nhúng.
- 253 code cell: phân tích cú pháp đạt sau chuyển đổi magic bằng IPython.
- 82 liên kết nội bộ trong notebook và tài liệu điều hướng: đích tồn tại.
- 20 bootstrap: tìm đúng repo khi cwd ở thư mục chứa notebook.
- 5 notebook thực thi trong runs: SHA256 giữ nguyên.
- git diff --check: đạt.

Các kiểm tra trên xác nhận cấu trúc và khả năng định vị đường dẫn; không thay cho chạy thực nghiệm hoặc xác minh số liệu khoa học trong output cũ.
