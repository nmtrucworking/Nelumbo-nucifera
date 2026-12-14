# Danh mục notebook

24 notebook nguồn được nhóm theo giai đoạn. 5 notebook đã thực thi trong `runs/` là hồ sơ thí nghiệm và giữ nguyên tại chỗ. Tên file được giữ để tra cứu lịch sử; đường dẫn mới là điểm vào chính thức.

| Thư mục | Số notebook | Vai trò |
|---|---:|---|
| `01_data/` | 2 | Gán nhãn, kiểm kê nguồn |
| `02_analysis/` | 5 | Phân tích đặc trưng và giải thích mô hình |
| `03_training/full/` | 4 | Huấn luyện và báo cáo đầy đủ |
| `03_training/core/` | 4 | Huấn luyện rút gọn |
| `03_training/recovery/` | 1 | Cứu checkpoint từ runtime |
| `04_inference/` | 4 | Pipeline ảnh/video và chẩn đoán |
| `archive/` | 4 | Lịch sử đã chặn thực thi |

Bắt đầu bằng [pipeline ảnh/video](04_inference/lotus_media_pipeline.ipynb) để kiểm thử đầu vào mới; dùng [YOLO11n đầy đủ](03_training/full/lotus_yolo_training.ipynb) hoặc [bản core](03_training/core/core_yolo11n_training.ipynb) cho fine-tune. Hai bản phục vụ mức độ trình bày khác nhau, không phải hai thực nghiệm độc lập.

Kernel local cần dùng môi trường `.venv` của repo. Notebook tự tìm thư mục gốc bằng `scripts/lotus_complete_dataset.py` qua các thư mục cha; có thể đặt `LOTUS_ROOT` nếu kernel khởi động bên ngoài checkout. Colab vẫn chạy 0A → 0B → 0C, sparse checkout lấy `/notebooks/`. Đường dẫn dataset, reports và runs tiếp tục tính từ gốc repo.

Output đã nhúng được giữ để truy vết, không chứng minh code hiện tại đã được chạy lại. Không chạy hàng loạt notebook bằng Run All: một số cell có thể train, export hoặc ghi nhãn.

| Notebook | Vai trò |
|---|---|
| [lotus_bbox_annotation.ipynb](01_data/lotus_bbox_annotation.ipynb) | Gán nhãn bbox và duyệt JSON nguồn; export mới cần chia nhóm độc lập. |
| [lotus_dataset_stats.ipynb](01_data/lotus_dataset_stats.ipynb) | Kiểm kê ảnh/JSON nguồn; không thay thống kê split của dataset chuẩn. |
| [lotus_appearance_training.ipynb](02_analysis/lotus_appearance_training.ipynb) | Khảo sát màu/texture/shape và đọc cấu hình train; tên training dễ gây nhầm, thực chất là phân tích ROI. |
| [lotus_shape_geometry_analysis.ipynb](02_analysis/lotus_shape_geometry_analysis.ipynb) | Probe hình học toàn cục; cần duyệt mask và giới hạn theo split. |
| [lotus_surface_texture_analysis.ipynb](02_analysis/lotus_surface_texture_analysis.ipynb) | Probe đặc trưng bề mặt; phân biệt tín hiệu texture và ánh sáng. |
| [lotus_local_morphology_analysis.ipynb](02_analysis/lotus_local_morphology_analysis.ipynb) | Probe hình thái hai đầu hạt; landmark và mask cần duyệt độc lập. |
| [lotus_model_explainability.ipynb](02_analysis/lotus_model_explainability.ipynb) | Chẩn đoán detector và giải thích trên mẫu có checkpoint; không chứng minh quan hệ nhân quả. |
| [lotus_yolo_training.ipynb](03_training/full/lotus_yolo_training.ipynb) | YOLO11n đầy đủ: pair-margin, validation parent/candidate, test có điều kiện và export. |
| [lotus_yolov8_training.ipynb](03_training/full/lotus_yolov8_training.ipynb) | YOLOv8n đầy đủ: baseline CNN, train và báo cáo. |
| [lotus_yolo26_training.ipynb](03_training/full/lotus_yolo26_training.ipynb) | YOLO26x đầy đủ: ứng viên lớn, train và báo cáo. |
| [lotus_rtdetr_training.ipynb](03_training/full/lotus_rtdetr_training.ipynb) | RT-DETR-X đầy đủ: đối chứng detector Transformer. |
| [core_yolo11n_training.ipynb](03_training/core/core_yolo11n_training.ipynb) | YOLO11n rút gọn; giữ cấu hình fine-tune tương ứng bản đầy đủ. |
| [core_yolov8n_training.ipynb](03_training/core/core_yolov8n_training.ipynb) | YOLOv8n rút gọn để chạy thí nghiệm. |
| [core_yolo26x_training.ipynb](03_training/core/core_yolo26x_training.ipynb) | YOLO26x rút gọn để chạy thí nghiệm. |
| [core_rtdetr_x_training.ipynb](03_training/core/core_rtdetr_x_training.ipynb) | RT-DETR-X rút gọn để chạy thí nghiệm. |
| [yolo11_recovery.ipynb](03_training/recovery/yolo11_recovery.ipynb) | Khôi phục/export checkpoint từ runtime; không phải điểm vào train mặc định. |
| [lotus_media_pipeline.ipynb](04_inference/lotus_media_pipeline.ipynb) | Điểm vào pipeline ảnh/video mới: chọn frame, inference, tracking và tổng hợp kết quả. |
| [lotus_yolo_test_single.ipynb](04_inference/lotus_yolo_test_single.ipynb) | Kiểm tra một ảnh, phục vụ chẩn đoán tương tác. |
| [lotus_yolo_predict_test.ipynb](04_inference/lotus_yolo_predict_test.ipynb) | Dự đoán theo lô trên ảnh test; không mặc nhiên là đánh giá có ground truth. |
| [lotus_yolo_video_test.ipynb](04_inference/lotus_yolo_video_test.ipynb) | Kiểm thử video và so độ phân giải; cấu hình checkpoint cần chọn tường minh. |
| [lotus_dataset_construction.ipynb](archive/lotus_dataset_construction.ipynb) | Lịch sử xây dựng dataset v3/v6 đã loại bỏ; giữ lệnh chặn thực thi. |
| [lotus_yolo_compare.ipynb](archive/lotus_yolo_compare.ipynb) | So sánh checkpoint trên benchmark lịch sử; giữ lệnh chặn thực thi. |
| [lotus_paper_figures.ipynb](archive/lotus_paper_figures.ipynb) | Hình minh họa/báo cáo dùng dataset cũ; giữ lệnh chặn thực thi. |
| [core_status_report.ipynb](archive/core_status_report.ipynb) | Tổng kết thực nghiệm v3/v6; giữ lệnh chặn thực thi. |

Chi tiết thay đổi và hạn chế: [báo cáo cấu trúc](../reports/NOTEBOOK_ORGANIZATION.md).
