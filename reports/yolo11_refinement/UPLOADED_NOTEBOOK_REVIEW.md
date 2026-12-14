# Kiểm tra yolo11.ipynb người dùng gửi

Nguồn: yolo11.ipynb đính kèm, Library ID libfile_a660d8c110488191853169efde941fa6. Chỉ phân tích nội dung/log; chưa nhận weights/results.csv của run mới.

Train đã hoàn tất 20/20 epochs, khoảng 0,163 giờ. Log ghi best.pt và last.pt tại `/content/lotus_colorpreserve/runs/detect/yolo11_refinement/yolo11n_ft_gentle_geometry_ep48-2/weights/`. Cell train không có error. Cell validation và chọn model đã chạy xong. AssertionError chỉ xuất hiện ở cell test; cell benchmark export và video phía sau chưa chạy.

| Validation thật, 115 ảnh | Parent epoch48 | Fine-tune candidate |
|---|---:|---:|
| mAP@50:95 | 88,7857% | 89,5292% |
| Immature → mature | 2/73 | 4/73 |
| Mature → immature | 14/100 | 11/100 |
| Precision vận hành | 88,4615% | 88,4615% |
| Recall vận hành | 92,3695% | 92,3695% |

Guard map_preserved, macro_f1_preserved và mature_to_immature_not_worse đạt; immature_to_mature_not_worse không đạt. Vì thế keep_parent là quyết định đúng theo guard công bố, không phải lỗi train hoặc mất dữ liệu. Đây là trade-off trên validation nhỏ, không chứng minh candidate kém mọi mặt.

Đã sửa notebook root/core: khôi phục quyết định từ JSON khi mất biến kernel; có thể test candidate để chẩn đoán mà không tự promote; lưu test_evaluation_context.json và tách diagnostic test khỏi headline benchmark của model được chọn. 16 tests đã đạt sau sửa.

Bản yolo11_recovery.ipynb dựa trên notebook đính kèm, bỏ output nặng, trỏ đúng run -2 và tắt train/test/video. Dùng trên runtime vẫn còn checkpoint; không thể khôi phục weights từ text log nếu runtime đã bị xóa trước khi backup.

Khôi phục ngay trên notebook đang mở: đặt RUN_TRAIN=False, RUN_TEST=False, RUN_VIDEO=False, FINAL_MODEL_SELECTED=False rồi chạy thẳng cell xuất benchmark/Drive (phần 8). Không chạy lại phần huấn luyện hoặc reset runtime trước khi lưu weights.
