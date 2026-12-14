# Duyệt nhãn hạt sen

Mở lotus_review.html bằng Chrome/Edge sau khi tải về. File chứa toàn bộ ảnh xem, không cần server hoặc Internet.

41 mục từ23 ảnh validation thật:20 lỗi phân lớp/bỏ sót,15 vùng dự đoán chưa khớp (đã gộp vùng trùng giữa hai model với IoU>=0.8),6 mẫu dự đoán đúng để kiểm tra. Đã kiểm chứng hash23 ảnh/nhãn nguồn, dataset không bị sửa. Crop ảnh nguồn, context có bbox xanh đánh số; ảnh xem chỉ thu nhỏ, không tăng sáng/ấm hoặc biến đổi màu.

1. Mở mục Tiêu chí nhãn và ghi cách phân biệt các lớp, nếu đã có căn cứ thực tế.
2. Duyệt crop; mở ảnh đầy đủ khi cần. Nhãn sai thì chọn nhãn đề xuất; thiếu căn cứ chọn Chưa rõ. Vùng chưa khớp có thể do hạt thiếu nhãn, vật lạ, bbox trùng hoặc lệch; không tự kết luận tất cả là FP nền.
3. Ghi chú bbox cần chỉnh; chưa thay tọa độ trực tiếp trong trang này.
4. Bấm Xuất kết quả JSON, gửi lotus_review_decisions.json lại để đối chiếu. Có thể xuất một phần, rồi Nạp JSON để tiếp tục. Dữ liệu trình duyệt là bản tạm; không chỉ dựa vào autosave.

Dự đoán model ẩn mặc định để giảm thiên kiến. Không đưa ảnh test vào vòng duyệt này. Nguồn ảnh hiện là validation; nếu sau này dùng để train phải tạo revision/split mới có hồ sơ, không trộn ngầm vào train. Không coi bộ ảnh đã sửa qua vòng chọn model là test mù mới.
