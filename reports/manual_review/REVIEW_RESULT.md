# Kết quả duyệt thủ công vòng1

Đã nhận đủ41/41 quyết định, schema/fingerprint/2 checkpoint SHA256 đúng với đợt duyệt. Bản kết quả gốc được giữ tại lotus_review_decisions.json. Không có tiêu chí lớp toàn cục trong label_policy (đang trống); không tự suy rộng nhãn sang ảnh train khác.

-11 lựa chọn giữ,25 lựa chọn đổi nhãn,4 không phải hạt,1 chưa rõ.
-Bản sửa tách biệt:14 đổi lớp và1 bỏ bbox, trên13 file nhãn.
-7 trường hợp còn chờ:4 vùng cần bbox thủ công,2 chưa đủ nhãn/quyết định,1 mâu thuẫn cùng hạt.

Không ghi vào dataset chuẩn, không xóa ảnh, không đưa validation vào train. Các file ở corrections/labels là overlay chưa phát hành dataset mới. Tất cả tọa độ bbox được giữ nguyên khi chỉ đổi lớp; chỉ1 bbox bị bỏ theo quyết định not_seed. Manifest giữ nhãn cũ, index cũ và ID quyết định để truy vết; không dùng index sau khi xóa dòng làm tham chiếu nguồn.

## Xử lý vùng dự đoán chưa khớp

Không thêm bbox model vào dataset một cách tự động. Với vùng dự đoán trùng bbox hiện có IoU>=0.8, ánh xạ vào annotation hiện có để tránh tạo bbox trùng. Một quyết định ở vùng dự đoán trùng xác nhận đổi lớp của bbox hiện có (14 thay đổi tổng cộng, thay vì chỉ13 ở thẻ GT). Các vùng không trùng đủ cao được giữ chờ xác nhận tọa độ; không kết luận thiếu annotation chỉ từ dự đoán model.

Mâu thuẫn: ảnh2a76a2c626ad13c19b5f, bbox nguồn index4 (hiển thị số5) được giữimmature; vùng dự đoán trùng IoU0.9526 lại được chọnmature. Không chọn thay người duyệt.

Ghi chú “có thể xoá” được giữ như đề xuất, không thực thi xóa. Không loại bỏ ảnh chỉ vì ánh sáng khó để làm điểm validation tăng. Mục chưa rõ có thể cần bằng chứng độ chín hoặc chụp lại. Rà soát này cho thấy annotation là một yếu tố có thật trong lỗi đánh giá; chưa đủ để kết luận toàn bộ lỗi thuộc dataset hoặc sửa xong chắc chắn cải thiện video.

## Vòng bổ sung

Mở lotus_review_followup.html:8 thẻ/6 ảnh tương ứng7 trường hợp (mâu thuẫn cùng hạt có2 thẻ). Mở ảnh đầy đủ, bấm2 góc để vẽ bbox nếu cần; chọn nhãn và kết luận. Xuất lotus_review_followup.json. Không cần duyệt lại toàn bộ41 mục.

Sau khi giải quyết các mục còn chờ, cần tạo annotation revision/fingerprint mới và đánh giá lại parent/candidate cùng revision. Không so điểm nhãn cũ và nhãn sửa như cùng một benchmark, không tự tái chọn model theo điểm tăng do sửa annotation. Các ảnh sửa vẫn thuộc validation, không tự chuyển train.

## Bảng thay đổi đã rõ

| Ảnh | Index bbox nguồn (0-based) | Nhãn cũ | Thay đổi |
|---|---:|---|---|
| cd799b9fdeceaf2d2c6a | 0 | mature | immature |
| ba64cc562c7e191eedfc | 0 | mature | immature |
| 4d895ee490b69bb3d793 | 0 | mature | immature |
| b2d0d15bb2ff6faa4ffd | 0 | mature | immature |
| 94b8de89dde75b72cfd7 | 0 | mature | immature |
| 46f5cfb3854e799e08c7 | 0 | mature | immature |
| e4874e75603667a4c541 | 4 | mature | immature |
| 418bd1a18e75dfeeb6e6 | 6 | mature | immature |
| ba09365ff606d2cf8368 | 12 | mature | Bỏ bbox: không phải hạt |
| 823b3c5d1d69572befe2 | 8 | mature | immature |
| 823b3c5d1d69572befe2 | 3 | mature | immature |
| e4874e75603667a4c541 | 10 | mature | immature |
| 37ed254fa6ab25cb7edb | 1 | mature | immature |
| cf20872b6b9b9e008fb8 | 0 | mature | immature |
| a396b0060d0554c79a7d | 0 | mature | overripe |
