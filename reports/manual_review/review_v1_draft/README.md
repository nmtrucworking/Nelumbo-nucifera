# Bản nháp annotation sau hai vòng duyệt

Đã tiếp tục theo giả định được nêu trước khi xử lý: “xoá” tác động bbox/vùng đang duyệt, không xóa ảnh. Hai hạt overripe được bổ sung bằng bbox model gợi ý và gắn nhãn geometry_source=model_proposal_unverified; không tuyên bố người duyệt đã vẽ/xác nhận tọa độ.

## Thay đổi

-14 đổi nhãn lớp.
-3 bbox nguồn bỏ khỏi danh sách GT (gồm1 bbox không phải hạt ở vòng1 và2 bbox yêu cầu bỏ ở vòng2).
-2 bbox overripe bổ sung tạm thời.
-Giữ115 ảnh validation thật (103 single,12 multi),248 bbox; không thêm ảnh train hoặc dùng test.
-Ảnh trong thư mục này là symlink tham chiếu nguồn, không sao chép ảnh.
-Dataset chuẩn và checkpoint không đổi. Đây là revision nhãn validation dạng draft, không phải dataset train mới.

## Hai cách chấm để tránh biến vùng chưa rõ thành nền

Chấm strict_no_ignore dùng toàn bộ prediction với GT còn giữ, tương đương matching chuẩn ở conf0.25, NMS0.7, IoU matching0.5. Chấm review_ignore_regions bỏ qua prediction chưa khớp GT còn giữ nhưng trùng vùng người duyệt yêu cầu bỏ (IoU>=0.5). Các prediction khớp GT hợp lệ luôn được ưu tiên giữ. Đánh giá mAP native chưa được chạy vì chưa có xử lý ignore đồng nhất và2 bbox còn provisional. Không dùng số liệu draft để tự promote candidate.

| Model | Protocol | Nhóm | Macro-F1 | Immature → mature | Mature → immature |
|---|---|---|---:|---:|---:|
| parent | strict_no_ignore | val | 94.59% | 4/84 | 3/85 |
| parent | strict_no_ignore | val_real_multi | 94.42% | 2/44 | 1/46 |
| parent | review_ignore_regions | val | 95.31% | 4/84 | 3/85 |
| parent | review_ignore_regions | val_real_multi | 95.77% | 2/44 | 1/46 |
| candidate | strict_no_ignore | val | 94.35% | 4/84 | 3/85 |
| candidate | strict_no_ignore | val_real_multi | 93.90% | 2/44 | 1/46 |
| candidate | review_ignore_regions | val | 95.29% | 4/84 | 3/85 |
| candidate | review_ignore_regions | val_real_multi | 95.47% | 2/44 | 1/46 |

## Diễn giải

Điểm cao hơn benchmark cũ là do ground truth/protocol đã thay đổi, không phải mô hình được train thêm. So sánh hợp lệ là parent với candidate trên cùng revision/protocol. Parent vẫn có macro-F1 cao hơn candidate; không có lý do thay checkpoint hiện hành từ kết quả này. Việc sửa nhãn làm giảm mạnh lỗi mature → immature cho thấy annotation đóng góp vào lỗi đánh giá trước đây, nhưng không chứng minh dataset train đã được làm sạch hoặc video thực tế sẽ tốt hơn.

Chẩn đoán trên115 ảnh dùng prediction cache đã lưu từ đợt duyệt với cùng checkpoint SHA/conf/IoU;92 ảnh không sửa dùng per-image CSV cũ,23 ảnh trong vòng duyệt được match lại. Có kiểm chứng suy luận CPU2048 mới cho cảparent/candidate trên12 ảnh đa hạt thật, lưu parent_fresh_cpu.csv và candidate_fresh_cpu.csv; không chạy lại train và không đọc test.

Các file JSON gốc của người duyệt, correction plan và revision fingerprint được giữ để truy vết. Chưa cập nhật notebook train sang bản nháp này. Bước tiếp theo phù hợp là rà soát nhãn train theo tiêu chí thống nhất; không tự chuyển các ảnh validation vừa duyệt qua train.
