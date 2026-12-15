# Pipeline ảnh/video cho đồ án

Parent YOLO11n epoch48 được giữ làm mốc; không train hoặc tự promote candidate. Không thay ảnh/nhãn dataset.

```mermaid
flowchart TD
 A[Ảnh] --> P[Letterbox giữ màu]
 V[Video] --> S[Lấy mẫu frame theo FPS nguồn]
 S --> P
 P --> D[YOLO11n parent]
 D --> I[Bbox và kết quả ảnh]
 D --> T[ByteTrack và voting theo track]
 T --> O[Video và JSONL/CSV]
```

## Tham số có thể can thiệp

| Tham số | Mặc định | Ý nghĩa |
|---|---:|---|
| sample_fps |5|Mức lấy mẫu mong muốn;stride nguyên nên FPS thực được ghi riêng|
| input size |2048|Letterbox đúng tỷ lệ; không tăng sáng/ấm hoặc WB|
| confidence /NMS IoU |0.25 /0.7|Cố định trong pilot, không chọn theo test cuối|
| vote_window_seconds |3.0|Quy đổi sang số observation theo FPS lấy mẫu thực|
| min_track_frames |3|Số lần quan sát tối thiểu|
| min_track_seconds |0.4|Thời gian xuất hiện tối thiểu theo frame nguồn|
| min_vote_share |0.65|Tỷ trọng tổng confidence của nhãn thắng; không phải xác suất đã hiệu chuẩn|
| track_buffer_seconds |1.0|Quy đổi thời gian giữ track mất dấu sang số frame được xử lý|

Voting dùng confidence_sum trong cửa sổ trượt, không làm đổi các prediction gốc đã ghi. Track thiếu bằng chứng có decision=unconfirmed và không vào confirmed_counts. Video overlay vẫn vẽ nhãn tạm (viền mỏng nếu chưa confirmed); phải đọc trạng thái accepted trong JSONL, không xem mọi bbox overlay là kết quả cuối. Dòng raw_class là nhãn của detection đã gắn track trước voting, không phải toàn bộ đầu ra của một lượt detector-only riêng.

## Lịch sử dữ liệu

Trước pilot:621 ảnh thuộc nguồn dataset chuẩn;13 ảnh có dấu vết lịch sử qua tên;5 ảnh có tên tương ứng video đã chạy;9/9 video khớp hash lịch sử. Chỉ3 ảnh temp/test-01_14.jpg, test-01_16.jpg, test-01_17.jpg chưa tìm thấy lịch sử dùng trong các log được quét. Điều này không chứng minh độc lập theo phiên quay/nhóm hạt và không loại trừ ảnh gần trùng. Đã chạy3 ảnh bằng parent: tổng detection lần lượt11,9,10; chưa có GT độc lập nên không có accuracy. Sau pilot, cả3 đã có lịch sử hash, không còn là dữ liệu chưa test. Inventory trước/sau ở reports/pipeline_media_inventory_before_pilot.json và reports/pipeline_media_inventory.json.

## Pilot lấy mẫu

Video test-01_01.mp4 đã được sử dụng trước. Cùng6 giây đầu, cùng checkpoint/input2048, cùng các thời gian hậu xử lý; chạy CPU Apple M5. Đây là xử lý offline, chưa chứng minh realtime trên thiết bị đích. Throughput tính cả cold start/IO, clip ngắn không phải benchmark phần cứng chuẩn. Tần suất lấy mẫu nguồn khác tốc độ xử lý.

| FPS mục tiêu | FPS lấy mẫu thực | Frames | Voting observations | Raw đổi nhãn | Sau voting | Track xác nhận |
|---:|---:|---:|---:|---:|---:|---:|
|2|2.00|12|6|109|56|75|
|5|4.99|30|15|89|44|86|
|10|9.98|60|30|154|42|80|

Ít đổi nhãn không chứng minh đúng lớp: mô hình có thể sai ổn định. Tổng track xác nhận không phải GT số hạt, có thể trùng khi mất ID/re-entry. Do số observation khác nhau, dùng thêm raw_switch_rate/stable_switch_rate trong sampling_comparison.csv để diễn giải; không chỉ so raw count giữa cácFPS. Không tự chọn FPS tốt nhất khi chưa có GT video.

## Chạy lại

Mở `notebooks/04_inference/lotus_media_pipeline.ipynb`, đồng bộ code mới rồi cấu hình INPUTS. RUN_PIPELINE mặc địnhFalse; bật khi đã chốt đầu vào. Có RUN_SAMPLING_COMPARISON để chạy2/5/10FPS trên cùng đoạn nguồn. Colab lấy parent từ repo hoặc ZIP Drive đúng SHA.

CLI từ root:

```bash
.venv/bin/python -m scripts.lotus_media_pipeline --inputs dataset/mp4/test-01_01.mp4 --sample-fps 5 --duration 6 --device cpu
```

Thêm --vote-window-seconds, --min-vote-share, --min-track-seconds, --min-track-frames và --track-buffer-seconds để thử hậu xử lý có kiểm soát. Giữ protocol.json và SHA inputs/checkpoint cho từng lượt. Output nonempty bị từ chối để tránh ghi đè run.

## Đầu ra và giới hạn đánh giá

protocol.json; ảnh prediction.jpg và detections.json; video overlay; frame_counts.jsonl có frame/timestamp/nhãn trước-sau/accepted/trackID; tracks_summary.json; metadata.json; summary.csv. Các kết quả hiện nằm trong runs/pipeline/pilot_parent_5fps và runs/pipeline/sampling_time_window_{2,5,10}fps. Các lượt sampling_pilot_* cũ dùng cửa sổ15 observations cố định, không dùng làm bảng so sánh chính vì độ dài cửa sổ thời gian khác nhau.

Bước tiếp: gán GT cho một tập video phát triển theo thời gian/track, tách riêng các phiên quay mới làm test cuối. Khóa FPS/voting/threshold trước test cuối. Đánh giá detection/classification, độ đúng số đếm, đổi ID, độ trễ và coverage unconfirmed; báo cáo trước/sau pipeline cùng dữ liệu. Nếu chưa có GT, chỉ báo cáo số dự đoán, độ ổn định và tốc độ.

Nguồn kỹ thuật: Ultralytics8.4.226 đang cài đặt; https://docs.ultralytics.com/modes/track/ .

Overlay gọn: imm/mat/ove là3 lớp, v là vote share (không phải xác suất lớp), ? là chưa đủ bằng chứng. Raw confidence nằm trong JSONL; không hiển thị cạnh nhãn ổn định như thể confidence của nhãn đó. Preview/video pilot được render lại từ log với nhãn gọn và tắt trails; detection/tracking/voting không chạy lại hoặc thay đổi. Timestamp nguồn dùng frame index/declaredFPS (xấp xỉ CFR); chưa đọc PTS riêng cho video VFR.

Cửa sổ voting được quy đổi sang N observation theo FPS mẫu, không phải cắt tuyệt đối theo timestamp; khi track bị mất detection, các observation có thể trải trên thời gian dài hơn. Các tham số hậu xử lý này mới là cấu hình pilot, chưa tối ưu hoặc xác nhận trên video GT.

## Web App & Dashboard thống kê lô hạt

Giao diện web tự chủ (`scripts/lotus_web_app.py` + `scripts/lotus_web_ui.html`) chạy trực tiếp trên nền Python chuẩn trong `.venv`, không cài thêm phụ thuộc ngoài, dùng đúng checkpoint parent `YOLO11n` epoch 48 đã đối chiếu SHA256:

```bash
./lotus_app.command
# hoặc tùy chọn cổng / không tự mở trình duyệt:
.venv/bin/python -m scripts.lotus_web_app --host 127.0.0.1 --port 8765
```

- **Đầu vào lô hạt**: Kéo thả nhiều ảnh/video trong một lô hoặc chọn nhanh dữ liệu mẫu từ `dataset/`. Tệp tải lên được cô lập trong `runs/pipeline/<run_id>/_inputs/`, không sửa `dataset/` hay bộ dataset chuẩn.
- **Chế độ đếm Video**: Hỗ trợ cả `unique_track` (toàn khung) và `counting_line` (vẽ trực tiếp vạch đếm băng chuyền trên khung hình đầu tiên của video), kèm tùy chỉnh `sample_fps`, `conf`, `nms_iou`, cân bằng trắng và các ngưỡng temporal voting.
- **Dashboard & Lịch sử**: Thống kê tổng số hạt và tỷ lệ 3 lớp (`immature` hạt tươi, `mature` hạt già, `overripe` hạt đen) toàn lô và từng tệp, biểu đồ diễn biến theo thời gian có tua video trực tiếp, bảng kiểm toán từng track/bbox, duyệt lại toàn bộ lịch sử trong `runs/pipeline/` (tự chuyển mã cache H.264 `avc1` cho các video `mp4v` cũ để phát trên trình duyệt) và xuất CSV/JSON/ZIP.
