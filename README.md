# Nhận dạng và Phân loại Độ chín Hạt sen (*Nelumbo nucifera*)

Dự án phục vụ đề tài học phần **Nhận dạng đối tượng (Object Detection)**, tập trung xây dựng bộ dữ liệu và mô hình phát hiện, định vị và phân loại độ chín sinh lý của hạt sen nguyên vỏ (*Nelumbo nucifera* Gaertn.) qua ảnh chụp.

---

## 1. Giới thiệu bài toán

Trong thu hoạch và chế biến nông sản, độ chín của hạt sen quyết định trực tiếp đến chất lượng cảm quan, thành phần dinh dưỡng và mục đích thương mại (ăn tươi, chế biến thực phẩm hay bảo quản khô/dược liệu). Dự án giải quyết bài toán **Object Detection**: xác định vị trí từng hạt sen trong khung hình (một ảnh có thể chứa một hoặc nhiều hạt) và phân loại chúng vào **3 giai đoạn độ chín khoa học** dựa trên sự biến đổi hình thái và màu sắc vỏ quả ngoài (*pericarp*).

---

## 2. Hệ thống phân lớp khoa học (Class Taxonomy)

Quá trình phát triển và chín của hạt sen sau thụ phấn (*Days After Pollination — DAP*) được chia thành 3 nhãn lớp chuẩn hóa phục vụ gán nhãn và huấn luyện mô hình:

| Class ID | Nhãn khoa học (Class Label) | Giai đoạn sinh lý (*Botanical Stage*) | Tên gọi thực tế | Đặc điểm nhận dạng ngoại quan & sinh lý |
| :---: | :--- | :--- | :--- | :--- |
| `0` | **`immature`** | *Green-ripe / Immature Stage* (~12–15 DAP) | **Sen lụa** | Hạt sen tươi; vỏ quả ngoài (*pericarp*) màu xanh lục sáng, mềm; hàm lượng ẩm và đường hòa tan cao. |
| `1` | **`mature`** | *Physiological Maturity / Transitional Stage* (~18–24 DAP) | **Sen già** | Hạt đạt độ chín sinh lý; vỏ quả chuyển màu từ xanh sẫm sang nâu sậm / chớm đen; tích lũy tinh bột đạt cực đại, độ ẩm giảm. |
| `2` | **`overripe`** | *Post-maturity / Desiccated Lignified Stage* (>25 DAP) | **Sen đen** | Hạt chín khô hoàn toàn (già hẳn); mất nước sinh lý, vỏ quả hóa gỗ (*lignified*) cứng và chuyển sang màu đen tuyền hoàn toàn. |

Ví dụ cấu hình nhãn cho chuẩn Ultralytics YOLO (`data.yaml`):

```yaml
nc: 3
names:
  0: immature   # Sen lụa (chín xanh, tươi)
  1: mature     # Sen già (chín sinh lý, vỏ chuyển sậm/đen)
  2: overripe   # Sen đen (chín khô hóa gỗ, đen hoàn toàn)
```

---

## 3. Thống kê bộ dữ liệu (Dataset)

Bộ dữ liệu đã được chuyển đổi từ ảnh gốc `.heic` sang định dạng chuẩn `.jpg` (độ phân giải `4032×3024`, tổng dung lượng ~1.3 GB), chụp hạt sen nguyên vỏ trên nền sáng phẳng và phân thư mục sơ bộ theo lớp:

| Thư mục / Vị trí | Nhãn tương ứng | Quy ước tên file | Số lượng file | Ghi chú hiện trạng |
| :--- | :--- | :--- | :---: | :--- |
| `dataset/immature/` | Sen lụa (`immature`) | `immature_0001.jpg` – `immature_0211.jpg` | 211 | Đã chuẩn hóa tên & định dạng `.jpg` |
| `dataset/mature/` | Sen già (`mature`) | `mature_0001.jpg` – `mature_0336.jpg` | 336 | Có 99 cặp ảnh trùng nội dung (237 ảnh duy nhất), chưa xóa |
| `dataset/overripe/` | Sen đen (`overripe`) | `overripe_0001.jpg` – `overripe_0122.jpg` | 122 | Đã chuẩn hóa tên & định dạng `.jpg` |
| `dataset/IMG_4131..4134.jpg` | *Chưa phân loại* | `IMG_4131.jpg` – `IMG_4134.jpg` | 4 | Ảnh lẻ ở thư mục gốc chờ kiểm tra & phân lớp |
| **Tổng cộng** | | | **673** | **574 ảnh duy nhất** |

> **Lưu ý về Git:** Để tránh đẩy ~1.3 GB dữ liệu ảnh nhị phân vào lịch sử Git, `.gitignore` được cấu hình bỏ qua toàn bộ file ảnh trong `dataset/` nhưng vẫn giữ nguyên cấu trúc thư mục thông qua các file `.gitkeep`.

---

## 4. Cấu trúc thư mục dự án

```text
lotus/
├── dataset/
│   ├── immature/        # Ảnh lớp sen lụa (immature_0001.jpg .. immature_0211.jpg)
│   │   └── .gitkeep
│   ├── mature/          # Ảnh lớp sen già (mature_0001.jpg .. mature_0336.jpg)
│   │   └── .gitkeep
│   ├── overripe/        # Ảnh lớp sen đen (overripe_0001.jpg .. overripe_0122.jpg)
│   │   └── .gitkeep
│   └── IMG_413*.jpg     # 4 ảnh lẻ chưa phân loại
├── .gitignore           # Cấu hình loại trừ ảnh dataset, cache Python & trọng số mô hình
├── requirements.txt     # Danh sách các thư viện Python phụ thuộc
└── README.md            # Tài liệu mô tả dự án
```

---

## 5. Lộ trình triển khai tiếp theo

1. **Làm sạch & tiền xử lý dữ liệu:**
   - Rà soát, phân loại 4 ảnh lẻ ở gốc `dataset/` và loại bỏ 99 bản sao trùng lặp trong `dataset/mature/` trước khi chia tập train/val/test (tránh rò rỉ dữ liệu *data leakage*).
2. **Gán nhãn đối tượng (Object Annotation):**
   - Khoanh vùng Bounding Box từng hạt sen trong ảnh (sử dụng Roboflow / CVAT / Label Studio) theo 3 nhãn `immature`, `mature`, `overripe` (lưu ý các ảnh có nhiều hạt thuộc nhiều độ chín khác nhau trong cùng một khung hình).
3. **Huấn luyện & Đánh giá mô hình:**
   - Chia dữ liệu theo tỷ lệ chuẩn (ví dụ `70% train / 20% val / 10% test`).
   - Huấn luyện các kiến trúc Object Detection (như họ YOLO) và đánh giá qua các chỉ số `Precision`, `Recall`, `mAP@0.5` và `mAP@0.5:0.95`.

## 6. Huấn luyện YOLO từ nhãn đã duyệt

Mở **`lotus_yolo_training.ipynb`** tại repo root và chọn kernel `.venv`. Notebook chứa toàn bộ code độc lập; không cần chạy file `.py`.

1. Chạy các cell cấu hình, chuẩn bị dữ liệu và kiểm tra bbox. Bộ chia sẵn được tái sử dụng; đổi `DATA_DIR` nếu cần tạo phiên bản mới sau khi cập nhật nhãn.
2. Đặt `RUN_TRAIN=True` rồi chạy cell huấn luyện YOLO11n pretrained. Cấu hình mặc định `instance_color_v4` dùng tối đa 100 epochs, ảnh 960 px, batch 4, tự chọn CUDA/MPS/CPU. Các cờ train/test/predict mặc định tắt.
3. Xem loss và validation mAP theo epoch.
4. Sau khi chốt mô hình, bật `RUN_TEST=True` để đánh giá Precision, Recall, mAP@0.5 và mAP@0.5:0.95 trên test.
5. Bật `RUN_PREDICT=True`, chọn `PREDICT_SOURCE` để xem bbox/label trên ảnh mới.

Nhãn lấy từ các file JSON cùng tên cạnh ảnh trong `dataset/`, chỉ dùng ba thư mục lớp; chia gần 70/20/10 và chống ảnh trùng SHA256. Nếu có ảnh cùng hạt hoặc phiên chụp, cung cấp CSV `path,group` qua `GROUPS_CSV` trước khi tạo tập mới. Nếu thiếu nhóm, chưa thể xác minh độc lập giữa các phiên chụp. Test được giữ riêng để đánh giá cuối cùng.

## 7. Dự đoán ảnh trong `dataset/test`

Mở `lotus_yolo_predict_test.ipynb` bằng kernel `.venv`, kiểm tra `WEIGHTS`, `TEST_DIR`, `CONFIDENCE`, rồi chạy các cell theo thứ tự. Notebook tải mô hình một lần và chạy toàn bộ ảnh; mặc định hiển thị 12 ảnh mẫu. Kết quả đầy đủ được lưu riêng mỗi lượt trong `runs/predict/lotus_test_<timestamp>/`: ảnh có bbox, nhãn kèm confidence, `detections.csv`, `image_summary.csv`, `errors.json`, cấu hình và bản sao trọng số đã dùng. Khi train còn chạy, kết quả dùng best checkpoint tại thời điểm tải, chưa phải đánh giá cuối cùng.

Notebook training hiện mặc định dùng `yolo_dataset_multiseed_v2`: giữ tập chia cũ và bổ sung 4 ảnh nhiều hạt đã duyệt đang có trong `dataset/test` (3 train, 1 validation). Tổng 366 train / 105 validation / 52 test; tên thư mục nguồn không quyết định vai trò trong split. Hai bản ghi trỏ tới ảnh đã chuyển sang `dataset/temp` chưa được đưa vào v2. Đặt `RUN_TRAIN=True` để chạy lượt `yolo11n_lotus_multiseed_v2` khi lượt baseline cũ hoàn tất.

## 8. Đầu ra YOLO trực tiếp và chẩn đoán lỗi

`lotus_yolo_test_single.ipynb` và `lotus_yolo_predict_test.ipynb` chạy một lần trên toàn ảnh, dùng NMS tiêu chuẩn theo lớp của Ultralytics. Không có chia ô, ghép bbox hoặc lọc biên tự viết. Bảng, ảnh và file nhãn đều lấy từ cùng `result.boxes`; phần vẽ chỉ trực quan hóa đầu ra. Notebook test đơn tự tìm ground truth đã duyệt đúng SHA256 hoặc nhận `ground_truth_file` YOLO .txt. Kết quả phân biệt lỗi định vị, nhầm label, dự đoán dư và bỏ sót tại IoU chỉ định; không gọi phép đo một ảnh này là mAP.

Notebook training có cấu hình thí nghiệm `color_preserving_v3` (imgsz 960, batch 4, giảm biến đổi màu) và cấu hình so sánh `baseline_v2`. Mỗi lượt lưu riêng, không ghi đè v2. Không suy ra v3 tốt hơn chỉ từ thay đổi cấu hình; cần đối chiếu kết quả trên cùng dữ liệu. Giữ bộ chia cố định; dùng validation chọn cấu hình, test dùng cho đánh giá cuối cùng.

## 9. Chạy training trên Google Colab với dữ liệu từ repo

Trong cell đầu của `lotus_yolo_training.ipynb`, đặt `DATA_SOURCE = "repo"`, kiểm tra `REPO_URL` và `REPO_REF = "main"`, chọn runtime GPU rồi chạy từ đầu. Notebook clone vào `/content/lotus`, cài thư viện còn thiếu, đọc ảnh `dataset/` và nhãn các file JSON cùng tên cạnh ảnh trong `dataset/` từ repo rồi tạo lại YOLO dataset. Không cần đưa `yolo_dataset*` vào Git: danh sách thành viên các tập v2 đã nhúng trong notebook, kiểm tra SHA256 và giữ split cố định. `data.yaml` được tạo theo đường dẫn Colab thay cho đường dẫn Mac.

Cần commit/push ảnh và annotation mới nhất trước khi clone. Repo private có thể cấu hình `GITHUB_TOKEN_SECRET` là tên Colab Secret chứa token chỉ có quyền đọc; không nhập token vào notebook. Checkout có sẵn được tái sử dụng, không tự pull hoặc ghi đè; chọn `REPO_DIR` mới nếu muốn clone phiên bản mới. Dùng `DATA_SOURCE = "local"` trên máy cá nhân. Lưu trọng số và báo cáo khỏi `/content` trước khi runtime bị xóa.


## 10. Tinh chỉnh và so sánh YOLO11 với YOLOv8

Mục tiêu là giảm nhầm `immature → mature`, dự đoán dư và bỏ sót hạt bằng dữ liệu và huấn luyện. Giữ đầu ra YOLO trực tiếp với NMS chuẩn theo lớp; không sửa nhãn theo màu, chia ô hoặc gộp/tách bbox sau dự đoán.

- `lotus_yolo_training.ipynb`: fine-tune YOLO11n với `TRAIN_PROFILE='instance_color_v4'`.
- `lotus_yolov8_training.ipynb`: fine-tune YOLOv8n từ `yolov8n.pt`, cùng split và cấu hình với YOLO11n. Hai notebook độc lập, hỗ trợ local/Colab; lần đầu tải trọng số pretrained cần mạng.
- `lotus_yolo_compare.ipynb`: mặc định chạy toàn bộ ảnh trong `dataset/test-01` với YOLO11 v2 và YOLOv8 v4 hiện có, cùng kích thước ảnh và ngưỡng dự đoán. Lưu ảnh bbox, số lượng theo lớp, bbox chồng lặp và từng dự đoán. Tự đọc nhãn đã duyệt khớp SHA256 từ `annotation_work/reviewed`; chỉ ảnh có ground truth hợp lệ mới được tính mAP, precision/recall, confusion matrix và lỗi từng hạt. Khác cấu hình train thì chỉ so sánh checkpoint, không kết luận về kiến trúc.

V4 là thí nghiệm mới: 960 px, batch 4, tối đa 100 epochs, patience 30, giảm biến đổi màu và mosaic, AdamW và tăng nhẹ loss classification. Chưa có kết quả để khẳng định tốt hơn v2/v3. Bật `RUN_TRAIN=True` trong từng notebook rồi chạy từ đầu; mỗi lượt lưu riêng dưới `runs/detect`. `experiment.json` lưu cấu hình, trạng thái hoàn tất và dấu vân tay ảnh/nhãn. Nếu thư mục run được thêm hậu tố, sửa `WEIGHTS` trong notebook so sánh và checkpoint trong notebook test đơn.

Chạy notebook so sánh sau khi chọn hai `best.pt`. Thiếu checkpoint thì notebook báo chờ, không thay bằng model COCO chưa fine-tune. Kết quả lưu trong `runs/compare/test01_<timestamp>/`: ảnh bbox, nhãn dự đoán, thống kê từng lớp/ảnh, metadata và bản sao checkpoint. mAP, chỉ số từng lớp, lỗi từng đối tượng và confusion matrix chỉ được xuất khi có ground truth hợp lệ. NMS đánh giá mAP dùng conf 0.001 / IoU 0.7; chẩn đoán mặc định dùng conf 0.25 / IoU NMS 0.45 / IoU ghép ground truth 0.5.

Bộ chia v2 hiện có 361/366 ảnh train một hạt, 104/105 ảnh validation một hạt và toàn bộ 52 ảnh test một hạt. Cần bổ sung và duyệt bbox riêng cho từng hạt trong ảnh nhiều lớp, hạt sát nhau, che khuất và điều kiện ánh sáng khác nhau; ưu tiên mẫu immature dễ nhầm mature. Chia theo hạt/phiên chụp, giữ một tập nhiều hạt độc lập cho đánh giá cuối. Điểm mAP cao trên ảnh một hạt chưa chứng minh khả năng tách nhiều hạt; chỉ tăng epochs hoặc đổi kiến trúc không giải quyết được nhãn thiếu/sai hay thiếu dữ liệu đại diện.


## 11. Vị trí nhãn gán thủ công

Nhãn JSON được lưu ngay cạnh ảnh, cùng tên gốc: `dataset/test-01/test_001.jpg` đi với `dataset/test-01/test_001.json`. Đổi biến `folder` trong notebook annotation để chọn kho ảnh; thao tác lưu không còn dùng `WORK` hay `annotation_work/reviewed/`. Chỉ chọn một ảnh cho mỗi tên gốc trong cùng thư mục để tránh hai định dạng ảnh dùng chung file JSON.

Notebook training đọc JSON cạnh ảnh và giữ nguyên định danh split cũ khi ảnh đã đổi tên. Notebook test đơn và compare cũng tìm JSON cạnh ảnh, kiểm tra SHA256 trước khi dùng làm ground truth. Nhãn YOLO `.txt` phục vụ training vẫn được tạo trong dataset xuất riêng; dữ liệu đã xuất và checkpoint hiện có không bị di chuyển.
