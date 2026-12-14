> Đây là nguồn ảnh/JSON gốc. Dataset train chuẩn duy nhất nằm tại `../yolo_dataset_rebalanced2048_colorpreserve/`; quy tắc split lịch sử bên dưới không thay thế split chuẩn đã phân bổ lại.

# Lotus Dataset — nhãn ngoại quan v3

Bộ dữ liệu phục vụ phát hiện, định vị và phân loại **từng hạt sen trong ảnh**. Một ảnh có thể có nhiều hạt thuộc cùng lớp hoặc cả ba lớp. Nguồn nhãn chính là JSON cùng tên cạnh ảnh; tên thư mục/tên file không thay thế nhãn của từng bbox.

## 1. Ba lớp sử dụng

| Class ID | Tên chuẩn | Ý nghĩa theo bộ nhãn đã duyệt |
|---|---|---|
| 0 | `immature` | Hạt tươi |
| 1 | `mature` | Hạt già |
| 2 | `overripe` | Hạt đen |

Tên đúng là `overripe`, không phải `ovveripe`. Giữ nguyên class ID 0/1/2 trên toàn pipeline. Đây là nhãn ngoại quan theo dữ liệu được gán lại; không suy ra số ngày sau thụ phấn (DAP), độ ẩm hay độ chín sinh lý nếu không có phép đo độc lập. Hạt chuyển tiếp cần được người gán nhãn duyệt theo tiêu chí thống nhất; không tự suy nhãn từ màu bằng code.

## 2. Cấu trúc và mục đích

```text
dataset/
├── immature/                 # ảnh + JSON: nguồn train/validation
├── mature/                   # ảnh + JSON: nguồn train/validation
├── overripe/                 # ảnh + JSON: nguồn train/validation
├── test/                     # ảnh + JSON: tập kiểm thử giữ riêng
├── mp4/                      # video: kiểm tra dự đoán định tính
├── temp/                     # dữ liệu không tham gia train/validation/test
│   ├── test_pending/         # 3 ảnh từ test chưa có JSON
│   └── duplicate_review/     # 6 ảnh + JSON có nhãn khác nhau trên ảnh trùng
├── reorganization.json       # lịch sử chuyển file, lý do và đường dẫn cũ/mới
└── README.md
```

Không tự đưa ảnh từ `test`, `mp4` hoặc `temp` vào train. Ảnh/video chưa có nhãn chỉ dùng xem dự đoán; không tính Precision, Recall hay mAP. Muốn bổ sung dữ liệu nhiều hạt cho train, cần thu thập nguồn riêng và gán bbox cho từng hạt, sau đó xây dựng phiên bản split mới.

## 3. Thống kê sau sắp xếp (07/12/2026)

| Nguồn | Ảnh | Ảnh có JSON | Ảnh nhiều hạt | Bbox hạt tươi | Bbox hạt già | Bbox hạt đen |
|---|---:|---:|---:|---:|---:|---:|
| `immature` | 171 | 171 | 1 | 172 | 0 | 0 |
| `mature` | 229 | 229 | 0 | 0 | 229 | 0 |
| `overripe` | 119 | 119 | 2 | 0 | 0 | 121 |
| `test` | 102 | 102 | 74 | 260 | 359 | 340 |

Có 9 video MP4. `temp` có 21 ảnh: 15 ảnh chưa có nhãn và 6 ảnh có nhãn đang chờ xử lý bất đồng. 6 JSON này không được coi là ground truth đánh giá.

Trước sắp xếp, `test` có 111 ảnh: 108 ảnh có JSON, 3 ảnh thiếu nhãn (`test_014`, `test_020`, `test_021`). Có ba cặp ảnh giống hệt nhưng bbox khác nhau: `test_043/test_048`, `test_044/test_047`, `test_045/test_046`. Cả hai bản trong mỗi cặp được giữ nguyên cùng JSON tại `temp/duplicate_review`; sau khi duyệt cần đưa **một** ảnh và nhãn chuẩn trở lại test, rồi tạo export mới. Không tự chọn một annotation để thay thế annotation còn lại.

Tập test hiện có 74/102 = **72,55% ảnh nhiều hạt**, tính theo số bbox được gán nhãn. Trước sắp xếp là 80/111 = 72,07%; con số này có thể khác ước lượng bằng quan sát. Train/validation vẫn chủ yếu một hạt, vì vậy cần nêu rõ khác biệt phân phối trong báo cáo nghiên cứu.

## 4. Tạo train / validation / test

Tại repo root:

```bash
.venv/bin/python scripts/lotus_preprocess.py --source dataset --processed dataset_processed/2048 --output yolo_dataset_v3_crop2048
```

- Chia khoảng **80% train / 20% validation** từ ba thư mục lớp, seed mặc định 42, phân tầng theo thành phần class của nhóm.
- Toàn bộ 102 ảnh đã duyệt trong `dataset/test` được giữ làm test; không chia ngẫu nhiên chung với nguồn train.
- Ảnh gốc giữ nguyên; nguồn xử lý riêng chuẩn hóa 2048 × 2048, crop an toàn cho train và letterbox cho validation/test. Xem mục 7. Không còn thumbnail 1280 px trước training.
- Kiểm tra SHA256 nguồn, kích thước sau EXIF, class ID và tọa độ bbox. Bỏ qua `path`/mtime lịch sử trong JSON khi xác định nhãn còn hợp lệ; chuyển file hoặc clone không làm mất nhãn nếu nội dung ảnh còn khớp.
- Phát hiện ảnh trùng pixel và group trùng giữa test với train/validation sẽ dừng. Ảnh trùng trong một tập chỉ xuất một lần nếu nhãn giống nhau; nhãn khác nhau sẽ dừng để duyệt.
- Nhãn rỗng chỉ được phép khi JSON có `negative_verified: true`; thiếu JSON không được tự coi là ảnh âm tính.
- Mỗi lần dùng lại export đều kiểm tra nguồn ảnh và **nội dung annotation**, cùng danh sách file trong export. Nếu nguồn/split đã đổi, chọn thư mục export mới, ví dụ `yolo_dataset_v3_r2`; cập nhật `DATA_DIR` trong cả bốn notebook. Không tiếp tục train bằng nhãn export cũ.

Bản export đã tạo với seed 42:

| Split | Ảnh | Ảnh nhiều hạt | Bbox hạt tươi | Bbox hạt già | Bbox hạt đen |
|---|---:|---:|---:|---:|---:|
| Train | 415 | 2 | 138 | 183 | 96 |
| Validation | 104 | 1 | 34 | 46 | 25 |
| Test | 102 | 74 | 260 | 359 | 340 |

Đầu ra được sinh tự động:

```text
yolo_dataset_v3_crop2048/
├── images/{train,val,test}/
├── labels/{train,val,test}/
├── data.yaml
└── manifest.json
```

`manifest.json` lưu nguồn ảnh, hash ảnh/pixel/annotation/export, bbox, nhóm, thành viên split, seed và chính sách chia. Không chỉnh file export thủ công. Các thư mục YOLO v2 và checkpoint cũ được giữ làm lịch sử, không được dùng mặc định với nhãn v3.

### Nhóm hạt / lô / phiên chụp

Nếu biết quan hệ nguồn ảnh, tạo CSV `path,group` (đường dẫn tương đối với `dataset`):

```csv
path,group
immature/immature_0042.jpg,session_a
mature/mature_0017.jpg,session_b
```

CSV thực tế phải bao phủ **tất cả ảnh nguồn** trong ba lớp và test, không có group trống; hai dòng trên chỉ minh họa định dạng. Cùng hạt/phiên chụp có liên quan phải có cùng group. Dùng `--groups dataset/groups.csv` ở CLI hoặc `GROUPS_CSV = ROOT/'dataset/groups.csv'` trong hai notebook. Cùng group không được đi vào các split khác nhau. Nếu nhóm trong test trùng nguồn train, cần tổ chức lại nguồn trước khi chạy tiếp.

Không có CSV, pipeline chỉ bảo đảm không trùng pixel; **chưa xác minh độc lập theo hạt/phiên chụp và chưa loại trừ ảnh gần trùng** (góc chụp khác, nén lại, crop). Không suy group từ tên file vì hiện chưa có thông tin nguồn đủ tin cậy.

## 5. Notebook và trình tự sử dụng

1. `lotus_bbox_annotation.ipynb` hoặc `scripts/lotus_annotator.py --folder dataset/test`: duyệt/sửa nhãn. Dùng `--folder dataset/temp/duplicate_review` để xử lý nhãn bất đồng.
2. `lotus_dataset_stats.ipynb`: kiểm tra số ảnh, nhãn và phân bố; phân biệt dữ liệu được sử dụng và dữ liệu tạm.
3. `lotus_yolo_training.ipynb` (YOLO11n), `lotus_yolov8_training.ipynb` (YOLOv8n): dùng chung pipeline v3 và cấu hình `appearance_v3`; bật `RUN_TRAIN=True` để train. Chọn checkpoint bằng validation.
4. Sau khi chốt, bật `FINAL_MODEL_SELECTED=True` và `RUN_TEST=True` trong notebook training để đánh giá test. Checkpoint phải hoàn tất và có fingerprint đúng dataset.
5. `lotus_yolo_compare.ipynb`: mặc định tắt chạy so sánh; chọn từ hai đến bốn model qua `SELECTED_MODELS`, đặt đúng checkpoint v3 rồi bật `RUN_COMPARISON=True` sau khi chốt theo validation. So sánh có ground truth trên cùng test, không chọn tham số dựa vào test.
6. `lotus_yolo_test_single.ipynb`, `lotus_yolo_predict_test.ipynb`: xem dự đoán ảnh với checkpoint mới; số box/confidence không phải độ chính xác. `lotus_yolo_video_test.ipynb`: bật `RUN_VIDEO=True` để test 9 video, lưu video/nhãn và thống kê theo frame.

Checkpoint mới mặc định: `runs/detect/yolo11n_lotus_appearance_v3_crop2048/weights/best.pt` và `runs/detect/yolov8n_lotus_appearance_v3_crop2048/weights/best.pt`. Nếu Ultralytics tạo tên run có hậu tố, sửa đường dẫn tương ứng trong notebook. Kết quả cũ không tự chuyển thành kết quả trên nhãn mới; cần huấn luyện và đánh giá lại.

Tập test này là tập giữ riêng về kỹ thuật; một phần ảnh có thể đã được xem/dự đoán trong các thí nghiệm trước. Khi báo cáo nghiên cứu, cần công khai điều này và thu thập một tập test độc lập mới nếu muốn kết luận tổng quát hóa cuối cùng.

## 6. YOLO26x và RT-DETR-X

Hai notebook `lotus_yolo26_training.ipynb` và `lotus_rtdetr_training.ipynb` dùng cùng Dataset v3, không tạo split riêng theo kiến trúc. Mặc định 2048 px, batch 1, tối đa 50 epochs, patience 15; lựa chọn model theo mAP@50:95 validation, kiểm tra Recall từng lớp. Xem cấu hình và yêu cầu tài nguyên tại [README dự án](../README.md#mô-hình-ưu-tiên-độ-chính-xác).

Checkpoint mới lưu riêng ở `yolo26x_lotus_accuracy_v3_crop2048` và `rtdetr_x_lotus_accuracy_v3_crop2048` trong `runs/detect`. Notebook so sánh hỗ trợ hai baseline và hai model mới. Notebook test ảnh/video nhận được checkpoint RT-DETR bằng loader native; không ép qua YOLO predictor, không thêm NMS vào RT-DETR; YOLO26x dùng nhánh one-to-many với NMS của thư viện.

Các ứng viên chưa được huấn luyện hoàn chỉnh/đánh giá trên bộ nhãn hiện tại. Không lấy số AP benchmark COCO làm độ chính xác trên hạt sen. Việc chọn mô hình lớn không thay đổi giới hạn dữ liệu một hạt ở train/validation và thông tin nhóm nguồn chưa xác minh.

## 7. Crop an toàn, dự phòng letterbox — 2048 × 2048

`dataset/` luôn là kho ảnh/nhãn gốc. Không ghi đè ảnh để tránh mất khả năng quay lại dữ liệu ban đầu. Nguồn đã xử lý đặt ở `../dataset_processed/2048/`, giữ các thư mục lớp, test và temp; video không được sao chép hay thay đổi. Dataset YOLO hiện dùng đặt ở `../yolo_dataset_v3_crop2048/`.

Chính sách `safe_square_train_crop_else_letterbox_v1`:

1. Chuẩn hóa hướng EXIF trước khi xử lý và đối chiếu kích thước/hash annotation.
2. Với train, tìm crop vuông cạnh bằng cạnh ngắn của ảnh; dịch cửa sổ để chứa mọi bbox cộng lề 2% cạnh ngắn (giới hạn ở biên ảnh gốc). Nếu vùng bao các hạt không vừa hình vuông, chuyển sang letterbox.
3. Với validation/test, chỉ letterbox toàn khung, không dùng ground truth để chọn crop. Với ảnh chưa nhãn hoặc thuộc temp, cũng letterbox.
4. Resize Lanczos theo đúng tỷ lệ và thêm viền RGB `(114,114,114)` để có ảnh 2048 × 2048. Không thay đổi màu bằng augmentation trong bước này.
5. Chuyển bbox bằng hệ số scale thực tế sau làm tròn và offset crop/padding; không cắt bbox, không xóa bbox nhỏ, không thay class ID. JSON đi cùng ảnh được cập nhật hash, kích thước, tọa độ và metadata biến đổi.
6. Kiểm tra số ảnh, số bbox, class ID, hash nguồn, hash đầu ra và split trước khi xuất dữ liệu train. Nguồn thay đổi sẽ khiến bản xử lý cũ bị từ chối; chọn output mới để xử lý lại.

Crop chỉ bảo đảm giữ các đối tượng đã gán nhãn đầy đủ. Nhãn thiếu có thể khiến crop bỏ sót đối tượng chưa được đánh dấu; cần duyệt ảnh mẫu. Các bbox có cạnh ngắn dưới 16 px sau resize được ghi nhận trong manifest để xem lại, không tự loại bỏ. Tăng kích thước không khôi phục chi tiết đã mất trong ảnh gốc.

Bốn notebook train đã chuyển sang `yolo_dataset_v3_crop2048`, ảnh 2048 px và batch 1. Checkpoint mới có hậu tố `_crop2048`; các checkpoint cũ không được tự coi là đã huấn luyện trên chính sách này. Notebook so sánh và test ảnh dùng test đã letterbox cùng độ phân giải. `preprocessing_manifest.json` trong nguồn đã xử lý là hồ sơ biến đổi của từng ảnh.

Kết quả xử lý ngày 07/12/2026:

| Phạm vi | Ảnh | Crop an toàn | Letterbox | Bbox giữ lại |
|---|---:|---:|---:|---:|
| Train | 415 | 415 | 0 | 417 |
| Validation | 104 | 0 | 104 | 105 |
| Test | 102 | 0 | 102 | 959 |
| Temp (không tham gia mô hình) | 21 | 0 | 21 | 48 (nhãn đang chờ duyệt) |
| Tổng ảnh đã xử lý | 642 | 415 | 227 | 1.529 |

Tập sử dụng cho mô hình giữ đủ **1.481 bbox**; 48 bbox của 6 ảnh trong temp vẫn bị loại khỏi train/validation/test. Không thay đổi class ID hay số lượng đối tượng trên từng ảnh. Có 3 bbox còn nhỏ hơn 16 px ở `test_034.jpg`, `test_038.jpg`, `test_042.jpg`; giữ nguyên để kiểm tra thủ công, không xóa hay tự sửa nhãn. Kiểm tra biến đổi ngược tọa độ trên toàn bộ bbox cho sai số lớn nhất dưới 1e-8 pixel.

## Dùng dữ liệu đã xử lý từ GitHub trên Colab/Kaggle

Repo cung cấp sẵn `dataset_processed/2048/` (nguồn xử lý và JSON, khoảng 660 MB) và `yolo_dataset_v3_crop2048/` (415 train / 104 validation / 102 test, khoảng 635 MB trên đĩa). Đây là dữ liệu dùng chung cho YOLO11, YOLOv8, YOLO26 và RT-DETR; không tạo lại một bộ riêng cho từng model. Cache quét `*.cache` và trọng số model không được đưa vào repo.

Sau khi clone bản repo mới, chạy cell “Tiền xử lý và giữ nguyên split” như bình thường: helper kiểm tra hash ảnh/nhãn gốc, ảnh xử lý và export, xác nhận split rồi sửa `data.yaml` theo đường dẫn runtime. Không decode toàn bộ ảnh gốc để chia lại và không crop/resize lại. Kiểm tra trên máy local mất khoảng 2 giây; thời gian clone và tốc độ đĩa trên Colab/Kaggle có thể khác. Nếu cache thiếu, helper tạo phần còn thiếu; nếu dữ liệu đã thay đổi, helper báo lỗi thay vì dùng nhãn cũ.

Notebook YOLO26 đã được cập nhật từ các commit Colab mới nhất trước khi bổ sung cache. Checkout Colab cũ không tự pull để tránh ghi đè công việc đang làm; hãy dùng checkout mới/đổi `REPO_DIR` khi cần lấy phiên bản này.
