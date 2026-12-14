# Phát hiện và phân loại hạt sen — Nelumbo nucifera

## Dataset hiện hành: complete2048

Dùng **`yolo_dataset_complete2048/data.yaml`** cho huấn luyện. Bộ hoàn chỉnh gồm **1.301 ảnh**: 621 ảnh thật và 680 ảnh đa hạt copy-paste; 1.015 train / 184 validation / 102 test. Trong mỗi split, ảnh và nhãn được chia thành `real_single`, `real_multi`, `synthetic_multi`. Mọi ảnh tổng hợp có ít nhất 2 bbox; không dùng test để tổng hợp. 77 ảnh thật đa hạt được tách riêng trong export mới, nguồn gốc và split cũ giữ nguyên.

Xem [thống kê và cấu trúc dataset](yolo_dataset_complete2048/README.md). Ba notebook YOLO, RT-DETR và bốn notebook `core_training` đã chuyển sang bộ này; các run mới dùng tên có hậu tố `_complete2048` để phân biệt với checkpoint cũ. Chưa chạy huấn luyện trên bộ mới.

```bash
.venv/bin/python -m scripts.lotus_complete_dataset
```

Các phần v7/v6 bên dưới được giữ để tra cứu quá trình phát triển. Export hiện hành có manifest riêng `complete_manifest.json`; không đưa vào `audit_dense_dataset` của các export cũ.

## Lịch sử v7 trước khi hợp nhất dataset

Bắt đầu ở [lotus_appearance_training.ipynb](lotus_appearance_training.ipynb): notebook báo cáo khoa học có bảng dữ liệu, phân bố đặc trưng, probe đối chứng, minh họa cảnh nhiều hạt và thiết kế kiểm chứng. Giữ **YOLO Detection**, model YOLO11n/YOLOv8n/YOLO26x hiện có và đầu vào 2048. **Giữ ghép nhiều hạt/che khuất/ánh sáng để kiểm thử video; bỏ riêng tạp chất tổng hợp và cảnh hard-negative.**

Train tiếp bằng các notebook hiện có: [YOLO11n](lotus_yolo_training.ipynb), [YOLOv8n](lotus_yolov8_training.ipynb), [YOLO26x](lotus_yolo26_training.ipynb). Tham số được trình bày trực tiếp trong notebook, mặc định RUN_TRAIN=False. Export mới `yolo_dataset_v7_appearance_chroma_v2_2048` dùng 415 ảnh train thật + 600 synth, 104 val thật + 80 val_dense; policy `dense_cut_paste_appearance_chroma_v2`. Nguồn/split vẫn cô lập; không đổi dữ liệu hoặc checkpoint v6. Export dataset v7 chưa có local; đã nhập checkpoint và báo cáo train v7 từ Colab qua Downloads, xem [danh mục run đã nhập](reports/DOWNLOADED_RUNS.md). Notebook tổng hợp dataset khi chạy bước chuẩn bị.

Sau khi chốt bằng validation, chạy [lotus_yolo_video_test.ipynb](lotus_yolo_video_test.ipynb) với best.pt v7. Notebook giữ letterbox/ByteTrack/vote nhãn theo track, xuất video và bảng so sánh; bổ sung `video_protocol.json` và hồ sơ train. Chưa có GT video nên không gọi số track hoặc độ ổn định nhãn là accuracy. Các hướng dẫn v3/v6 phía dưới mô tả cơ sở và lịch sử; tham số thực thi hiện hành nằm trong các notebook v7.

Mở trực tiếp trên Colab: [YOLO11n](https://colab.research.google.com/github/nmtrucworking/Nelumbo-nucifera/blob/main/lotus_yolo_training.ipynb), [YOLOv8n](https://colab.research.google.com/github/nmtrucworking/Nelumbo-nucifera/blob/main/lotus_yolov8_training.ipynb), [YOLO26x](https://colab.research.google.com/github/nmtrucworking/Nelumbo-nucifera/blob/main/lotus_yolo26_training.ipynb). Chọn GPU; RUN_TRAIN=True để train. Cả ba notebook có cell thử video trực tiếp sau khi chốt checkpoint; cell export chỉ hoạt động khi RUN_DIR hiện tại có best.pt.

Khảo sát CPU chi tiết: [reports/appearance_v7/REPORT.md](reports/appearance_v7/REPORT.md). Chạy lại bằng `.venv/bin/python -m scripts.lotus_appearance_audit --source dataset_processed/2048 --output reports/appearance_v7_rerun`, hoặc bật RUN_EXTRACTION trong notebook khoa học. Probe ROI có bbox thật không phải kết quả YOLO; mask hiện mới QC tự động.

Đề tài Object Detection: phát hiện vị trí **từng hạt sen**, phân loại ngoại quan và đếm hạt theo ba lớp trong ảnh một hoặc nhiều hạt.

| Class ID | Nhãn | Ý nghĩa |
|---|---|---|
| 0 | `immature` | Hạt tươi |
| 1 | `mature` | Hạt già |
| 2 | `overripe` | Hạt đen |

Đây là hệ nhãn ngoại quan đã được gán lại. Dự án chưa có dữ liệu DAP hay phép đo sinh lý đủ để xác nhận độ chín sinh học của từng hạt.

## Dữ liệu và cách chia

Danh mục hiện hành nằm tại [dataset_registry.json](dataset_registry.json); xem [kết quả tinh gọn](reports/DATASETS.md) để biết vai trò từng thư mục và cách khôi phục export cũ. Nguồn gốc duy nhất là `dataset/`, bộ YOLO cơ sở dùng chung là `yolo_dataset_v3_crop2048/`. Không chọn dataset bằng cách lấy thư mục có số phiên bản lớn nhất.

Xem [README dataset](dataset/README.md) để biết đầy đủ cấu trúc, thống kê, nhãn và các ảnh cần duyệt lại.

- `dataset/immature`, `dataset/mature`, `dataset/overripe`: 519 ảnh nguồn có JSON; chia train/validation 80/20, seed 42.
- `dataset/test`: 102 ảnh có ground truth, trong đó 74 ảnh nhiều hạt; giữ riêng, không lấy vào train/validation.
- `dataset/mp4`: 9 video chỉ dùng kiểm tra dự đoán định tính.
- `dataset/temp`: 21 ảnh tạm, gồm ảnh chưa gán nhãn và ảnh trùng có annotation bất đồng; không đưa vào huấn luyện/đánh giá.

Nhãn chính là JSON cùng tên cạnh ảnh. Giữ thứ tự class ID 0/1/2; lớp từng bbox được đọc từ JSON, không suy từ thư mục. Pipeline chia dữ liệu dùng chung tại [scripts/lotus_dataset.py](scripts/lotus_dataset.py), thay cho split v2 hard-code trong notebook. Không tự sửa annotation để khớp tên thư mục.

## Cài đặt và chuẩn bị

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/lotus_preprocess.py --source dataset --processed dataset_processed/2048 --output yolo_dataset_v3_crop2048
```

Bản export cơ sở chuẩn hóa ảnh 2048 × 2048 bằng crop an toàn/letterbox, chuẩn hóa EXIF, kiểm tra nội dung ảnh/annotation và các file ngoài manifest. Các export v1, v2, v3 độ phân giải nguồn và dense v1 đã được gỡ khỏi working tree sau khi xác minh khớp Git; lịch sử vẫn khôi phục được theo [báo cáo](reports/DATASETS.md). Nếu annotation hoặc ảnh thay đổi, pipeline từ chối tái sử dụng export cũ: chọn `DATA_DIR` mới trong các notebook. Checkpoint cũ vẫn giữ để tra cứu.

Nếu có mã hạt/lô/phiên chụp, cung cấp CSV `path,group` qua `--groups` hoặc `GROUPS_CSV`; xem quy tắc trong README dataset. Khi không có thông tin nhóm, chỉ chống trùng pixel được xác nhận; chưa chứng minh độc lập giữa các hạt/phiên chụp và chưa loại trừ ảnh gần trùng.

## Tiền xử lý ưu tiên giữ đối tượng

Ảnh gốc trong `dataset/` được giữ nguyên. Script [lotus_preprocess.py](scripts/lotus_preprocess.py) tạo nguồn đã xử lý ở `dataset_processed/2048/` và dữ liệu huấn luyện ở `yolo_dataset_v3_crop2048/`.

- Ảnh train: ưu tiên crop **hình vuông lớn nhất nằm trong ảnh**, dịch vùng crop để giữ **toàn bộ bbox** và lề bằng 2% cạnh ngắn. Nếu không thể giữ đủ vùng bảo vệ, dùng letterbox toàn khung. Không tight-crop từng hạt hoặc tách một ảnh thành các split khác nhau.
- Validation/test: luôn letterbox, quyết định biến đổi không dùng vị trí đối tượng trong ground truth. Điều này giúp tránh làm kết quả đánh giá tốt lên nhờ biết trước vị trí hạt.
- Ảnh chưa gán nhãn, ảnh âm tính và dữ liệu `temp`: letterbox, không đoán vùng crop rồi cắt mất đối tượng chưa biết. Video không được sửa.
- Sau crop/letterbox, resize giữ tỷ lệ bằng Lanczos và pad màu RGB `(114,114,114)` thành 2048 × 2048. Cập nhật tọa độ, kích thước, SHA256 và metadata của JSON. Không lọc bbox nhỏ, không thay class ID hoặc số đối tượng.
- Giữ nguyên thành viên train/validation/test theo split v3. Không trộn bản gốc và bản đã xử lý vào các split khác nhau. `preprocessing_manifest.json` lưu biến đổi thuận/nghịch, hash nguồn/đầu ra, split và số bbox nhỏ để kiểm tra.
- Crop dựa vào annotation chỉ bảo đảm giữ các **đối tượng đã gán bbox**. Nếu nguồn bỏ sót nhãn, không thể bảo đảm đối tượng chưa gán nhãn nằm trong crop; cần duyệt mẫu. Upscale ảnh không tạo thêm chi tiết thật hoặc đối tượng mới.

Notebook train hiện dùng 2048 px, batch 1 và run có hậu tố `_crop2048`. Đây là cấu hình tốn bộ nhớ hơn trước; nếu phần cứng không đủ, tạo snapshot độ phân giải nhỏ hơn bằng `--size` cùng đường dẫn output mới, cập nhật các notebook và chọn cấu hình theo validation. Chưa tự chạy training trên bản xử lý.

Notebook test ảnh và so sánh mặc định dùng `dataset_processed/2048/test`. Ảnh gốc mới đưa vào inference phải dùng letterbox toàn khung; không dùng bbox để crop trước khi đo chất lượng dự đoán.

## Train, validation và đánh giá

1. Kiểm tra nhãn bằng `lotus_dataset_stats.ipynb` và công cụ annotation.
2. Chạy `lotus_yolo_training.ipynb` cho YOLO11n hoặc `lotus_yolov8_training.ipynb` cho YOLOv8n. Cả hai dùng `yolo_dataset_v3_crop2048`, nhãn ngoại quan và cấu hình `appearance_v3` giống nhau: ảnh 2048 px, batch 1, tối đa 50 epochs, patience 15. Mặc định không tự train; bật `RUN_TRAIN=True`.
3. Dùng validation chọn checkpoint và cấu hình. Notebook không mở ảnh test để xem mẫu trước khi train. Mỗi run lưu `experiment.json` với fingerprint dataset, cấu hình, phiên bản thư viện và commit.
4. Sau khi chốt mô hình, bật `FINAL_MODEL_SELECTED=True`, `RUN_TEST=True`. Đánh giá test bằng checkpoint hoàn tất, đúng fingerprint dataset. Báo cáo Precision, Recall, mAP@50, mAP@50:95, từng lớp và confusion matrix.
5. `lotus_yolo_compare.ipynb` dùng các checkpoint v3 được chọn trên cùng tập test có nhãn. Mặc định `RUN_COMPARISON=False`; bật sau khi chốt bằng validation. Bảng chẩn đoán có lỗi từng đối tượng và sai số đếm; thiếu hồ sơ hoặc khác điều kiện train thì không kết luận kiến trúc nào tốt hơn.

Train/validation hiện vẫn chủ yếu ảnh một hạt; test có nhiều hạt nên kết quả có thể giảm do khác phân phối. Cần bổ sung ảnh nhiều hạt từ nguồn riêng cho train/validation. Tập test hiện tại đã có ảnh được xem/dự đoán trong thí nghiệm cũ; cần công khai giới hạn này, không gọi là test hoàn toàn chưa từng được sử dụng.

## Mô hình ưu tiên độ chính xác

Bổ sung hai ứng viên ngoài baseline YOLO11n/YOLOv8n:

| Model | Notebook | Pretrained | Ảnh | Batch | Epochs tối đa | Patience |
|---|---|---|---:|---:|---:|---:|
| YOLO26x | [lotus_yolo26_training.ipynb](lotus_yolo26_training.ipynb) | `yolo26x.pt` | 2048 | 1 | 50 | 15 |
| RT-DETR-X | [lotus_rtdetr_training.ipynb](lotus_rtdetr_training.ipynb) | `rtdetr-x.pt` | 2048 | 1 | 50 | 15 |

YOLO26x là biến thể Extra Large của YOLO26; RT-DETR-X bổ sung kiến trúc Transformer để đối chiếu. Cả hai hỗ trợ train/validation/predict trong Ultralytics đã kiểm tra (`8.4.226`). Nguồn: [YOLO26](https://docs.ultralytics.com/models/yolo26/), [RT-DETR](https://docs.ultralytics.com/models/rtdetr/). Chưa có kết quả trên hạt sen để khẳng định ứng viên nào tốt hơn.

- Giữ cùng bộ cơ sở `yolo_dataset_v3_crop2048` và seed 42. Không di chuyển ảnh test sang train để hỗ trợ mô hình lớn.
- Chọn `best.pt` theo **mAP@50:95 trên validation** (fitness của phiên bản đã cố định), kiểm tra thêm Recall từng lớp, confusion matrix và lỗi đếm. Chỉ dùng test sau khi chốt model/cấu hình.
- YOLO26x: AdamW, learning rate 0.001, mosaic 0.3; RT-DETR-X: AdamW, learning rate 0.0001, mosaic tắt, loss/matching riêng của Transformer. Không áp dụng loss `cls/box/dfl` của YOLO cho RT-DETR.
- AMP mặc định tắt cho hai ứng viên để ưu tiên ổn định số học. Cấu hình 2048 px, batch 1 cần nhiều tài nguyên; khuyến nghị GPU CUDA/Colab. Nếu hết bộ nhớ, giảm batch trước; mọi thay đổi độ phân giải hoặc cấu hình phải được chọn trên validation và ghi vào hồ sơ run.
- Hai notebook mặc định tắt `RUN_TRAIN`, `RUN_TEST`, `RUN_PREDICT`; trọng số pretrained chỉ được tải khi bắt đầu train. Bật `RUN_TRAIN=True` để fine-tune, sau đó chốt bằng validation trước khi bật `FINAL_MODEL_SELECTED` và `RUN_TEST`.
- YOLO26x dùng nhánh one-to-many kèm NMS theo lớp cho cấu hình ưu tiên độ chính xác; RT-DETR dùng decoder native NMS-free. Tham số IoU NMS áp dụng cho YOLO11/YOLOv8/YOLO26, không có tác dụng với RT-DETR. `max_det=1000` không tăng số query của RT-DETR hoặc giới hạn nội tại của kiến trúc.

Checkpoint sau huấn luyện:

```text
runs/detect/v3_appearance/yolo26x_lotus_accuracy_v3_crop2048/weights/best.pt
runs/detect/rtdetr_x_lotus_accuracy_v3_crop2048/weights/best.pt
```

Notebook `lotus_yolo_compare.ipynb` hỗ trợ cả bốn mô hình; chọn từ `SELECTED_MODELS` (ít nhất hai) và điều chỉnh `WEIGHTS` nếu run có hậu tố. Chỉ chạy khi tất cả checkpoint đã chọn có sẵn. Bảng/ảnh so sánh tự tăng theo số model. Registry và loader chung ở [scripts/lotus_models.py](scripts/lotus_models.py) chọn đúng `YOLO` hoặc `RTDETR`, kể cả snapshot đổi tên thành `weights_used.pt`.

Đây là quá trình tìm cấu hình có chất lượng tốt cho đề tài: các mô hình mới dùng số epochs và siêu tham số khác baseline. Không quy chênh lệch kết quả hoàn toàn cho kiến trúc; muốn nghiên cứu công bằng phải kiểm soát ngân sách và lặp nhiều seed. Model lớn không khắc phục được thiếu dữ liệu nhiều hạt hoặc nhãn chưa chắc chắn.

## Dự đoán ảnh và video

- `lotus_yolo_test_single.ipynb`: chọn `test_file`, checkpoint; xem bbox và đối chiếu JSON cùng tên nếu hợp lệ.
- `lotus_yolo_predict_test.ipynb`: chạy cả thư mục ảnh; lưu ảnh bbox, nhãn, thống kê và bản sao checkpoint trong `runs/predict`.
- `lotus_yolo_video_test.ipynb`: chọn checkpoint v3, bật `RUN_VIDEO=True`; xử lý streaming video trong `dataset/mp4`, lưu kết quả tại `runs/video`. Số box theo frame không phải số hạt duy nhất trong video hay độ chính xác.

Checkpoint mặc định sau train:

```text
runs/detect/v3_appearance/yolo11n_lotus_appearance_v3_crop2048/weights/best.pt
runs/detect/v3_appearance/yolov8n_lotus_appearance_v3_crop2048/weights/best.pt
```

Nếu run có hậu tố, cập nhật `WEIGHTS`/`RUN_DIR` tương ứng. Các notebook ảnh yêu cầu checkpoint thật đã train; không tự thay bằng model pretrained COCO. Đầu ra dùng trực tiếp `result.boxes` và hậu xử lý native của kiến trúc; không tự đổi nhãn bằng màu hay gộp/tách bbox sau dự đoán.

## Gán nhãn cục bộ

```bash
.venv/bin/python scripts/lotus_annotator.py --folder dataset/test
# Hoặc nhấp đúp launcher macOS:
./annotate.command
```

Giao diện mở tại `http://127.0.0.1:8765`. Nhãn lưu cạnh ảnh. Phím `1/2/3` chọn lớp, `S` hoặc `⌘S` lưu, `←/→` chuyển ảnh, `⌘Z` hoàn tác, `Delete` xóa bbox, `G` bật/tắt lưới. Có thể dùng `lotus_bbox_annotation.ipynb` với cùng định dạng JSON.

Đối với 3 cặp nhãn bất đồng, mở `dataset/temp/duplicate_review`, duyệt lại toàn bộ bbox rồi đưa một bản chuẩn của mỗi cặp về test. Ba ảnh trong `dataset/temp/test_pending` cần gán nhãn trước khi dùng. Lịch sử di chuyển nằm trong `dataset/reorganization.json`.

## Google Colab

Hai notebook train hỗ trợ `DATA_SOURCE='repo'`: chọn GPU, kiểm tra `REPO_URL`, `REPO_REF` rồi chạy từ đầu. Cần đẩy ảnh, annotation và `scripts/lotus_dataset.py` mới lên repo trước khi clone. Repo private dùng tên Colab Secret qua `GITHUB_TOKEN_SECRET`; không ghi token vào notebook. Checkout có sẵn không tự pull/ghi đè. Commit thực tế được ghi vào hồ sơ thí nghiệm; nên chọn phiên bản repo cố định cho các lượt so sánh. Lưu checkpoint và artifact khỏi `/content` trước khi runtime bị xóa.

## Kiểm tra pipeline

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Các kiểm tra bao phủ cách ly test, thay đổi nhãn nguồn, dữ liệu dư trong export, group trùng qua test, điều kiện ảnh âm tính và API suy luận native của YOLO26x/RT-DETR-X với trọng số ngẫu nhiên. Kiểm tra API không đo độ chính xác mô hình. Khả năng tái lập còn phụ thuộc môi trường thư viện/phần cứng; cần lưu môi trường và artifact cùng mỗi thí nghiệm.

## Dùng dữ liệu đã xử lý từ GitHub trên Colab/Kaggle

Repo cung cấp sẵn `dataset_processed/2048/` (nguồn xử lý và JSON, khoảng 660 MB) và `yolo_dataset_v3_crop2048/` (415 train / 104 validation / 102 test, khoảng 635 MB trên đĩa). Đây là dữ liệu dùng chung cho YOLO11, YOLOv8, YOLO26 và RT-DETR; không tạo lại một bộ riêng cho từng model. Cache quét `*.cache` và trọng số model không được đưa vào repo.

Sau khi clone bản repo mới, chạy cell “Tiền xử lý và giữ nguyên split” như bình thường: helper kiểm tra hash ảnh/nhãn gốc, ảnh xử lý và export, xác nhận split rồi sửa `data.yaml` theo đường dẫn runtime. Không decode toàn bộ ảnh gốc để chia lại và không crop/resize lại. Kiểm tra trên máy local mất khoảng 2 giây; thời gian clone và tốc độ đĩa trên Colab/Kaggle có thể khác. Nếu cache thiếu, helper tạo phần còn thiếu; nếu dữ liệu đã thay đổi, helper báo lỗi thay vì dùng nhãn cũ.

Notebook YOLO26 đã được cập nhật từ các commit Colab mới nhất trước khi bổ sung cache. Checkout Colab cũ không tự pull để tránh ghi đè công việc đang làm; hãy dùng checkout mới/đổi `REPO_DIR` khi cần lấy phiên bản này.

Các lượt chạy đã được gom theo phiên bản trong `runs/detect`; xem [bảng nhóm phiên bản](runs/detect/README.md). `runs/detect/latest` trỏ tới `v6_hardneg` (nhập từ `runs 7`). Notebook suy luận ưu tiên checkpoint v6; compare mặc định chọn YOLO11n, YOLOv8n, YOLO26x. Notebook train tiếp tục ghi vào nhóm `v6_hardneg`.

Bản sửa immature→mature: xem mục 5b của notebook khoa học. Mã nguồn v7 không còn điều chỉnh saturation/gamma theo nhãn; validation báo thêm lỗi hai chiều, precision/F1 từng lớp và macro-F1 tại điểm vận hành. Không tự sửa nhãn hoặc checkpoint cũ.
