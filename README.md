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

Bộ dữ liệu hiện tại gồm các ảnh thô định dạng `.heic` (tổng dung lượng ~694 MB), chụp hạt sen nguyên vỏ trên nền sáng phẳng và đã được phân thư mục sơ bộ theo lớp:

| Thư mục / Vị trí | Nhãn tương ứng | Quy ước tên file | Số lượng file | Ghi chú hiện trạng |
| :--- | :--- | :--- | :---: | :--- |
| `dataset/immature/` | Sen lụa (`immature`) | `immature_0001.heic` – `immature_0211.heic` | 211 | Đã chuẩn hóa tên file |
| `dataset/mature/` | Sen già (`mature`) | `mature_0001.heic` – `mature_0336.heic` | 336 | Có 99 cặp ảnh trùng mã băm MD5 (237 ảnh duy nhất), chưa xóa |
| `dataset/overripe/` | Sen đen (`overripe`) | `overripe_0001.heic` – `overripe_0122.heic` | 122 | Đã chuẩn hóa tên file |
| `dataset/IMG_4131..4134.HEIC` | *Chưa phân loại* | `IMG_4131.HEIC` – `IMG_4134.HEIC` | 4 | Ảnh lẻ ở thư mục gốc chờ kiểm tra & phân lớp |
| **Tổng cộng** | | | **673** | **574 ảnh duy nhất theo MD5** |

> **Lưu ý về Git:** Để tránh đẩy ~700 MB dữ liệu nhị phân vào lịch sử Git, `.gitignore` được cấu hình bỏ qua toàn bộ file ảnh trong `dataset/` nhưng vẫn giữ nguyên cấu trúc thư mục thông qua các file `.gitkeep`.

---

## 4. Cấu trúc thư mục dự án

```text
lotus/
├── dataset/
│   ├── immature/        # Ảnh lớp sen lụa (immature_0001.heic .. immature_0211.heic)
│   │   └── .gitkeep
│   ├── mature/          # Ảnh lớp sen già (mature_0001.heic .. mature_0336.heic)
│   │   └── .gitkeep
│   ├── overripe/        # Ảnh lớp sen đen (overripe_0001.heic .. overripe_0122.heic)
│   │   └── .gitkeep
│   └── IMG_413*.HEIC    # 4 ảnh lẻ chưa phân loại
├── .gitignore           # Cấu hình loại trừ ảnh dataset, cache Python & trọng số mô hình
├── requirements.txt     # Danh sách các thư viện Python phụ thuộc
└── README.md            # Tài liệu mô tả dự án
```

---

## 5. Lộ trình triển khai tiếp theo

1. **Làm sạch & tiền xử lý dữ liệu:**
   - Rà soát, phân loại 4 ảnh lẻ ở gốc `dataset/` và loại bỏ 99 bản sao trùng lặp trong `dataset/mature/` trước khi chia tập train/val/test (tránh rò rỉ dữ liệu *data leakage*).
   - Chuyển đổi định dạng ảnh từ `.heic` sang `.jpg` để tương thích trực tiếp với các công cụ gán nhãn và thư viện thị giác máy tính (OpenCV, PyTorch, Ultralytics).
2. **Gán nhãn đối tượng (Object Annotation):**
   - Khoanh vùng Bounding Box từng hạt sen trong ảnh (sử dụng Roboflow / CVAT / Label Studio) theo 3 nhãn `immature`, `mature`, `overripe` (lưu ý các ảnh có nhiều hạt thuộc nhiều độ chín khác nhau trong cùng một khung hình).
3. **Huấn luyện & Đánh giá mô hình:**
   - Chia dữ liệu theo tỷ lệ chuẩn (ví dụ `70% train / 20% val / 10% test`).
   - Huấn luyện các kiến trúc Object Detection (như họ YOLO) và đánh giá qua các chỉ số `Precision`, `Recall`, `mAP@0.5` và `mAP@0.5:0.95`.
