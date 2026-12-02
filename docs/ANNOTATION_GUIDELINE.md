# ANNOTATION_GUIDELINE — Vehicle Detection (Phase 01, Bước 02)

Mục tiêu: hai người gán nhãn đọc tài liệu này phải gán **giống nhau** cho cùng một ảnh.
Định dạng YOLO: `class_id x_center y_center width height`, tọa độ chuẩn hóa về [0, 1].

## 1. Định nghĩa class

| ID | Class | Gồm | Không gồm |
|---|---|---|---|
| 0 | **Bike** | Xe máy, xe tay ga, xe máy điện. **Box bao cả xe lẫn người ngồi trên xe**, đúng như dữ liệu gốc. | Xe đạp, người đi bộ dắt xe (đưa vào danh sách cần xem lại). |
| 1 | **Car** | Ô tô con ≤ 9 chỗ: sedan, SUV, hatchback, MPV, taxi. | Bán tải (→ Truck), xe 16 chỗ (→ Bus). |
| 2 | **Bus** | Xe buýt, xe khách, minibus ≥ 16 chỗ. | Xe van chở hàng (→ Truck). |
| 3 | **Truck** | Xe tải nhỏ, tải lớn, container, bán tải, xe van chở hàng, xe ba gác máy. | — |
| 4 | **Helmet** | Mũ bảo hiểm **đang đội trên đầu** người trên xe máy; box bao phần mũ nhìn thấy. | Mũ treo trên xe, mũ vải/nón lá (không phải mũ bảo hiểm). |

## 2. Quy tắc box

| Tình huống | Quy tắc |
|---|---|
| Che khuất (occlusion) | Gán **phần nhìn thấy**, không đoán phần bị che. Gán nếu nhìn thấy ≥ 30% đối tượng. |
| Cắt mép ảnh (truncated) | Box dừng ở mép ảnh, không vượt ra ngoài [0, 1]. |
| Đối tượng rất nhỏ | Gán nếu cạnh nhỏ ≥ 8 px trên ảnh 640; nhỏ hơn thì bỏ qua cho mọi ảnh, để nhất quán. |
| Phân vân Car/Truck, Bus/Truck | Không đoán: thêm vào `reports/manual_review.csv` với lý do `ambiguous_class`. |
| Phản chiếu, ảnh trên biển quảng cáo | Không gán. |
| Box trùng | Không có 2 box cùng class với IoU > 0.9 trên cùng đối tượng. |

## 3. Quy trình soát nhãn

1. Script `src/phase2_data_engineering.py` tìm lỗi tự động (box trùng, box quá nhỏ/lớn, tỷ lệ cạnh bất
   thường, xung đột Car/Truck/Bus IoU > 0.7, Helmet không gần Bike nào) → `reports/annotation_errors.csv`.
2. Ảnh có lỗi nặng hoặc ≥ 3 cảnh báo, và ảnh không có đối tượng → `reports/manual_review.csv`
   (`status = pending`). Người rà điền `reviewer`, `decision`.
3. **Không tự xóa nhãn** chỉ vì model dự đoán khác ground truth. Chỉ sửa tự động lỗi chắc chắn:
   box trùng tuyệt đối và box vượt mép.
4. Mọi thay đổi nhãn tạo phiên bản dataset mới và ghi vào `changelog` trong `dataset_manifest.json`.

## 4. Ngoại lệ đã biết của dataset gốc: Helmet gán không đầy đủ

Kiểm tra cho thấy chỉ các họ ảnh từ bộ dữ liệu mũ bảo hiểm (`BikesHelmets*`, `train*`, `test*`, `val*`,
ảnh số) và một phần camera camgtlhp554/555 có gán Helmet. Các camera khác có mũ nhìn rõ nhưng không gán.

Quyết định:

- Mỗi ảnh có cờ `helmet_annotated` trong `dataset_manifest.json` (thuộc họ ảnh mũ bảo hiểm **hoặc** đã có
  ≥ 1 nhãn Helmet).
- **Val/test:** giữ nguyên nhãn gốc. Helmet chỉ được đo trên tập con `helmet_annotated`, các class xe đo trên
  toàn bộ tập.
- **Train (dataset v2):** thêm nhãn Helmet nháp do một model chỉ phát hiện Helmet tạo ra, với ngưỡng chọn
  sao cho precision ≥ 0.90 trên val. Danh sách đầy đủ ở `reports/helmet_pseudo_labels.csv` để người rà.
- Xe máy ở xa không được gán Bike là lỗi đã biết, **chưa sửa**. Nó làm recall Bike đo được ở khoảng cách
  xa thấp hơn thực tế và làm precision đo được thấp hơn.
