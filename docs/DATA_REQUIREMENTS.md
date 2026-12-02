# DATA_REQUIREMENTS — Vehicle Detection (Phase 01, Bước 01 & 03)

## 1. Bài toán (Bước 01)

| Mục | Định nghĩa |
|---|---|
| Loại bài toán | **Object Detection**, không phải Image Classification: một ảnh có nhiều đối tượng, mỗi đối tượng cần vị trí. |
| Input | Ảnh hoặc frame video từ camera giao thông (RGB, dataset đang ở 640×640). |
| Output | Với từng đối tượng: `class`, `bounding box` (x_center, y_center, w, h chuẩn hóa), `confidence`. |
| Class | `0 Bike` · `1 Car` · `2 Bus` · `3 Truck` · `4 Helmet` |
| Người dùng app | Cán bộ quản lý giao thông/đô thị cần đếm lưu lượng theo loại xe tại nút giao và theo dõi xu hướng đội mũ bảo hiểm. |
| Phạm vi | Camera cố định ở nút giao tại Việt Nam, ngày và đêm. Không phải hệ thống xử phạt. |

**Lưu ý về Helmet.** Helmet không phải phương tiện mà là đối tượng phụ. Chỉ phát hiện `Bike` và `Helmet`
**không đủ** để kết luận ai vi phạm: một xe có thể chở 2–3 người, mũ có thể bị che, và cần ghép mũ với
đúng người. App chỉ báo **chỉ số tham khảo** `Helmet / Bike`, không kết luận vi phạm.

## 2. Nguồn dữ liệu

| Mục | Giá trị |
|---|---|
| Dataset gốc | TRAFFIC DETECTION v3, Roboflow Universe, export 17/02/2026 |
| URL | https://universe.roboflow.com/traffic-detection-v1tnm/traffic-detection-5wqa9/dataset/3 |
| License | CC BY 4.0 (được dùng lại, phải ghi nguồn) |
| Kích thước | 9.995 ảnh, 63.586 box, tất cả 640×640 (Roboflow đã resize kiểu *stretch*) |
| Thứ tự class gốc | `Bike, Bus, Car, Helmet, Truck` → đã remap về quy ước dự án ở trên |

## 3. Yêu cầu độ đa dạng (Bước 03) và hiện trạng đo được

Đo bằng `src/phase2_data_engineering.py` → `reports/audit_summary.json`.

| Điều kiện | Yêu cầu | Hiện trạng | Đánh giá |
|---|---|---|---|
| Ban ngày | Đa số | 7.593 ảnh độ sáng TB ≥ 90 | Đủ |
| Ban đêm / thiếu sáng | ≥ 10% | 876 ảnh < 60 + 1.526 ảnh 60–90 (≈ 24%) | Đủ |
| Mưa, thời tiết xấu | Có | Không có nhãn thời tiết; thấy vài ảnh đường ướt khi xem tay | **Thiếu, chưa đo được** |
| Ùn tắc, che khuất | Có | 368 ảnh ≥ 20 box; camgtlhp555 trung bình 12 box/ảnh | Đủ |
| Đối tượng nhỏ (< 32×32 px) | Có | 3.035 box nhỏ trên 1.752 ảnh | Đủ |
| Ngược sáng | Có | Không có nhãn; chưa đo | **Chưa đo được** |
| Nhiều góc camera | ≥ 5 camera | 10 camera cố định + ảnh crop/Internet | Đủ, nhưng lệch: camgtlhp555 chiếm 35% |
| Xe máy sát nhau, che khuất | Bắt buộc với VN | 46.504 box Bike, nhiều ảnh dày đặc | Đủ |

## 4. Rủi ro dữ liệu đã phát hiện

1. **Thiếu nhãn Helmet có hệ thống.** Nhiều camera (namha557, namha556, hubbacninh, hoaphu…) có hàng nghìn
   xe máy, người đội mũ nhìn rõ, nhưng 0 nhãn Helmet. → xử lý ở `ANNOTATION_GUIDELINE.md` §4.
2. **Xe máy ở xa thường không được gán.** Ảnh hưởng recall đo được của Bike ở khoảng cách xa.
3. **Rò rỉ trong split gốc của Roboflow.** 127 ảnh gốc xuất hiện ở ≥ 2 split; 590 cặp gần trùng (pHash)
   nằm khác split. Split gốc bị bỏ, chia lại theo nguồn.
4. **Mất cân bằng class.** Bike 46.504 box, Bus chỉ 1.190 box.
5. **Biển số xe đọc được** trong nhiều ảnh, và tên file chứa biển số. Ảnh đưa vào `docs/` phải làm mờ.

## 5. Tiêu chí dùng được của app (đặt trước khi train)

- Trên tập test giữ riêng, với ngưỡng chọn trên val: **recall Bike ≥ 0.80 và recall Car ≥ 0.80**
  (đếm sót xe làm sai lưu lượng), **mAP50 các class xe ≥ 0.70**.
- Helmet: recall ≥ 0.70 trên ảnh test *có gán Helmet*. Chỉ là mục tiêu phụ.
- Báo riêng kết quả trên **camera chưa từng thấy** (hubbacninh). Kết quả tốt trên camera đã thấy mà kém
  trên camera mới thì chưa đủ để triển khai.
