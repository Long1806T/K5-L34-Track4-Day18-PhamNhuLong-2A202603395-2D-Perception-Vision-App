# Traffic Counter VN — đếm lưu lượng xe theo loại tại nút giao thông Việt Nam

## 1. Ý tưởng

**App làm gì.** Nhận ảnh chụp định kỳ hoặc video từ camera cố định tại nút giao, phát hiện 5 class
`Bike, Car, Bus, Truck, Helmet`. Từ đó app đếm xe theo loại, quy đổi ra mức tải PCU (xe con tương đương) và
bật cảnh báo **ÙN TẮC** khi mức tải vượt ngưỡng trong N frame liên tiếp. App cũng báo chỉ số tham khảo
`Helmet / Bike`.

**Cho ai.** Cán bộ quản lý giao thông và đô thị cần số liệu lưu lượng theo loại phương tiện mà không phải
đếm tay từ video. Đây không phải hệ thống xử phạt: phát hiện Bike và Helmet không đủ để kết luận một người cụ
thể vi phạm (xe chở nhiều người, mũ bị che…).

**Con số "dùng được", đặt trước khi train** (xem [docs/DATA_REQUIREMENTS.md](docs/DATA_REQUIREMENTS.md)):

- Trên test, với ngưỡng chọn trên val: **recall Bike ≥ 0.80 và recall Car ≥ 0.80**. Đếm sót xe làm sai trực
  tiếp số lưu lượng.
- **mAP50 trung bình 4 class xe ≥ 0.70.**
- Phụ: recall Helmet ≥ 0.70 trên ảnh test có gán Helmet.
- Báo riêng kết quả trên camera **chưa từng thấy khi train** (hubbacninh).

## 2. Dữ liệu (data card)

**Nguồn.** Toàn bộ ảnh và nhãn gốc là **tải về**: *TRAFFIC DETECTION v3*, Roboflow Universe
(https://universe.roboflow.com/traffic-detection-v1tnm/traffic-detection-5wqa9/dataset/3), **license CC BY 4.0**.
Bộ gốc có 9.995 ảnh 640×640 (Roboflow đã resize kiểu stretch) và 63.586 box. Ảnh đến từ khoảng 10 camera giao
thông cố định ở Việt Nam (camgtlhp555, namha557, namha556, hoaphu554/555, kdcbenloi555, hubbacninh…), cộng ảnh
crop và một bộ ảnh mũ bảo hiểm.

**Phần tôi tự làm: tuyển chọn, kiểm định và chia lại dữ liệu.** Tôi không chụp ảnh mới. Pipeline nằm trong
`src/`, mọi báo cáo nằm trong [reports/](reports/).

| Bước | Việc đã làm | Kết quả |
|---|---|---|
| Quy chuẩn | Viết [ANNOTATION_GUIDELINE.md](docs/ANNOTATION_GUIDELINE.md); đổi class về `0 Bike, 1 Car, 2 Bus, 3 Truck, 4 Helmet` (bộ gốc là `Bike, Bus, Car, Helmet, Truck`) | — |
| Kiểm kê, cấu trúc | `src/phase2_data_engineering.py` | 0 ảnh hỏng, 0 nhãn sai định dạng, 0 class ngoài phạm vi, 105 ảnh không có đối tượng |
| Trùng lặp | MD5 + tên ảnh gốc + pHash 64-bit (≤ 4 bit khác) | 216 bản export trùng của cùng một ảnh gốc (đã bỏ); 1.372 cặp gần trùng |
| Rò rỉ trong split gốc | So tên gốc và pHash giữa các split | **127 ảnh gốc nằm ở ≥ 2 split, 590 cặp gần trùng nằm khác split** → bỏ split của Roboflow |
| Chất lượng nhãn | Heuristic: box trùng, box quá nhỏ/lớn, tỷ lệ cạnh bất thường, xung đột Car/Truck/Bus, Helmet không gần Bike | 793 cảnh báo ([annotation_errors.csv](reports/annotation_errors.csv)), 151 ảnh vào [manual_review.csv](reports/manual_review.csv); chỉ sửa tự động 1 box trùng |
| Phát hiện lớn | Xem ảnh vẽ nhãn | **Helmet bị thiếu nhãn có hệ thống**: namha557, namha556, hubbacninh… có mũ nhìn rõ nhưng 0 nhãn Helmet. Xe máy ở xa cũng hay không được gán |

**Phân bố instance (sau làm sạch).** Bike 46.296 · Car 8.047 · Bus 1.187 · Truck 2.944 · Helmet 4.629. Mất cân
bằng mạnh: Bus ít hơn Bike khoảng 39 lần.

**Chia train / val / test theo nguồn** (`src/phase3_build_dataset.py`, seed 42):

- Nhóm = **camera + ngày + giờ ghi hình**. Ảnh gần trùng (pHash) được gộp chung nhóm bằng union-find, và cả nhóm
  luôn nằm trong một split. Được 1.293 nhóm.
- Camera **hubbacninh (378 ảnh, nhiều cảnh đêm) chỉ nằm trong test**, để đo khả năng chạy trên camera mới.
- Phần còn lại được chia bằng cách thử 4.000 cách phân nhóm ngẫu nhiên, chọn cách sát 70/15/15 nhất về số
  ảnh và số instance từng class.

| Split | Ảnh | Nhóm | Bike | Car | Bus | Truck | Helmet |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 6.835 | 893 | 31.980 | 4.245 | 665 | 2.084 | 3.111 |
| valid | 1.550 | 194 | 8.157 | 983 | 133 | 519 | 816 |
| test | 1.394 | 206 | 6.159 | 2.819 | 389 | 341 | 702 |

Kiểm tra rò rỉ sau khi chia, ghi trong `dataset_manifest.json`: **0** nhóm, **0** tên ảnh gốc và **0** cặp
gần trùng nằm ở hai split khác nhau. Dataset được đóng băng thành `Vehicle_Detection_Dataset_v1/`, kèm
`data.yaml`, manifest (MD5 từng ảnh) và [reports/cleaning_report.json](reports/cleaning_report.json).

**Quy ước đo Helmet.** Vì Helmet thiếu nhãn ở nhiều camera, Helmet chỉ được đo trên ảnh có cờ
`helmet_annotated` (thuộc bộ ảnh mũ bảo hiểm hoặc đã có ≥ 1 nhãn Helmet): 199 ảnh val và 218 ảnh test. Các class
xe được đo trên toàn bộ tập.

**Soát nhãn test.** Công cụ rà tay chạy cục bộ: `python src/review_test_labels.py`.

- Duyệt từng ảnh test; 83 ảnh có cảnh báo audit được ưu tiên lên trước.
- Thao tác: xác nhận đúng, xóa box, đổi class, thêm box thiếu bằng 2 click, đánh dấu cần xem lại.
- Cố ý không dùng model để gợi ý, tránh nhìn trộm test.
- Quyết định lưu ở `reports/test_label_review.csv`. Lệnh `--apply` ghi nhãn đã sửa, sao lưu nhãn gốc và nâng
  dataset lên v1.1 kèm changelog.

Ví dụ lỗi tìm được ngay ảnh đầu: một box Helmet rộng gấp khoảng 3 lần chiếc mũ, bao cả thân người.

**Chưa rà tay ảnh nào trước hạn nộp (0/1.394).** Số liệu test ở mục 4 dùng nhãn gốc của Roboflow sau bước làm
sạch tự động. Đây là giới hạn của phép đo, đã ghi ở mục 4.

**Riêng tư.** Ảnh camera có biển số đọc được, và tên file gốc chứa biển số. Repo **không** chứa ảnh dataset
(`.gitignore`); người chạy lại tải từ link Roboflow. Mọi ảnh trong `docs/` (ảnh lỗi, demo) đã được làm mờ nửa
dưới box xe (vùng biển số) và che dải thời gian/OSD camera.

## 3. Model và train

- **Bài toán:** object detection, 5 class.
- **Model:** fine-tune **YOLO11n** từ trọng số COCO pretrained của Ultralytics. Lý do chọn: rẻ nhất trong họ
  YOLO11, chạy thời gian thực trên laptop/edge, và một app đếm xe từ camera cố định không cần model lớn mới
  hữu ích. Không so sánh với YOLO11s: một lần train YOLO11s 100 epoch trên máy này mất 3–4 giờ, vượt thời gian
  làm bài.
- **Cấu hình:** `epochs=100`, `patience=20` (dừng sớm theo val), `imgsz=640` (đúng kích thước ảnh gốc),
  `batch=12`, `optimizer=SGD`, `lr0=0.01`, `seed=42`, `deterministic=True`, `amp=True`.
- **Augmentation, chỉ áp dụng cho train:** lật ngang 0.5, không lật dọc (xe không lộn ngược), xoay ±5°, HSV
  (h 0.015, s 0.6, v 0.4) để mô phỏng ngày/đêm và ngược sáng, scale 0.5, translate 0.1, mosaic 1.0 (tắt 10 epoch
  cuối). Val và test không bị augment.
- **Nơi train:** laptop Lenovo LOQ, RTX 5050 Laptop 8 GB, Windows 11, Ultralytics 8.4.153, PyTorch 2.14 + CUDA 13.
  YOLO11n mất khoảng 76 s/epoch với 2 dataloader worker.
  - Lúc 12:45, ở epoch 71, quá trình train bị dừng vì Windows hết bộ nhớ ảo (paging file).
  - Train được **resume từ `last.pt`** của Ultralytics; mọi tham số giữ nguyên theo `args.yaml`, chỉ đổi số
    dataloader worker. Thử `workers=0` thì quá chậm (khoảng 210 s/epoch), nên dừng ở epoch 74 và resume tiếp
    với `workers=2`; dừng thêm một lần ở epoch 81 để chuyển tiến trình ra ngoài VS Code.
  - Mỗi lần resume đều tiếp tục từ checkpoint của epoch đã hoàn tất. Toàn bộ sự cố có trong `logs/pipeline.log`
    và `logs/train_v1_yolo11n_e100_b12.log`.
- **Lệnh:** `bash scripts/run_all.sh` (train → liệt kê lỗi trên val → chọn ngưỡng trên val → đo test → demo).
- **Log:** [docs/train-log.csv](docs/train-log.csv) (`results.csv` của YOLO11n), cùng
  [docs/train-logs/v1_yolo11n_e100_b12/](docs/train-logs/v1_yolo11n_e100_b12/) gồm `args.yaml`, đường cong và
  confusion matrix.

**Kết quả trên VALID** (Helmet đo trên ảnh val có gán Helmet). Nguồn: [docs/val-comparison.json](docs/val-comparison.json).

| Model | Epoch tốt nhất | mAP50 | mAP50-95 | AP50 Bike | AP50 Car | AP50 Bus | AP50 Truck | AP50 Helmet | Ngưỡng chọn trên val |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n | 81 / 100 | 0.878 | 0.705 | 0.982 | 0.962 | 0.874 | 0.941 | 0.633 | 0.55 |

Nếu đo theo cách mặc định của Ultralytics (Helmet cũng đo trên toàn bộ val, kể cả ảnh không gán Helmet):
mAP50 = 0.811, mAP50-95 = 0.677. Con số này thấp hơn vì model bị phạt khi tìm ra mũ không có nhãn.

**Chọn checkpoint:** `best.pt` của Ultralytics, tức epoch có fitness cao nhất trên val (Ultralytics 8.4: fitness = mAP50-95 trung bình
các class, tính trên toàn bộ val).

**Chọn ngưỡng:** ngưỡng confidence có F1 trung bình 4 class xe cao nhất trên val (quét 0.10–0.75). App đếm lưu
lượng nên đếm sót và đếm thừa đều làm sai số như nhau. Checkpoint được chép sang `models/final.pt`, ngưỡng lưu ở
`models/conf.txt`.

**Lỗi trên val** (trước khi đụng tới test): [docs/val-errors/v1_yolo11n_e100_b12/](docs/val-errors/v1_yolo11n_e100_b12/)
gồm `errors.csv` (từng lỗi), `summary.json` và ảnh lỗi. Ở ngưỡng 0.55 có 2.025 lỗi:

- 1.411 lỗi sót, trong đó **705 là Helmet** và 535 là Bike;
- 538 lỗi báo nhầm, chủ yếu Bike (465);
- 76 lỗi nhầm class.

71% số lỗi nằm ở camgtlhp555, camera đông xe máy nhất. Hai điểm yếu đã thấy trên val trước khi đo test là Helmet
và xe máy chen chúc.

## 4. Đo trung thực

Test (1.394 ảnh) chỉ được dùng **một lần**, sau khi đã chốt model và ngưỡng trên val. Lệnh:
`python src/evaluate.py test --weights models/final.pt`. Log: [docs/test-metrics.txt](docs/test-metrics.txt).

Kết quả test: mAP50 (4 class xe) = 0.850

Ngưỡng 0.55 được chọn trên val. Tại ngưỡng này:

- **Recall Bike = 0.844 và recall Car = 0.881**, cả hai đạt mục tiêu ≥ 0.80.
- mAP50 trung bình 4 class xe = 0.850, đạt mục tiêu ≥ 0.70.
- **Helmet không đạt:** recall 0.152, mục tiêu là 0.70.

| Class | P @0.55 | R @0.55 | AP50 | AP50-95 | Box nhãn | Mục tiêu |
|---|---:|---:|---:|---:|---:|---|
| Bike | 0.934 | 0.844 | 0.958 | 0.748 | 6.159 | R ≥ 0.80 ✅ |
| Car | 0.927 | 0.881 | 0.962 | 0.772 | 2.819 | R ≥ 0.80 ✅ |
| Bus | 0.833 | 0.308 | 0.542 | 0.380 | 389 | — (kém, xem lỗi 3) |
| Truck | 0.933 | 0.900 | 0.939 | 0.850 | 341 | — |
| Helmet (218 ảnh có gán) | 0.892 | 0.152 | 0.601 | 0.290 | 702 | R ≥ 0.70 ❌ |
| **Trung bình 4 class xe** | | | **0.850** | **0.687** | | mAP50 ≥ 0.70 ✅ |

- Trung bình 5 class: mAP50 = 0.800, mAP50-95 = 0.608.
- AP lấy từ Ultralytics (conf 0.001). P/R tính ở ngưỡng 0.55, IoU 0.5, bằng `src/evaluate.py`.
- Tốc độ: 23.8 ms/ảnh tính cả đọc ảnh (42 FPS), trên RTX 5050 Laptop, batch 1.

**Theo tập con** (recall tại ngưỡng 0.55):

| Tập con | Ảnh | Bike | Car | Bus | Truck |
|---|---:|---:|---:|---:|---:|
| Camera đã thấy khi train | 1.016 | 0.901 | 0.917 | 0.670 | 0.916 |
| **Camera chưa thấy (hubbacninh)** | 378 | **0.717** | 0.873 | **0.178** | 0.143 (7 box) |
| Ảnh tối/đêm | 184 | 0.726 | 0.863 | 0.170 | 0.562 (16 box) |

Trên camera mới, recall Bike tụt xuống 0.717, dưới mục tiêu 0.80. Vì vậy app **chưa đủ** để dùng ở một camera chưa
có dữ liệu train nếu không gán thêm dữ liệu cho camera đó.

**Phân tích lỗi.** Ảnh lấy từ test, đã làm mờ biển số. Màu khung: xanh lá = nhãn gốc, vàng = bỏ sót, đỏ = báo nhầm,
tím = nhầm class. Sáu ảnh nhiều lỗi nhất (mỗi nguồn tối đa 2 ảnh) nằm trong [docs/errors/](docs/errors/).

**Lỗi 1: Bus nhìn từ trên cao bị sót hoặc bị gọi là Car.**

![Lỗi 1: bến xe nhìn từ trên cao](docs/errors/error_01.jpg)

Ảnh bến xe chụp từ trên cao (họ ảnh `Image`, ảnh Internet): 19 Bus bị sót, 5 Bus bị nhận thành Car, 3 box Bus báo
nhầm. Nguyên nhân: góc nhìn nóc xe rất khác camera đường phố, vốn chiếm đa số khi train, và Bus là class hiếm
(665 box train). Xe đỗ sát nhau, che khuất nhau nên khó tách box.

**Lỗi 2: mũ bảo hiểm nhìn rõ nhưng bị sót hàng loạt.**

![Lỗi 2: Helmet bị sót trên camgtlhp555](docs/errors/error_02.jpg)

camgtlhp555, ban ngày, xe máy dày đặc: 20 Helmet bị sót dù mũ nhìn rõ. Nguyên nhân chính nằm ở **dữ liệu**, không
phải model. Phần lớn ảnh camera dùng để train có mũ nhưng không gán Helmet (mục 2), nên model học coi mũ là nền và
cho điểm thấp. AP50 của Helmet vẫn là 0.60, nghĩa là thứ tự điểm còn dùng được, nhưng ở ngưỡng 0.55 (chọn cho các
class xe) recall chỉ còn 0.15.

Ảnh này cũng có 4 box Bike báo nhầm. Xe bị che khuất nên model chỉ khoanh phần nhìn thấy; IoU với nhãn dưới 0.5,
nên mỗi xe như vậy bị tính thành một lỗi báo nhầm cộng một lỗi sót.

**Lỗi 3: camera mới ban đêm, sót xe máy, Bus nhỏ bị gọi là Car.**

![Lỗi 3: hubbacninh ban đêm](docs/errors/error_05.jpg)

hubbacninh (chưa từng thấy khi train), ban đêm:

- 4 Bike bị sót: người đi sát nhau, nằm sát cột ảnh mà camera tự chèn lên hình;
- 3 Car ở xa bị sót;
- 1 Bus bị gọi là Car.

Tôi kiểm tra thêm toàn bộ 286 box Bus của camera này ([docs/bus-error-analysis.json](docs/bus-error-analysis.json)):
chỉ 51 box được nhận đúng, **117 box bị nhận thành Car**, 118 box không có dự đoán nào. Box Bus ở camera này nhỏ:
cạnh trung vị 46 px, so với 249 px ở các camera đã thấy. Phần lớn là xe khách hoặc minibus ở xa, nơi ranh giới
Car/Bus mơ hồ (đúng trường hợp `ambiguous_class` trong quy chuẩn gán nhãn). Đây là nguyên nhân chính khiến AP50 của
Bus trên test (0.542) thấp hơn nhiều so với val (0.874).

**Giới hạn của phép đo.**

- Nhãn gốc thiếu xe máy ở xa và thiếu Helmet. Một phần "báo nhầm" thực ra là model đúng mà nhãn thiếu, nên
  precision đo được có thể thấp hơn thực tế, và recall chỉ phản ánh những đối tượng đã được gán.
- Test chưa được rà tay từng ảnh.
- Helmet chỉ được đo trên 218 ảnh, phần lớn từ camgtlhp554/555 và bộ ảnh mũ bảo hiểm.
- Không có ảnh mưa hay ngược sáng được gán riêng, nên không đo được hai điều kiện này.
- Ảnh là frame rời, cách nhau vài giây đến vài phút, nên không đo được độ ổn định tracking trên video liên tục.

## 5. App

`src/app.py` dùng `models/final.pt` và `models/conf.txt`:

- **Đếm theo loại** Bike/Car/Bus/Truck trên từng frame. Với video, app dùng ByteTrack để đếm **số xe duy nhất**
  (theo track ID) thay vì cộng dồn từng frame.
- **Mức tải PCU** = 0.3·Bike + 1·Car + 2.5·Bus + 2.5·Truck. **Cảnh báo ÙN TẮC** bật khi PCU ≥ 6.0 trong 3 frame
  liên tiếp và chỉ tắt khi PCU < 6.0 trong 3 frame liên tiếp, để cảnh báo không chớp theo từng frame
  (`--jam-pcu`, `--jam-frames`).
  - Ngưỡng 6.0 = **phân vị 90 của PCU tính từ nhãn gốc của 7.400 ảnh camera train + val** (trung vị 2.8,
    phân vị 95 là 7.3). Nghĩa là cảnh báo bật khi nút giao đông hơn 90% số lần quan sát. Ngưỡng không chọn
    bằng test.
  - Ngưỡng 12 đặt theo cảm tính lúc đầu đã bị bỏ, vì gần như không bao giờ đạt.
- **Chỉ số Helmet/Bike** chỉ để theo dõi xu hướng, không kết luận vi phạm.
- **Riêng tư:** ảnh xuất ra tự làm mờ nửa dưới box xe (vùng biển số) và chữ overlay màu mà một số camera tự
  in lên hình (hubbacninh in biển số đọc được và một cột ảnh crop biển số). Dải thời gian/OSD trên cùng được
  che bằng bảng số liệu.
- Kết quả từng frame được ghi vào `counts.csv`.
- Có giao diện web Gradio (`--ui`) với tab ảnh và tab video.

**Demo** (`python src/make_demo.py`): hai chuỗi 30 ảnh **test** của một camera, xếp theo giờ chụp như các frame
liên tiếp.

- `docs/demo/camgtlhp555.gif`: nút giao đông xe máy.
- `docs/demo/hubbacninh.gif`: camera chưa từng thấy khi train. 26/30 frame có PCU vượt ngưỡng; cảnh báo chỉ
  bật sau 3 frame liên tiếp vượt ngưỡng, rồi giữ ổn định đến hết chuỗi (đổi trạng thái đúng 1 lần), không chớp
  tắt theo các frame xuống dưới ngưỡng xen kẽ.

Mỗi chuỗi có `*_counts.csv` (số đếm từng frame) và ảnh frame tiêu biểu. Tóm tắt ở `docs/demo/summary.json`.

Demo: docs/demo.gif

Demo được tạo bằng `models/final.pt` với ngưỡng 0.55 chọn trên val (`python src/make_demo.py`). Nhật ký chạy ở
`logs/demo.log`.

**Nhận xét từ demo:** với trọng số 0.3/xe máy, nút giao camgtlhp555 dù chật xe máy (khoảng 9 xe/frame) vẫn chỉ
đạt PCU 2–4, nên không bao giờ bị báo ùn tắc. Một ngưỡng chung cho mọi camera là không phù hợp; cần hiệu chỉnh
ngưỡng theo từng camera (xem mục 7).

## 6. Thử nghiệm thêm (tuỳ chọn)

Không có thử nghiệm so sánh nào hoàn tất trong thời gian làm bài. Hai thử nghiệm đã chuẩn bị nhưng **chưa chạy**,
nên không báo số:

- So sánh YOLO11n với YOLO11s với cùng cấu hình (dừng vì một lần train YOLO11s mất 3–4 giờ trên máy này).
- `src/helmet_pseudolabel.py`: dùng model chỉ phát hiện Helmet để thêm nhãn Helmet nháp cho riêng tập train
  (ngưỡng chọn để precision ≥ 0.90 trên val), tạo dataset v2, rồi so sánh với v1 trên cùng val.

## 7. Hạn chế và bước tiếp

**App sẽ hỏng ở đâu ngoài đời:**

- Camera mới có góc nhìn khác (xem kết quả hubbacninh).
- Mưa và ngược sáng chưa được đo.
- Xe máy ở rất xa hoặc chen chúc, che khuất nhau.
- Phân biệt Bus/Truck/Car với xe van, bán tải, xe khách nhỏ.
- Helmet nhỏ và ở xa.
- Ngưỡng PCU dùng chung cho mọi camera; nút giao toàn xe máy gần như không bao giờ bị báo ùn tắc. Cần hiệu chỉnh ngưỡng theo từng camera.

**Nếu có thêm một tuần:**

1. Rà tay toàn bộ ảnh test và 151 ảnh trong `manual_review.csv`.
2. Gán bổ sung Helmet và xe máy ở xa cho các camera bị thiếu (bắt đầu bằng nhãn nháp từ model, rồi người sửa).
3. Tự quay video liên tục tại một nút giao (xin phép, làm mờ biển số) để đo tracking và đếm qua vạch.
4. Thử `imgsz` 960/1280 cho Helmet và đối tượng nhỏ.
5. Export ONNX/TensorRT để chạy trên thiết bị edge.

## 8. Cách chạy lại

```powershell
# 1. Môi trường (Windows: đặt venv ở đường dẫn ngắn ngoài repo)
$LabVenv = Join-Path $env:TEMP "ai20k-day18"; python -m venv $LabVenv
$LabPython = Join-Path $LabVenv "Scripts\python.exe"
& $LabPython -m pip install -r requirements.txt   # PyTorch có CUDA: cài theo pytorch.org trước
```

```sh
# 2. Dữ liệu: tải bản YOLO của TRAFFIC DETECTION v3 từ
#    https://universe.roboflow.com/traffic-detection-v1tnm/traffic-detection-5wqa9/dataset/3
#    và giải nén vào gốc repo thành thư mục "TRAFFIC DETECTION.v3i.yolo26/"

# 3. Tiền xử lý: audit + dedup + soát nhãn -> reports/ ; làm sạch + chia theo nguồn -> Vehicle_Detection_Dataset_v1/
python src/phase2_data_engineering.py
python src/phase3_build_dataset.py

# 4. Train YOLO11n -> liệt kê lỗi trên val -> chọn ngưỡng trên val -> đo test một lần -> demo
#    (Windows: đặt PY trỏ tới python của venv, ví dụ  PY="$LabPython" bash scripts/run_all.sh)
bash scripts/run_all.sh

#    hoặc từng bước:
python src/train.py --data Vehicle_Detection_Dataset_v1/data.yaml --model yolo11n.pt --name v1_yolo11n_e100_b12 \
    --epochs 100 --batch 12 --lr0 0.01 --optimizer SGD --patience 20 --workers 2
python src/evaluate.py errors --weights runs/v1_yolo11n_e100_b12/weights/best.pt   # lỗi trên VALID
python src/evaluate.py val --weights runs/v1_yolo11n_e100_b12/weights/best.pt      # ngưỡng -> models/conf.txt
cp runs/v1_yolo11n_e100_b12/weights/best.pt models/final.pt
python src/evaluate.py test --weights models/final.pt                                # TEST, chạy một lần

# 5. App
python src/app.py --source path/to/anh_hoac_thu_muc --out out/
python src/app.py --source video.mp4 --out out/
python src/app.py --ui
python src/make_demo.py          # tạo lại docs/demo.gif + docs/demo/ bằng models/final.pt
```

| Thành phần | Đường dẫn |
|---|---|
| Trọng số đã chốt | `models/final.pt` (model gốc ghi trong `models/final_source.txt`) |
| Ngưỡng | `models/conf.txt` |
| Log train | `docs/train-logs/<run>/results.csv` |
| Log val, test | `docs/val-comparison.json`, `docs/test-metrics.txt` |
| Lỗi trên val từng model | `docs/val-errors/<run>/` |
| Dataset đã đóng băng | `Vehicle_Detection_Dataset_v1/` (không commit; tạo lại bằng bước 3, kiểm bằng MD5 trong manifest) |
