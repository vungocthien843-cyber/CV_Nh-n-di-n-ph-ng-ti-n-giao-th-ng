# Nhóm 02 – Nhận diện phương tiện giao thông 

Học phần: Thị giác máy tính. Bài toán: phát hiện 4 loại phương tiện (car, motorcycle, truck, bus) trong ảnh giao thông Việt Nam.

## Cấu trúc

| Thư mục | Nội dung | Mục trong báo cáo |
|---|---|---|
| `Nhom02_Thuc_Nghiem.ipynb` | Toàn bộ thực nghiệm trong một notebook Kaggle: dữ liệu, HOG + SVM, YOLOv8m, YOLO11m, so sánh, phân tích lỗi | 2, 3 |
| `1_phan_tich_du_lieu/` | `eda_dataset.py`: thống kê bộ dữ liệu, tìm ảnh gần trùng, vẽ biểu đồ. Kết quả có sẵn: `eda_stats.json`, `hinh/` | 2.1 |
| `2_huan_luyen_yolo/` | Notebook huấn luyện YOLOv8m và YOLO11m trên Kaggle; `night_augment.py`: hàm mô phỏng ảnh ban đêm | 2.2, 2.3 |
| `3_hog_svm/` | HOG + SVM: notebook Kaggle, mã `hog_svm_vn.py`, mô hình và kết quả trong `results_hog_svm_v3/` | 2.4, 3.2 |
| `4_danh_gia/` | Chấm lại các mô hình đã huấn luyện trên tập test | 3.2 |
| `5_demo/` | Ứng dụng Streamlit: nhận diện trên ảnh tải lên, video + đếm xe (ByteTrack) | 3.3 |
| `yolov8m_night35_result/`, `yolo11m_night35_result/` | Trọng số `best_model/model.pt`, cấu hình, nhật ký, đường cong huấn luyện, `test_results.json` | 3.2 |
| `bao_cao/` | Báo cáo `Nhom 02.pdf` và mã nguồn LaTeX (biên dịch bằng XeLaTeX) | |
| `thuyet_trinh/` | Slide thuyết trình | |
| `Data/` | Nơi đặt bộ dữ liệu (không kèm trong gói) | 2.1 |

## Cài đặt

Cần Python 3.10 trở lên. Nên đặt thư mục ở đường dẫn không có dấu tiếng Việt, vì OpenCV trên Windows không đọc được ảnh ở đường dẫn có dấu.

Mở PowerShell trong thư mục gốc của kho mã:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

**Dữ liệu:** tải bộ *Vietnamese vehicle* phiên bản 3, định dạng YOLOv8 (giấy phép CC BY 4.0) tại
https://universe.roboflow.com/car-classification/vietnamese-vehicle
và giải nén vào `Data/Vietnamese vehicle.v3-2023-02-01-5-31pm.yolov8/`.
Demo không cần bộ dữ liệu, chỉ cần hai file trọng số có sẵn trong kho.

## Chạy

**1. Phân tích dữ liệu**
```powershell
.venv\Scripts\python 1_phan_tich_du_lieu\eda_dataset.py
```

**Chạy toàn bộ thực nghiệm (khuyên dùng, Kaggle, GPU T4 x2)**
Tải `Nhom02_Thuc_Nghiem.ipynb` lên Kaggle, bật Internet, thêm bộ dữ liệu vào Input, sửa biến `DATA` rồi chọn Save & Run All (khoảng 2,5 giờ).

**2. Huấn luyện từng mô hình YOLO (Kaggle, GPU T4 x2)**
Tải notebook lên Kaggle, bật Internet, thêm bộ dữ liệu vào Input, sửa biến `DATA_ROOT` cho đúng đường dẫn rồi chạy lần lượt các ô.
Notebook tự ghép 13 khối mã thành `train_ddp.py` và chạy bằng `torchrun`. Seed cố định bằng 0. Mỗi mô hình mất khoảng 1 giờ.

**3. HOG + SVM**
Chạy `hog_svm_kaggle.ipynb` trên Kaggle (sửa biến `DATA` cho đúng đường dẫn), hoặc chạy trên máy:
```powershell
.venv\Scripts\python 3_hog_svm\hog_svm_vn.py --data "Data\Vietnamese vehicle.v3-2023-02-01-5-31pm.yolov8" --out ket_qua_hog
```

**4. Đánh giá (không cần huấn luyện lại, chạy được trên CPU)**
```powershell
.venv\Scripts\python 4_danh_gia\verify_testset.py V8M
.venv\Scripts\python 4_danh_gia\verify_testset.py Y11M
.venv\Scripts\python 4_danh_gia\cham_lai_hog.py
```

**5. Demo**
```powershell
.venv\Scripts\streamlit run 5_demo\app.py
```
Mở http://localhost:8501. Trên Windows có thể bấm đúp `chay_demo.bat` sau khi đã cài đặt.

## Kết quả trên tập test (156 ảnh, 729 khung)

| Mô hình | mAP50 (báo cáo) | mAP50-95 (báo cáo) | mAP50 (chấm lại) | mAP50-95 (chấm lại) |
|---|---|---|---|---|
| HOG + SVM | 0,310 | 0,136 | 0,310 | 0,136 |
| YOLOv8m-VN | 0,902 | 0,609 | 0,902 | 0,610 |
| YOLO11m-VN | 0,898 | 0,597 | 0,896 | 0,599 |

Cột "chấm lại" là kết quả của các lệnh ở bước 4 trên CPU. Số của YOLO lệch không quá 0,002 so với lúc chấm trên GPU của Kaggle.

## Ghi nguồn

- Dữ liệu: *Vietnamese vehicle* v3, Roboflow Universe, giấy phép CC BY 4.0.
- Mô hình: YOLOv8 và YOLO11 của Ultralytics, giấy phép AGPL-3.0.
