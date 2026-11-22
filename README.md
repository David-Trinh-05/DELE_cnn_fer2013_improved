# Nhận diện cảm xúc khuôn mặt – CNN trên FER2013

Model CNN phân loại **7 cảm xúc** (angry, disgust, fear, happy, neutral, sad, surprise) từ ảnh khuôn mặt xám 48×48, train trên [FER2013](https://www.kaggle.com/datasets/msambare/fer2013). Kèm theo là app nhận diện cảm xúc **real-time qua webcam**.

## Kết quả

| | Model cũ | Model hiện tại |
|---|---|---|
| Test accuracy (7178 ảnh) | 57.5% | **61.6%** |
| Test accuracy *leak-free* (6610 ảnh) | 56.6% | **60.1%** |
| Recall lớp `fear` (lớp yếu nhất) | 20.5% | 30.9% |
| Số tham số | 0.51 M | 1.24 M |

> **Leak-free:** FER2013 có 531 ảnh test trùng y hệt (từng byte) với ảnh trong tập train. Accuracy trên các ảnh này bị thổi phồng vì model đã "thấy" chúng khi train, nên notebook báo thêm accuracy trên phần test còn lại để phản ánh đúng khả năng tổng quát hoá.

Chi tiết theo từng lớp, confusion matrix và đồ thị train nằm ngay trong [`my_project.ipynb`](my_project.ipynb).

## Cấu trúc

```
archive/train/<lớp>/*.jpg   Dataset FER2013 (28.709 ảnh train)
archive/test/<lớp>/*.jpg    7.178 ảnh test
my_project.ipynb            Notebook train + đánh giá + export model
cnn_fer2013_improved/       Model đã train (TensorFlow SavedModel)
main.py                     App nhận diện cảm xúc qua webcam
code mẫu.ipynb              Code tham khảo (ResNet101 transfer learning, chạy trên Kaggle)
```

## Cài đặt

Cần Python 3.10 trở lên (phiên bản được TensorFlow hỗ trợ).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

## Chạy nhận diện qua webcam

```bash
python main.py                     # webcam mặc định
python main.py --camera 1          # webcam khác
python main.py --camera video.mp4  # chạy trên file video
```

Bấm **Q**, **Esc** hoặc nút đóng cửa sổ để thoát. Khuôn mặt được phát hiện bằng Haar cascade của OpenCV, sau đó mỗi khuôn mặt được cắt, chuyển sang ảnh xám 48×48, chia 255 rồi đưa vào model. Đây là đúng cách tiền xử lý đã dùng khi train.

## Train lại model

Mở `my_project.ipynb` bằng Jupyter rồi chạy toàn bộ (**Run All**) từ thư mục gốc của repo. Notebook sẽ:

1. Đọc `archive/`, tách 20% tập train làm validation (cố định bằng seed).
2. Tính class weight vì dữ liệu lệch lớp: `disgust` chỉ có 436 ảnh, `happy` có 7.215 ảnh.
3. Tạo pipeline `tf.data` có cache và prefetch. Augmentation (lật ngang, xoay ±10°, dịch, zoom) chỉ áp dụng cho tập train.
4. Train CNN kiểu VGG: 4 block, mỗi block 2 × (Conv 3×3 → BatchNorm → ELU), sau đó MaxPool và Dropout. Dùng label smoothing 0.1, EarlyStopping và ReduceLROnPlateau.
5. Đánh giá trên test (full và leak-free): classification report và confusion matrix.
6. Export model ra `cnn_fer2013_improved/` để `main.py` dùng.

Thời gian train khoảng 40 phút trên CPU 20 nhân, nhanh hơn nhiều nếu có GPU.

## Những gì đã cải thiện so với bản đầu

- **Sửa lỗi kiến trúc:** bản cũ đặt `Dense(…, activation='elu')` ngay sau Conv thay vì `Activation('elu')`, và mỗi block chỉ có 1 conv.
- **Validation sạch:** bản cũ lấy validation từ generator có augmentation, nên ảnh validation bị xoay, lật và chỉ số validation bị nhiễu.
- **Đánh giá đầy đủ:** bản cũ không in accuracy trên tập test. Bản mới có accuracy (full và leak-free), precision/recall/F1 theo từng lớp và confusion matrix chuẩn hoá.
- **Tái lập được:** cố định seed, dùng đường dẫn tương đối thay cho `D:/download/...`, có `requirements.txt`.
- **`main.py`:**
  - Không còn đường dẫn gán cứng; có tham số `--model` và `--camera`.
  - Gọi model một lần cho tất cả khuôn mặt trong một khung hình.
  - Thoát được bằng nút đóng cửa sổ hoặc Esc.
  - Nhãn không bị vẽ ra ngoài khung hình.

## Giới hạn

- FER2013 có nhiều nhãn nhiễu: 57 ảnh trùng nhau nhưng mang nhãn khác nhau. Độ chính xác của con người trên dataset này chỉ khoảng 65 ± 5%.
- Haar cascade chỉ bắt tốt khuôn mặt nhìn thẳng và đủ sáng.
- Đến epoch 60, validation accuracy vẫn còn tăng nhẹ. Tăng `EPOCHS` trong notebook (ví dụ 100) có thể được thêm vài phần trăm.
