# AeroEyes - Few-Shot Object Detection với YOLOv8

Dự án Few-Shot Object Detection sử dụng YOLOv8-Small (11.2M parameters) để phát hiện đối tượng từ video drone với chỉ 14 video training.

## Kiến trúc

- **Model**: YOLOv8-Small (`yolov8s.pt`)
- **Parameters**: 11.2M (22% của giới hạn 50M)
- **Strategy**: Transfer Learning với Freeze Backbone (freeze 10 layers)

## Cấu trúc dự án

```
AeroEyes/
├── data/
│   ├── train/
│   │   ├── annotations/
│   │   │   └── annotations.json
│   │   └── samples/
│   │       └── [14 videos với object_images]
│   └── public_test/
│       └── samples/
├── dataset/                    # (sẽ được tạo sau khi chạy prepare_dataset.py)
│   ├── images/
│   ├── labels/
│   ├── train/
│   ├── val/
│   ├── test/
│   └── dataset.yaml
├── prepare_dataset.py          # Trích xuất frames và chuyển đổi annotations
├── split_dataset.py            # Chia dataset theo video-level split
├── train.py                    # Script training
├── inference.py                # Script inference
└── requirements.txt
```

## Cài đặt

1. **Cài đặt dependencies:**

```bash
pip install -r requirements.txt
```

2. **Kiểm tra GPU (khuyến nghị):**

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Sử dụng

### Bước 1: Chuẩn bị Dataset

Trích xuất frames từ videos và chuyển đổi annotations sang YOLO format:

```bash
python prepare_dataset.py
```

Script này sẽ:
- Trích xuất frames từ videos (mỗi 0.75 giây)
- Chuyển đổi annotations từ format (x1, y1, x2, y2) sang YOLO format
- Tạo thư mục `dataset/` với `images/` và `labels/`

### Bước 2: Chia Dataset

Chia dataset theo video-level split (12 train, 1 val, 1 test):

```bash
python split_dataset.py
```

Script này sẽ:
- Chia videos thành train/val/test sets
- Tạo file `dataset/dataset.yaml` cho YOLO training

### Bước 3: Training

Train model với freeze strategy:

```bash
python train.py
```

Tham số training:
- **Epochs**: 100
- **Batch size**: 8
- **Freeze**: 10 layers (backbone)
- **Learning rate**: 0.001
- **Image size**: 640
- **Augmentation**: Mosaic, MixUp (0.15), Rotation (±10°), Scale (0.5)

Model sẽ được lưu tại: `few_shot_project/run_14videos/weights/best.pt`

### Bước 4: Inference

#### Method A: Inference trên video test (held-out video)

```bash
python inference.py --method test
```

Hoặc inference trên video cụ thể:

```bash
python inference.py --method local --source path/to/video.mp4
```

#### Method B: Inference trên YouTube video

```bash
python inference.py --method youtube --source "https://www.youtube.com/watch?v=VIDEO_ID"
```

Với hiển thị real-time:

```bash
python inference.py --method youtube --source "https://www.youtube.com/watch?v=VIDEO_ID" --show
```

#### Tùy chọn inference

```bash
python inference.py --method test --conf 0.25 --iou 0.5 --output results
```

- `--conf`: Confidence threshold (mặc định: 0.25)
- `--iou`: IoU threshold cho NMS (mặc định: 0.5)
- `--output`: Thư mục lưu kết quả (mặc định: results)

## Phân tích kết quả

Sau khi chạy inference, kiểm tra các vấn đề sau:

1. **Flickering**: Box xuất hiện và biến mất nhanh
   - **Fix**: Giảm `conf` threshold xuống 0.15

2. **Drift**: Box di chuyển dần khỏi đối tượng
   - **Fix**: Tăng `degrees` augmentation trong training

3. **False Positives**: Background bị detect nhầm
   - **Fix**: Tăng `conf` threshold hoặc thêm background images vào training set

## Workflow hoàn chỉnh

```bash
# 1. Chuẩn bị dataset
python prepare_dataset.py

# 2. Chia dataset
python split_dataset.py

# 3. Training
python train.py

# 4. Inference trên video test
python inference.py --method test

# 5. Xem kết quả
# Video được lưu tại: results/local_inference/
```

## Lưu ý

- Dataset được chia theo **video-level** để tránh data leakage
- Model sử dụng **freeze strategy** để giữ lại pre-trained features
- Training cần GPU để chạy hiệu quả (có thể dùng CPU nhưng sẽ chậm)
- Video test được giữ lại hoàn toàn và chỉ dùng cho inference cuối cùng

## Troubleshooting

### Lỗi NumPy version compatibility

Nếu gặp lỗi:
```
AttributeError: _ARRAY_API not found
ImportError: numpy.core.multiarray failed to import
```

**Giải pháp:**
```bash
# Cách 1: Chạy script fix tự động
python fix_numpy.py

# Cách 2: Fix thủ công
pip install 'numpy>=1.24.0,<2.0.0' --upgrade
```

Sau đó restart Python kernel/session và chạy lại training.

### Lỗi CUDA/GPU

Nếu không có GPU, script sẽ tự động sử dụng CPU. Training trên CPU sẽ chậm hơn nhiều.

## Tham khảo

Xem `document.md` để biết chi tiết kỹ thuật về strategy và implementation.

