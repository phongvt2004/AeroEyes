"""
Script training YOLOv8-Small với freeze strategy cho few-shot object detection
"""
from ultralytics import YOLO
import os
import torch

def train_few_shot():
    """
    Train YOLOv8-Small với freeze strategy cho dataset nhỏ
    """
    # 1. Load pre-trained model YOLOv8-Small (11.2M params)
    print("Đang tải YOLOv8-Small pre-trained model...")
    model = YOLO('yolov8s.pt')
    
    # 2. Kiểm tra dataset.yaml
    dataset_yaml = 'dataset/dataset.yaml'
    if not os.path.exists(dataset_yaml):
        print(f"Error: Không tìm thấy file {dataset_yaml}")
        print("Hãy chạy prepare_dataset.py và split_dataset.py trước.")
        return
    
    print(f"Đang sử dụng dataset config: {dataset_yaml}")
    
    # Kiểm tra GPU/CPU
    use_cuda = torch.cuda.is_available()
    device = 'cpu' if not use_cuda else 0
    if use_cuda:
        print(f"✓ GPU được phát hiện: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠ Không có GPU, sẽ sử dụng CPU (training sẽ chậm hơn)")
    
    # 3. Train với các tham số tối ưu cho few-shot learning
    print("\nBắt đầu training...")
    print("Các tham số:")
    print("  - Model: YOLOv8-Small (11.2M parameters)")
    print("  - Freeze: 10 layers (backbone)")
    print("  - Epochs: 100")
    print("  - Batch size: 8")
    print("  - Image size: 640")
    print("  - Learning rate: 0.001")
    print("  - Weight decay: 0.0005")
    print("  - Dropout: 0.2")
    print("  - Patience: 20")
    print(f"  - Device: {device}")
    
    results = model.train(
        data=dataset_yaml,           # Path to dataset config
        epochs=100,                  # High epochs needed for convergence
        imgsz=640,                   # Image size
        batch=8,                     # Keep batch small for regularization
        
        # CRITICAL: Freeze the backbone layers
        # YOLOv8s has 22 layers; freezing 10 keeps the feature extractor static
        freeze=10,
        
        # Hyperparameters optimized for small datasets
        lr0=0.001,                   # Lower learning rate
        weight_decay=0.0005,        # Strong L2 regularization
        dropout=0.2,                 # 20% Dropout
        patience=20,                 # Early stopping if no improvement for 20 epochs
        
        # Augmentation settings (MPAD strategy)
        mosaic=1.0,                  # Mosaic augmentation enabled
        mixup=0.15,                  # MixUp with 15% probability
        degrees=10,                  # Rotation +/- 10 degrees
        scale=0.5,                   # Scale variation
        
        # Project settings
        project='few_shot_project',
        name='run_14videos',
        
        # Other settings
        device=device,               # Auto-detect GPU/CPU
        workers=2 if not use_cuda else 4,  # Fewer workers for CPU
        verbose=True,                # Verbose output
        plots=True,                  # Generate training plots
        save=True,                   # Save checkpoints
    )
    
    print("\n" + "="*50)
    print("Training hoàn thành!")
    print("="*50)
    print(f"Model đã được lưu tại: few_shot_project/run_14videos/weights/best.pt")
    print(f"Để xem kết quả, kiểm tra thư mục: few_shot_project/run_14videos/")
    print("\nBước tiếp theo: Chạy inference.py để test model")

if __name__ == '__main__':
    train_few_shot()

