"""
Script test training với ít epochs để kiểm tra pipeline
"""
from ultralytics import YOLO
import os
import torch

def train_test():
    """Test training với 5 epochs"""
    print("="*60)
    print("TEST TRAINING - Chạy với 5 epochs để kiểm tra pipeline")
    print("="*60)
    
    # Load model
    print("Đang tải YOLOv8-Small pre-trained model...")
    model = YOLO('yolov8s.pt')
    
    # Kiểm tra dataset
    dataset_yaml = 'dataset/dataset.yaml'
    if not os.path.exists(dataset_yaml):
        print(f"Error: Không tìm thấy file {dataset_yaml}")
        return
    
    # Kiểm tra GPU/CPU
    use_cuda = torch.cuda.is_available()
    device = 'cpu' if not use_cuda else 0
    if use_cuda:
        print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠ Sử dụng CPU")
    
    print(f"\nBắt đầu test training (5 epochs)...")
    
    results = model.train(
        data=dataset_yaml,
        epochs=5,                    # Chỉ 5 epochs để test
        imgsz=640,
        batch=4,                     # Batch nhỏ hơn cho CPU
        freeze=10,
        lr0=0.001,
        device=device,
        workers=2,
        verbose=True,
        project='few_shot_project',
        name='test_run',
    )
    
    print("\n✓ Test training hoàn thành!")
    print(f"Model test được lưu tại: few_shot_project/test_run/weights/best.pt")

if __name__ == '__main__':
    train_test()

