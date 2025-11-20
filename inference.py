"""
Script inference cho video test và public test
Hỗ trợ 2 phương thức:
- Method A: Inference trên video test local (held-out video)
- Method B: Inference trên YouTube video hoặc public stream
"""
from ultralytics import YOLO
import os
import argparse
from pathlib import Path

def inference_local_video(model_path, video_path, output_dir='results', conf=0.25, iou=0.5):
    """
    Method A: Inference trên video test local (held-out video)
    
    Args:
        model_path: Đường dẫn đến model đã train (best.pt)
        video_path: Đường dẫn đến video cần test
        output_dir: Thư mục lưu kết quả
        conf: Confidence threshold
        iou: IoU threshold cho NMS
    """
    print("="*50)
    print("Method A: Inference trên Local Video")
    print("="*50)
    
    if not os.path.exists(model_path):
        print(f"Error: Không tìm thấy model tại {model_path}")
        print("Hãy chạy train.py trước để train model.")
        return
    
    if not os.path.exists(video_path):
        print(f"Error: Không tìm thấy video tại {video_path}")
        return
    
    print(f"Đang tải model: {model_path}")
    model = YOLO(model_path)
    
    print(f"Đang chạy inference trên video: {video_path}")
    print(f"Confidence threshold: {conf}")
    print(f"IoU threshold: {iou}")
    
    # Run inference
    results = model.predict(
        source=video_path,
        save=True,              # Lưu video output
        conf=conf,              # Confidence threshold
        iou=iou,                # IoU threshold
        imgsz=640,              # Image size
        project=output_dir,     # Project directory
        name='local_inference', # Run name
        exist_ok=True,          # Overwrite if exists
    )
    
    print("\n" + "="*50)
    print("Inference hoàn thành!")
    print("="*50)
    print(f"Video kết quả được lưu tại: {output_dir}/local_inference/")
    
    # Hiển thị thống kê
    if results and len(results) > 0:
        print(f"\nĐã xử lý {len(results)} frames")
        for i, result in enumerate(results):
            if result.boxes is not None:
                num_detections = len(result.boxes)
                print(f"  Frame {i+1}: {num_detections} detections")

def inference_youtube(model_path, youtube_url, output_dir='results', conf=0.25, show=False):
    """
    Method B: Inference trên YouTube video hoặc public stream
    
    Args:
        model_path: Đường dẫn đến model đã train (best.pt)
        youtube_url: URL của YouTube video hoặc stream
        output_dir: Thư mục lưu kết quả
        conf: Confidence threshold
        show: Hiển thị video real-time (cần GUI)
    """
    print("="*50)
    print("Method B: Inference trên YouTube/Public Stream")
    print("="*50)
    
    if not os.path.exists(model_path):
        print(f"Error: Không tìm thấy model tại {model_path}")
        print("Hãy chạy train.py trước để train model.")
        return
    
    print(f"Đang tải model: {model_path}")
    model = YOLO(model_path)
    
    print(f"Đang chạy inference trên: {youtube_url}")
    print(f"Confidence threshold: {conf}")
    if show:
        print("Hiển thị real-time: BẬT (cần GUI)")
    else:
        print("Hiển thị real-time: TẮT")
    
    # Run inference
    results = model.predict(
        source=youtube_url,
        show=show,              # Hiển thị real-time (cần GUI)
        save=True,              # Lưu video output
        conf=conf,              # Confidence threshold
        imgsz=640,              # Image size
        project=output_dir,     # Project directory
        name='youtube_inference', # Run name
        exist_ok=True,          # Overwrite if exists
    )
    
    print("\n" + "="*50)
    print("Inference hoàn thành!")
    print("="*50)
    print(f"Video kết quả được lưu tại: {output_dir}/youtube_inference/")

def inference_test_video(model_path=None, conf=0.25):
    """
    Inference trên video test đã được giữ lại (held-out video)
    Tự động tìm video test trong dataset
    """
    if model_path is None:
        model_path = 'few_shot_project/run_14videos/weights/best.pt'
    
    # Tìm video test
    test_dir = Path('dataset/test/images')
    if not test_dir.exists():
        print("Error: Không tìm thấy thư mục test. Hãy chạy split_dataset.py trước.")
        return
    
    # Tìm video đầu tiên trong test set
    test_videos = list(test_dir.iterdir())
    if not test_videos:
        print("Error: Không tìm thấy video test.")
        return
    
    test_video_dir = test_videos[0]
    video_name = test_video_dir.name
    
    # Tìm file video gốc
    original_video = Path(f'data/train/samples/{video_name}/drone_video.mp4')
    if not original_video.exists():
        print(f"Error: Không tìm thấy video gốc tại {original_video}")
        return
    
    print(f"Tìm thấy video test: {video_name}")
    inference_local_video(model_path, str(original_video), conf=conf)

def main():
    parser = argparse.ArgumentParser(description='Inference cho YOLOv8 model')
    parser.add_argument('--method', type=str, choices=['local', 'youtube', 'test'], 
                       default='test', help='Phương thức inference')
    parser.add_argument('--model', type=str, 
                       default='few_shot_project/run_14videos/weights/best.pt',
                       help='Đường dẫn đến model')
    parser.add_argument('--source', type=str, 
                       help='Đường dẫn video (cho local) hoặc YouTube URL (cho youtube)')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold (default: 0.25)')
    parser.add_argument('--iou', type=float, default=0.5,
                       help='IoU threshold (default: 0.5)')
    parser.add_argument('--show', action='store_true',
                       help='Hiển thị video real-time (chỉ cho YouTube)')
    parser.add_argument('--output', type=str, default='results',
                       help='Thư mục lưu kết quả')
    
    args = parser.parse_args()
    
    if args.method == 'test':
        # Inference trên video test đã giữ lại
        inference_test_video(args.model, args.conf)
    elif args.method == 'local':
        if not args.source:
            print("Error: Cần cung cấp --source cho phương thức local")
            return
        inference_local_video(args.model, args.source, args.output, args.conf, args.iou)
    elif args.method == 'youtube':
        if not args.source:
            print("Error: Cần cung cấp --source (YouTube URL) cho phương thức youtube")
            return
        inference_youtube(args.model, args.source, args.output, args.conf, args.show)

if __name__ == '__main__':
    main()

