"""
Script để trích xuất frames từ videos và chuyển đổi annotations sang YOLO format
"""
import json
import cv2
import os
from pathlib import Path
from collections import defaultdict

def convert_bbox_to_yolo(x1, y1, x2, y2, img_width, img_height):
    """
    Chuyển đổi bbox từ format (x1, y1, x2, y2) sang YOLO format (x_center, y_center, width, height)
    Tất cả giá trị được normalize về [0, 1]
    """
    x_center = ((x1 + x2) / 2.0) / img_width
    y_center = ((y1 + y2) / 2.0) / img_height
    width = (x2 - x1) / img_width
    height = (y2 - y1) / img_height
    
    # Đảm bảo giá trị trong khoảng [0, 1]
    x_center = max(0, min(1, x_center))
    y_center = max(0, min(1, y_center))
    width = max(0, min(1, width))
    height = max(0, min(1, height))
    
    return x_center, y_center, width, height

def extract_frames_from_video(video_path, output_dir, frame_interval=0.5, fps=None):
    """
    Trích xuất frames từ video với interval nhất định (giây)
    Returns: dict mapping frame_number -> frame_path
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Không thể mở video: {video_path}")
    
    if fps is None:
        fps = cap.get(cv2.CAP_PROP_FPS)
    
    frame_interval_frames = int(fps * frame_interval)
    frame_count = 0
    saved_frames = {}
    
    os.makedirs(output_dir, exist_ok=True)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Lưu frame mỗi frame_interval giây
        if frame_count % frame_interval_frames == 0:
            frame_filename = f"frame_{frame_count:06d}.jpg"
            frame_path = os.path.join(output_dir, frame_filename)
            cv2.imwrite(frame_path, frame)
            saved_frames[frame_count] = frame_path
        
        frame_count += 1
    
    cap.release()
    return saved_frames, fps

def process_annotations(annotations_path, videos_dir, output_dir, frame_interval=0.5):
    """
    Xử lý annotations và tạo dataset YOLO format
    """
    # Đọc annotations
    with open(annotations_path, 'r') as f:
        annotations_data = json.load(f)
    
    # Tạo mapping class_name -> class_id
    class_names = set()
    for item in annotations_data:
        video_id = item['video_id']
        class_name = video_id.split('_')[0]  # Ví dụ: Backpack_0 -> Backpack
        class_names.add(class_name)
    
    class_names = sorted(list(class_names))
    class_to_id = {name: idx for idx, name in enumerate(class_names)}
    
    print(f"Tìm thấy {len(class_names)} classes: {class_names}")
    
    # Tạo thư mục output
    images_dir = os.path.join(output_dir, 'images')
    labels_dir = os.path.join(output_dir, 'labels')
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)
    
    # Xử lý từng video
    video_data = {}
    
    for item in annotations_data:
        video_id = item['video_id']
        class_name = video_id.split('_')[0]
        class_id = class_to_id[class_name]
        
        video_path = os.path.join(videos_dir, video_id, 'drone_video.mp4')
        if not os.path.exists(video_path):
            print(f"Warning: Không tìm thấy video {video_path}")
            continue
        
        print(f"Đang xử lý video: {video_id}")
        
        # Xử lý annotations cho video này trước
        video_annotations = defaultdict(list)
        annotated_frames = set()
        for ann in item.get('annotations', []):
            for bbox in ann.get('bboxes', []):
                frame_num = bbox['frame']
                annotated_frames.add(frame_num)
                video_annotations[frame_num].append({
                    'x1': bbox['x1'],
                    'y1': bbox['y1'],
                    'x2': bbox['x2'],
                    'y2': bbox['y2']
                })
        
        if not annotated_frames:
            print(f"  Warning: Video {video_id} không có annotations")
            continue
        
        # Trích xuất và lưu chỉ các frames có annotations
        video_output_dir = os.path.join(images_dir, video_id)
        os.makedirs(video_output_dir, exist_ok=True)
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"  Warning: Không thể mở video {video_path}")
            continue
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval_frames = int(fps * frame_interval)
        
        processed_count = 0
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Chỉ xử lý frames có annotations và theo interval
            if frame_count in annotated_frames and frame_count % frame_interval_frames == 0:
                frame_filename = f"frame_{frame_count:06d}.jpg"
                frame_path = os.path.join(video_output_dir, frame_filename)
                cv2.imwrite(frame_path, frame)
                
                # Đọc lại để lấy kích thước
                img = cv2.imread(frame_path)
                if img is None:
                    continue
                
                img_height, img_width = img.shape[:2]
                
                # Tạo file label YOLO
                label_filename = frame_filename.replace('.jpg', '.txt')
                label_path = os.path.join(labels_dir, video_id, label_filename)
                os.makedirs(os.path.dirname(label_path), exist_ok=True)
                
                with open(label_path, 'w') as f:
                    for bbox in video_annotations[frame_count]:
                        x1, y1, x2, y2 = bbox['x1'], bbox['y1'], bbox['x2'], bbox['y2']
                        x_center, y_center, width, height = convert_bbox_to_yolo(
                            x1, y1, x2, y2, img_width, img_height
                        )
                        f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
                
                processed_count += 1
            
            frame_count += 1
        
        cap.release()
        
        video_data[video_id] = {
            'class_id': class_id,
            'class_name': class_name,
            'frames_count': processed_count
        }
        
        print(f"  - Đã xử lý {processed_count} frames có annotations")
    
    # Lưu class names
    classes_file = os.path.join(output_dir, 'classes.txt')
    with open(classes_file, 'w') as f:
        for class_name in class_names:
            f.write(f"{class_name}\n")
    
    print(f"\nHoàn thành! Dataset được lưu tại: {output_dir}")
    print(f"Tổng số classes: {len(class_names)}")
    
    return class_names, video_data

if __name__ == '__main__':
    # Đường dẫn
    annotations_path = 'data/train/annotations/annotations.json'
    videos_dir = 'data/train/samples'
    output_dir = 'dataset'
    
    # Trích xuất frames mỗi 0.5-1.0 giây (theo document)
    frame_interval = 0.75  # Trung bình giữa 0.5 và 1.0
    
    class_names, video_data = process_annotations(
        annotations_path,
        videos_dir,
        output_dir,
        frame_interval=frame_interval
    )
    
    print("\nThông tin dataset:")
    for video_id, info in video_data.items():
        print(f"  {video_id}: {info['frames_count']} frames, class: {info['class_name']}")

