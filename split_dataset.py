"""
Script để chia dataset theo video-level split (12 train, 1 val, 1 test)
"""
import os
import shutil
from pathlib import Path
import random

def split_dataset_video_level(dataset_dir, train_ratio=12/14, val_ratio=1/14, test_ratio=1/14):
    """
    Chia dataset theo video-level để tránh data leakage
    """
    images_dir = os.path.join(dataset_dir, 'images')
    labels_dir = os.path.join(dataset_dir, 'labels')
    
    # Lấy danh sách tất cả các video
    video_ids = [d for d in os.listdir(images_dir) if os.path.isdir(os.path.join(images_dir, d))]
    video_ids = sorted(video_ids)
    
    print(f"Tìm thấy {len(video_ids)} videos:")
    for vid in video_ids:
        print(f"  - {vid}")
    
    # Shuffle để đảm bảo phân bố ngẫu nhiên
    random.seed(42)  # Để có thể reproduce
    random.shuffle(video_ids)
    
    # Chia theo tỷ lệ: 12 train, 1 val, 1 test (tổng 14 videos)
    n_total = len(video_ids)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    n_test = n_total - n_train - n_val
    
    train_videos = video_ids[:n_train]
    val_videos = video_ids[n_train:n_train + n_val]
    test_videos = video_ids[n_train + n_val:]
    
    print(f"\nChia dataset:")
    print(f"  Train: {len(train_videos)} videos - {train_videos}")
    print(f"  Val: {len(val_videos)} videos - {val_videos}")
    print(f"  Test: {len(test_videos)} videos - {test_videos}")
    
    # Tạo thư mục cho train/val/test
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(dataset_dir, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(dataset_dir, split, 'labels'), exist_ok=True)
    
    # Copy files cho từng split
    splits = {
        'train': train_videos,
        'val': val_videos,
        'test': test_videos
    }
    
    for split_name, video_list in splits.items():
        print(f"\nĐang copy {split_name} videos...")
        split_images_dir = os.path.join(dataset_dir, split_name, 'images')
        split_labels_dir = os.path.join(dataset_dir, split_name, 'labels')
        
        for video_id in video_list:
            # Copy images và flatten cấu trúc (thêm video_id vào tên file để tránh conflict)
            src_images = os.path.join(images_dir, video_id)
            if os.path.exists(src_images):
                for filename in os.listdir(src_images):
                    if filename.endswith(('.jpg', '.jpeg', '.png')):
                        src_file = os.path.join(src_images, filename)
                        # Thêm video_id vào tên file để tránh conflict
                        new_filename = f"{video_id}_{filename}"
                        dst_file = os.path.join(split_images_dir, new_filename)
                        shutil.copy2(src_file, dst_file)
            
            # Copy labels và flatten cấu trúc
            src_labels = os.path.join(labels_dir, video_id)
            if os.path.exists(src_labels):
                for filename in os.listdir(src_labels):
                    if filename.endswith('.txt'):
                        src_file = os.path.join(src_labels, filename)
                        # Tên file label phải khớp với image (chỉ khác extension)
                        image_basename = filename.replace('.txt', '')
                        new_filename = f"{video_id}_{filename}"
                        dst_file = os.path.join(split_labels_dir, new_filename)
                        shutil.copy2(src_file, dst_file)
        
        # Đếm số lượng files
        image_count = len([f for f in os.listdir(split_images_dir) if f.endswith(('.jpg', '.jpeg', '.png'))])
        label_count = len([f for f in os.listdir(split_labels_dir) if f.endswith('.txt')])
        
        print(f"  {split_name}: {image_count} images, {label_count} labels")
    
    return train_videos, val_videos, test_videos

def create_yolo_dataset_yaml(dataset_dir, output_yaml='dataset.yaml'):
    """
    Tạo file dataset.yaml cho YOLO training
    """
    # Đọc class names
    classes_file = os.path.join(dataset_dir, 'classes.txt')
    if not os.path.exists(classes_file):
        raise FileNotFoundError(f"Không tìm thấy file classes.txt tại {classes_file}")
    
    with open(classes_file, 'r') as f:
        class_names = [line.strip() for line in f.readlines() if line.strip()]
    
    # Tạo đường dẫn tuyệt đối
    dataset_path = os.path.abspath(dataset_dir)
    
    yaml_content = f"""# YOLOv8 Dataset Configuration
# Generated automatically for few-shot object detection

path: {dataset_path}  # dataset root dir
train: train/images  # train images (relative to 'path')
val: val/images      # val images (relative to 'path')
test: test/images    # test images (relative to 'path')

# Classes
nc: {len(class_names)}  # number of classes
names: {class_names}  # class names
"""
    
    yaml_path = os.path.join(dataset_dir, output_yaml)
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    
    print(f"\nĐã tạo file dataset.yaml tại: {yaml_path}")
    return yaml_path

if __name__ == '__main__':
    dataset_dir = 'dataset'
    
    if not os.path.exists(dataset_dir):
        print(f"Error: Thư mục dataset không tồn tại. Hãy chạy prepare_dataset.py trước.")
        exit(1)
    
    # Chia dataset
    train_videos, val_videos, test_videos = split_dataset_video_level(dataset_dir)
    
    # Tạo file dataset.yaml
    yaml_path = create_yolo_dataset_yaml(dataset_dir)
    
    print(f"\n✓ Hoàn thành! Dataset đã được chia và file {yaml_path} đã được tạo.")
    print(f"\nLưu ý: Video test được giữ lại là: {test_videos[0] if test_videos else 'N/A'}")

