"""
Script helper để chạy toàn bộ pipeline từ đầu đến cuối
"""
import os
import sys
import subprocess

def run_command(cmd, description):
    """Chạy command và hiển thị output"""
    print("\n" + "="*60)
    print(f"Bước: {description}")
    print("="*60)
    print(f"Command: {cmd}")
    print("-"*60)
    
    result = subprocess.run(cmd, shell=True, capture_output=False)
    
    if result.returncode != 0:
        print(f"\n❌ Lỗi khi chạy: {description}")
        print(f"Command: {cmd}")
        return False
    
    print(f"\n✓ Hoàn thành: {description}")
    return True

def main():
    print("="*60)
    print("AeroEyes - Few-Shot Object Detection Pipeline")
    print("="*60)
    
    steps = [
        ("python prepare_dataset.py", "Chuẩn bị dataset (trích xuất frames và chuyển đổi annotations)"),
        ("python split_dataset.py", "Chia dataset theo video-level split"),
        ("python train.py", "Training model với freeze strategy"),
    ]
    
    print("\nPipeline sẽ chạy các bước sau:")
    for i, (cmd, desc) in enumerate(steps, 1):
        print(f"  {i}. {desc}")
    
    response = input("\nBạn có muốn tiếp tục? (y/n): ")
    if response.lower() != 'y':
        print("Đã hủy.")
        return
    
    # Chạy từng bước
    for cmd, desc in steps:
        if not run_command(cmd, desc):
            print(f"\n❌ Pipeline dừng lại ở bước: {desc}")
            print("Vui lòng kiểm tra lỗi và thử lại.")
            return
    
    print("\n" + "="*60)
    print("✓ Pipeline hoàn thành!")
    print("="*60)
    print("\nBước tiếp theo:")
    print("  - Chạy inference: python inference.py --method test")
    print("  - Hoặc xem kết quả training tại: few_shot_project/run_14videos/")

if __name__ == '__main__':
    main()

