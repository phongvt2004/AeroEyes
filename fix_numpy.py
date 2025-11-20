"""
Script để fix lỗi NumPy version compatibility
Downgrade NumPy về version < 2.0 nếu đang dùng version 2.x
"""
import subprocess
import sys

def fix_numpy():
    """Downgrade NumPy về version tương thích"""
    print("="*60)
    print("Fix NumPy Version Compatibility")
    print("="*60)
    
    try:
        import numpy
        current_version = numpy.__version__
        print(f"NumPy version hiện tại: {current_version}")
        
        # Kiểm tra nếu version >= 2.0
        major_version = int(current_version.split('.')[0])
        if major_version >= 2:
            print(f"\n⚠ Phát hiện NumPy {current_version} (không tương thích)")
            print("Đang downgrade về NumPy < 2.0...")
            
            # Downgrade NumPy
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", 
                "numpy>=1.24.0,<2.0.0", "--upgrade"
            ])
            
            print("\n✓ Đã downgrade NumPy thành công!")
            print("Vui lòng restart Python kernel/session và chạy lại train.py")
        else:
            print(f"\n✓ NumPy version {current_version} đã tương thích (< 2.0)")
            
    except ImportError:
        print("NumPy chưa được cài đặt. Đang cài đặt NumPy < 2.0...")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", 
            "numpy>=1.24.0,<2.0.0"
        ])
        print("✓ Đã cài đặt NumPy thành công!")
    except Exception as e:
        print(f"❌ Lỗi: {e}")
        print("\nBạn có thể tự fix bằng lệnh:")
        print("  pip install 'numpy>=1.24.0,<2.0.0' --upgrade")

if __name__ == '__main__':
    fix_numpy()

