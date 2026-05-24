import os
import cv2
import numpy as np
import builtins

# Tắt buffer log để in ra terminal/file log ngay lập tức
def print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    builtins.print(*args, **kwargs)

def calculate_psnr(img1_path, img2_path):
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    
    if img1 is None or img2 is None:
        return None
    
    if img1.shape != img2.shape:
        raise ValueError(f"Kích thước ảnh không khớp: {img1.shape} vs {img2.shape}")
        
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    
    max_pixel = 255.0
    return 20 * np.log10(max_pixel / np.sqrt(mse))

def main():
    orig_dir = "images"
    adv_dir = "output"
    
    if not os.path.exists(adv_dir):
        print(f"Thư mục {adv_dir} không tồn tại!")
        return
        
    adv_files = sorted([f for f in os.listdir(adv_dir) if f.endswith('.png')])
    if not adv_files:
        print(f"Không tìm thấy ảnh PNG nào trong {adv_dir}!")
        return
        
    psnrs = []
    failed_count = 0
    total_images = len(adv_files)
    
    print(f"Đang kiểm tra PSNR cho {total_images} ảnh...")
    for img_idx, fn in enumerate(adv_files, start=1):
        orig_path = os.path.join(orig_dir, fn)
        adv_path = os.path.join(adv_dir, fn)
        
        if not os.path.exists(orig_path):
            print(f"[Ảnh {img_idx}/{total_images}] {fn} | Không tìm thấy ảnh gốc | BỎ QUA")
            continue
            
        try:
            val = calculate_psnr(orig_path, adv_path)
            if val is not None:
                psnrs.append(val)
                if val < 45.0:
                    print(f"[Ảnh {img_idx}/{total_images}] {fn} | PSNR: {val:.2f} dB | Trạng thái: KHÔNG ĐẠT (< 45dB)")
                    failed_count += 1
        except Exception as e:
            print(f"[Ảnh {img_idx}/{total_images}] {fn} | Lỗi: {e}")
            
    if psnrs:
        avg_psnr = np.mean(psnrs)
        min_psnr = np.min(psnrs)
        max_psnr = np.max(psnrs)
        print("=" * 50)
        print("KẾT QUẢ KIỂM TRA PSNR TOÀN BỘ ẢNH:")
        print(f"  Tổng số ảnh đã kiểm tra: {len(psnrs)}")
        print(f"  PSNR trung bình:         {avg_psnr:.2f} dB")
        print(f"  PSNR thấp nhất:          {min_psnr:.2f} dB")
        print(f"  PSNR cao nhất:           {max_psnr:.2f} dB")
        print(f"  Số ảnh không đạt (> 45dB): {failed_count}")
        print("=" * 50)
    else:
        print("Không có ảnh nào được so sánh.")

if __name__ == "__main__":
    main()
