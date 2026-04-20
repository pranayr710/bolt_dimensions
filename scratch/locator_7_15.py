from PIL import Image
import os

def find_7_15():
    img = Image.open("/home/meghapranay/bolt_dimensions-main/testcase_required.bmp").convert('L')
    w, h = img.size
    pixels = img.load()
    
    # Established Scale: 0.02076 mm/px
    # Target: 7.15 mm -> 344.4 pixels
    target_px = 344
    
    print(f"--- Searching for 7.15mm Features (Target Width: {target_px} px) ---")
    
    # Scan Y from P7 (384) to P1 (1929)
    for y in range(384, 1930):
        # 1. External Width (Profile)
        row_bolt = [x for x in range(500, 1600) if pixels[x, y] < 60]
        if row_bolt:
            ext_width = max(row_bolt) - min(row_bolt)
            if abs(ext_width - target_px) <= 2:
                print(f"Y={y:4}: EXTERNAL Width = {ext_width} px (~7.15 mm)")
                
        # 2. Internal Width (Hole/Bright spots)
        if row_bolt:
            xl, xr = min(row_bolt), max(row_bolt)
            row = [pixels[x, y] for x in range(xl+5, xr-5)]
            # Hole is often bright (backlight through hole)
            hole_x = [i for i, v in enumerate(row) if v > 120]
            if hole_x:
                int_width = max(hole_x) - min(hole_x)
                if abs(int_width - target_px) <= 2:
                    print(f"Y={y:4}: INTERNAL Hole Width = {int_width} px (~7.15 mm)")

if __name__ == "__main__":
    find_7_15()
