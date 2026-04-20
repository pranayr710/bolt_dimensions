from PIL import Image
import os

def full_sweep():
    img = Image.open("/home/meghapranay/bolt_dimensions-main/testcase_required.bmp").convert('L')
    w, h = img.size
    pixels = img.load()
    
    # Established Scale: 0.02076 mm/px
    # User Targets: 
    # 17.0  (819 px)
    # 11.95 (576 px)
    # 7.15  (344 px)
    # 5.15  (248 px)
    
    print("--- Full Bolt Width Sweep (Searching for Targets) ---")
    
    # We scan Y from 384 (Head) to 1929 (Tip)
    for y in range(384, 1930):
        # ROI: columns 500 to 1600
        row_bolt = [x for x in range(500, 1600) if pixels[x, y] < 60]
        if not row_bolt: continue
        
        width = max(row_bolt) - min(row_bolt)
        
        # Check for 7.15mm (344px) or 5.15mm (248px)
        if abs(width - 344) < 5:
            print(f"Y={y}: External Width matches ~7.15mm (Width={width} px)")
        if abs(width - 248) < 5:
            print(f"Y={y}: External Width matches ~5.15mm (Width={width} px)")
            
        # Check internal hole
        xl, xr = min(row_bolt), max(row_bolt)
        hole_x = [x for x in range(xl+20, xr-20) if pixels[x, y] > 150]
        h_width = len(hole_x)
        
        if abs(h_width - 344) < 5:
             print(f"Y={y}: INTERNAL Hole Width matches ~7.15mm (Width={h_width} px)")
        if abs(h_width - 248) < 5:
             print(f"Y={y}: INTERNAL Hole Width matches ~5.15mm (Width={h_width} px)")

if __name__ == "__main__":
    full_sweep()
