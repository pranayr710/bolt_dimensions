from PIL import Image
import os

def check():
    img = Image.open("/home/meghapranay/bolt_dimensions-main/testcase_required.bmp").convert('L')
    w, h = img.size
    pixels = img.load()
    
    # 1. Find Light Circle ROI
    light_pixels = []
    for y in range(h):
        for x in range(w):
            if pixels[x, y] > 150:
                light_pixels.append((x, y))
                
    if not light_pixels:
        print("No light circle pixels (> 150) found")
        return
        
    xs = [p[0] for p in light_pixels]
    ys = [p[1] for p in light_pixels]
    print(f"Light Circle X: {min(xs)} to {max(xs)}")
    print(f"Light Circle Y: {min(ys)} to {max(ys)}")
    
    # 2. Find Bolt inside this Circle
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    
    bolt_rows = []
    for y in range(y_min, y_max + 1):
        bolt_x = []
        for x in range(x_min, x_max + 1):
            if pixels[x, y] < 50:
                bolt_x.append(x)
        if bolt_x:
            bolt_rows.append((y, min(bolt_x), max(bolt_x)))
            
    if not bolt_rows:
        print("No bolt found inside the light circle")
    else:
        print(f"Bolt Y Bounds: {bolt_rows[0][0]} to {bolt_rows[-1][0]}")
        # Sample widths
        for i in range(0, len(bolt_rows), len(bolt_rows)//20):
            y, x1, x2 = bolt_rows[i]
            print(f"Y={y:4}: X={x1:4}-{x2:4}, Width={x2-x1:4}")

if __name__ == "__main__":
    check()
