from PIL import Image
import os

def profile():
    img = Image.open("/home/meghapranay/bolt_dimensions-main/testcase_required.bmp").convert('L')
    w, h = img.size
    pixels = img.load()
    
    # Identify the Light Circle ROI
    # We scan the center column to find Y bounds of light
    mid_x = w // 2
    light_y = []
    for y in range(h):
        if pixels[mid_x, y] > 150:
            light_y.append(y)
            
    if not light_y:
        print("No light circle found in center column")
        return
        
    y_min, y_max = min(light_y), max(light_y)
    print(f"Light Circle Y: {y_min} to {y_max}")
    
    # Now analyze bolt transitions inside this circle
    bolt_y_list = []
    widths = []
    for y in range(y_min, y_max + 1):
        # find dark pixels in this row inside the light circle bounds
        bolt_x = []
        for x in range(w):
            val = pixels[x, y]
            # Light is > 150. Dark is < 50.
            if val < 50:
                # Check if this dark pixel is reasonably central (within light circle)
                # We can refine this by checking if it's sandwiched between light pixels
                bolt_x.append(x)
        
        if bolt_x:
            # We want to filter out background corners.
            # A simple way is to check if min/max are within light ROI
            # But let's just find the largest group or check width
            w_curr = max(bolt_x) - min(bolt_x)
            if w_curr > 20 and w_curr < w * 0.8:
                bolt_y_list.append(y)
                widths.append(w_curr)
    
    if not bolt_y_list:
        print("No bolt found inside light circle")
        return
        
    y_start, y_end = min(bolt_y_list), max(bolt_y_list)
    print(f"Bolt Y Bounds: {y_start} to {y_end}")
    
    # Scan for significant width transitions
    for i in range(10, len(widths) - 10):
        w_prev = sum(widths[i-10:i]) / 10
        w_next = sum(widths[i:i+10]) / 10
        if abs(w_next - w_prev) > 20:
            print(f"TRANSITION at Y={bolt_y_list[i]}: Width {w_prev:.1f} -> {w_next:.1f}")

if __name__ == "__main__":
    profile()
