from PIL import Image
import os

PROJECT_ROOT = "/home/meghapranay/bolt_dimensions-main"
img_path = os.path.join(PROJECT_ROOT, "testcase_required.bmp")

def find_features():
    img = Image.open(img_path).convert('L')
    w, h = img.size
    pixels = img.load()
    
    y_profile = []
    widths = []
    hole_y = []
    
    for y in range(h):
        row_bolt = []
        for x in range(w):
            if pixels[x, y] < 50:
                row_bolt.append(x)
        
        if row_bolt:
            y_profile.append(y)
            width = max(row_bolt) - min(row_bolt)
            widths.append(width)
            
            # Check for hole: bright spot in middle of dark bolt
            # Sample middle 50% of the bolt width
            x_min, x_max = min(row_bolt), max(row_bolt)
            mid_slice = [pixels[x, y] for x in range(x_min + 5, x_max - 5)]
            if any(v > 150 for v in mid_slice):
                hole_y.append(y)
                
    # 1. Transitions
    print(f"Total range: {y_profile[0]} to {y_profile[-1]}")
    for i in range(5, len(widths) - 5):
        # Look for significant width changes (Head start/Shank transition)
        avg_prev = sum(widths[i-5:i]) / 5
        avg_next = sum(widths[i+1:i+6]) / 5
        if abs(avg_next - avg_prev) > 30:
            print(f"WIDTH JUMP at Y={y_profile[i]}: {avg_prev:.1f} -> {avg_next:.1f}")

    if hole_y:
        print(f"HOLE detected from Y={min(hole_y)} to {max(hole_y)} (Center: {(min(hole_y)+max(hole_y))//2})")

if __name__ == "__main__":
    find_features()
