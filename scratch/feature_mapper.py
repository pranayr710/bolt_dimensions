from PIL import Image
import numpy as np
import os

PROJECT_ROOT = "/home/meghapranay/bolt_dimensions-main"
img_path = os.path.join(PROJECT_ROOT, "testcase_required.bmp")

def find_features():
    img = Image.open(img_path).convert('L')
    w, h = img.size
    pixels = img.load()
    
    y_profile = []
    widths = []
    hole_detected = []
    
    for y in range(h):
        row = [pixels[x, y] for x in range(w)]
        # Bolt is < 50
        bolt_indices = [i for i, v in enumerate(row) if v < 50]
        if bolt_indices:
            y_profile.append(y)
            width = max(bolt_indices) - min(bolt_indices)
            widths.append(width)
            
            # Check for hole: bright region (> 150) INSIDE the bolt bounds
            inner_row = row[min(bolt_indices):max(bolt_indices)+1]
            if any(v > 150 for v in inner_row):
                hole_detected.append(y)
                
    # Analyze width changes
    # Significant width change = transition
    print(f"Total entries: {len(y_profile)}")
    
    # 1. Hole Location
    if hole_detected:
        print(f"Hole detected between Y={min(hole_detected)} and Y={max(hole_detected)}")
        hole_center = (min(hole_detected) + max(hole_detected)) // 2
        print(f"Hole center: {hole_center}")
    else:
        print("No inner hole detected with threshold > 150")

    # 2. Width Transitions
    # Calculate width diff
    for i in range(1, len(widths)):
        diff = widths[i] - widths[i-1]
        if abs(diff) > 20: # Sharp transition
            print(f"Transition at Y={y_profile[i]}: Width {widths[i-1]} -> {widths[i]} (diff {diff})")

if __name__ == "__main__":
    find_features()
