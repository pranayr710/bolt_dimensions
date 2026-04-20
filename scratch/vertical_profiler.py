from PIL import Image
import math
import json
import os

PROJECT_ROOT = "/home/meghapranay/bolt_dimensions-main"
img_path = os.path.join(PROJECT_ROOT, "testcase_required.bmp")
output_dir = os.path.join(PROJECT_ROOT, "scratch")

def get_std(data):
    if not data: return 0
    mu = sum(data) / len(data)
    var = sum((x - mu)**2 for x in data) / len(data)
    return math.sqrt(var)

def analyze():
    img = Image.open(img_path).convert('L')
    w, h = img.size
    pixels = img.load()
    
    y_range = []
    x_lefts = []
    x_rights = []
    
    # We scan rows. For each row, find the bolt edges.
    # Bolt is ~3, Light is ~200.
    for y in range(h):
        row_pixels = [pixels[x, y] for x in range(w)]
        # Find the light region first (where vals > 150)
        light_indices = [i for i, val in enumerate(row_pixels) if val > 150]
        if not light_indices:
            continue
            
        l_min, l_max = min(light_indices), max(light_indices)
        # Search for the bolt (vals < 50) INSIDE the light region
        bolt_indices = [i for i in range(l_min, l_max+1) if row_pixels[i] < 50]
        
        if bolt_indices:
            y_range.append(y)
            x_lefts.append(min(bolt_indices))
            x_rights.append(max(bolt_indices))
            
    if not y_range:
        print("No bolt found in vertical scan")
        return

    # Rolling Std with window 5
    window = 5
    sig = []
    for i in range(len(y_range) - window):
        v = (get_std(x_lefts[i:i+window]) + get_std(x_rights[i:i+window])) / 2.0
        sig.append(v)
        
    print(f"Vertical range: {y_range[0]} to {y_range[-1]}")
    # Sample variances to see profile
    print("Vertical Variance Sample (every 100px):")
    for i in range(0, len(sig), 100):
        print(f"Y={y_range[i]}: {sig[i]:.3f}")
        
    # Save for plan creation
    data = {
        "y": y_range,
        "variance": sig,
        "lefts": x_lefts,
        "rights": x_rights
    }
    with open(os.path.join(output_dir, "vertical_signal_research.json"), 'w') as f:
        json.dump(data, f)

if __name__ == "__main__":
    analyze()
