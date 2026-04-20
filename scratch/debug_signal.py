from PIL import Image
import numpy as np
import json
import os

PROJECT_ROOT = "/home/meghapranay/bolt_dimensions-main"
img_path = os.path.join(PROJECT_ROOT, "testcase_required.bmp")

def get_signal(img_path):
    img = Image.open(img_path).convert('L')
    arr = np.array(img)
    # Otsu-like thresholding manual implementation
    # Industrial bolts: dark on light.
    hist, bins = np.histogram(arr, bins=256, range=(0, 256))
    # Simple threshold: 128 if not sure, but let's take a better guess
    # Usually the background is very bright (200+) and bolt is dark (<100)
    thresh = 120 
    mask = arr < thresh
    
    y_coords, x_coords = np.where(mask)
    if len(x_coords) == 0: return None
    
    min_x, max_x = np.min(x_coords), np.max(x_coords)
    x_range = np.arange(min_x, max_x + 1)
    
    yt = []
    yb = []
    for x in x_range:
        col = y_coords[x_coords == x]
        if len(col) > 0:
            yt.append(np.min(col))
            yb.append(np.max(col))
        else:
            yt.append(yt[-1] if yt else 0)
            yb.append(yb[-1] if yb else arr.shape[0])
            
    yt = np.array(yt)
    yb = np.array(yb)
    
    window = 5
    vars = []
    for i in range(len(x_range) - window):
        v = (np.std(yt[i:i+window]) + np.std(yb[i:i+window])) / 2.0
        vars.append(v)
    return x_range, np.array(vars)

def main():
    res = get_signal(img_path)
    if res is None:
        print("Failed to get signal")
        return
    x_range, vars = res
    
    # Dump suspicious regions to analyze
    # We want to see where transitions happen.
    print(f"X range: {x_range[0]} to {x_range[-1]}")
    print("Variance signal sample (every 50px):")
    for i in range(0, len(vars), 50):
        print(f"X={x_range[i]}: {vars[i]:.4f}")

    # Analyze specifically around likely transition points
    # From C++: Tip=772, T-S=819, S-S=1305, Head=1338
    # Let's check these regions
    for target in [772, 819, 1305, 1338]:
        idx = np.abs(x_range - target).argmin()
        print(f"--- Around X={target} ---")
        start = max(0, idx - 10)
        end = min(len(vars), idx + 10)
        for j in range(start, end):
            print(f"X={x_range[j]}: {vars[j]:.4f}")

if __name__ == "__main__":
    main()
