from PIL import Image
import numpy as np
import json
import os

PROJECT_ROOT = "/home/meghapranay/bolt_dimensions-main"
img_path = os.path.join(PROJECT_ROOT, "testcase_required.bmp")
output_dir = os.path.join(PROJECT_ROOT, "scratch")

def get_boundary_points(img_path):
    img = Image.open(img_path).convert('L')
    arr = np.array(img)
    # Simple binary threshold (industrial bolts are usually dark on light)
    # Using a threshold that separates the bolt
    thresh_val = np.mean(arr) * 0.5 # Heuristic
    mask = arr < thresh_val
    
    # Get all foreground points
    y_coords, x_coords = np.where(mask)
    if len(x_coords) == 0:
        raise Exception("No bolt detected in image")
        
    min_x, max_x = np.min(x_coords), np.max(x_coords)
    x_range = np.arange(min_x, max_x + 1)
    
    yt = []
    yb = []
    
    for x in x_range:
        col_indices = np.where(x_coords == x)[0]
        if len(col_indices) > 0:
            y_vals = y_coords[col_indices]
            yt.append(np.min(y_vals))
            yb.append(np.max(y_vals))
        else:
            # fill gap if any (unlikely for a solid bolt)
            yt.append(yt[-1] if yt else 0)
            yb.append(yb[-1] if yb else arr.shape[0])
            
    return x_range, np.array(yt), np.array(yb)

def analyze_signal(x_range, yt, yb):
    window = 5
    vars_raw = []
    for i in range(len(x_range) - window):
        v = (np.std(yt[i:i+window]) + np.std(yb[i:i+window])) / 2.0
        vars_raw.append(v)
    return np.array(vars_raw)

def main():
    xr, yt, yb = get_boundary_points(img_path)
    sig = analyze_signal(xr, yt, yb)
    
    data = {
        "x": xr.tolist(),
        "signal": sig.tolist(),
        "min_x": int(xr[0]),
        "max_x": int(xr[-1])
    }
    
    with open(os.path.join(output_dir, "bolt_signal_research.json"), 'w') as f:
        json.dump(data, f)
    
    print(f"Signal analysis complete. Min X: {xr[0]}, Max X: {xr[-1]}, Signal Length: {len(sig)}")

if __name__ == "__main__":
    main()
