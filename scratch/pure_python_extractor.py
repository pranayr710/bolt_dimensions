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
    width, height = img.size
    pixels = img.load()
    
    # Thresholding to find bolt
    # We'll sample 5% of height to find background level
    bg_sample = []
    for x in range(0, width, 50):
        bg_sample.append(pixels[x, 0])
    avg_bg = sum(bg_sample) / len(bg_sample)
    bolt_thresh = avg_bg * 0.6
    
    x_range = []
    y_tops = []
    y_bots = []
    
    for x in range(width):
        column = []
        for y in range(height):
            if pixels[x, y] < bolt_thresh:
                column.append(y)
        
        if column:
            x_range.append(x)
            y_tops.append(min(column))
            y_bots.append(max(column))
            
    if not x_range:
        print("No bolt found")
        return

    # Calculate rolling standard deviation with window 5
    window = 5
    sig_vars = []
    for i in range(len(x_range) - window):
        std_top = get_std(y_tops[i:i+window])
        std_bot = get_std(y_bots[i:i+window])
        sig_vars.append((std_top + std_bot) / 2.0)
    
    # Save the data for analysis
    data = {
        "x": x_range,
        "variance": sig_vars,
        "width": width
    }
    
    with open(os.path.join(output_dir, "pure_python_signal.json"), 'w') as f:
        json.dump(data, f)
        
    print(f"Signal extraction successful. P1 (Start) is at X={x_range[0]}")
    # Sample every 100px for a quick look
    print("Variance Sample:")
    for i in range(0, len(sig_vars), 100):
        print(f"X={x_range[i]}: {sig_vars[i]:.3f}")

if __name__ == "__main__":
    analyze()
