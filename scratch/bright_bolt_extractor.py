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
    
    # Thresholding: Bolt is bright (~200), Background is dark (~0)
    bolt_thresh = 100 
    
    x_range = []
    y_tops = []
    y_bots = []
    
    for x in range(width):
        column = []
        for y in range(height):
            if pixels[x, y] > bolt_thresh:
                column.append(y)
        
        if column:
            x_range.append(x)
            y_tops.append(min(column))
            y_bots.append(max(column))
            
    if not x_range:
        print("No bolt found with threshold > 100")
        return

    # Calculate rolling standard deviation with window 5
    window = 5
    sig_vars = []
    for i in range(len(x_range) - window):
        std_top = get_std(y_tops[i:i+window])
        std_bot = get_std(y_bots[i:i+window])
        sig_vars.append((std_top + std_bot) / 2.0)
    
    # Analyze the signal to find "Perfect Thresholds"
    # We'll also print significant jumps
    print(f"X range: {x_range[0]} to {x_range[-1]}")
    
    # Save the data for analysis
    data = {
        "x": x_range,
        "variance": sig_vars,
        "width": width
    }
    
    with open(os.path.join(output_dir, "bright_bolt_signal.json"), 'w') as f:
        json.dump(data, f)
        
    print("Signal Extraction Results (Sample every 100px):")
    for i in range(0, len(sig_vars), 100):
        print(f"X={x_range[i]}: Var={sig_vars[i]:.3f}")

if __name__ == "__main__":
    analyze()
