from PIL import Image
import math
import json
import os

PROJECT_ROOT = "/home/meghapranay/bolt_dimensions-main"
img_path = os.path.join(PROJECT_ROOT, "testcase_required.bmp")

def get_std(data):
    if not data: return 0
    mu = sum(data) / len(data)
    var = sum((x - mu)**2 for x in data) / len(data)
    return math.sqrt(var)

def analyze():
    img = Image.open(img_path).convert('L')
    pixels = img.load()
    
    # Calibrated ROI from research: X=771 to 1337, Y focused around 1020
    x_range = range(771, 1338)
    yt = []
    yb = []
    
    for x in x_range:
        # Search vertically at this X for the bolt edges
        # We know the bolt is centered around 1020. 
        # Shank diameter is likely small (~ 200px based on width profile)
        # So we search Y from 800 to 1200
        bolt_y = [y for y in range(800, 1250) if pixels[x, y] < 60]
        if bolt_y:
            yt.append(min(bolt_y))
            yb.append(max(bolt_y))
        else:
            yt.append(yt[-1] if yt else 1020)
            yb.append(yb[-1] if yb else 1020)
            
    # Calculate Variance
    window = 5
    sig = []
    for i in range(len(x_range) - window):
        v = (get_std(yt[i:i+window]) + get_std(yb[i:i+window])) / 2.0
        sig.append(v)
        
    print(f"ROI X: {x_range[0]} to {x_range[-1]}")
    print("Variance Sample (every 25px):")
    for i in range(0, len(sig), 25):
        print(f"X={x_range[i]}: Var={sig[i]:.3f}")

if __name__ == "__main__":
    analyze()
