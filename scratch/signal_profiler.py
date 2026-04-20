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

def profile():
    img = Image.open(img_path).convert('L')
    pixels = img.load()
    w, h = img.size
    
    # 1. Get profiles
    x_range = []
    y_tops = []
    y_bots = []
    for x in range(w):
        col = []
        for y in range(h):
            if pixels[x, y] > 100: col.append(y)
        if col:
            x_range.append(x)
            y_tops.append(min(col))
            y_bots.append(max(col))
            
    # 2. Calculate Variance Signal
    window = 5
    sig = []
    for i in range(len(x_range) - window):
        v = (get_std(y_tops[i:i+window]) + get_std(y_bots[i:i+window])) / 2.0
        sig.append(v)
        
    # 3. Scan for "Perfect Thresholds"
    # Current candidates: 1.5, 0.3, 0.5, 1.0
    
    print(f"Total width: {w}, Bolt range: {x_range[0]} to {x_range[-1]}")
    
    # P2: Thread End (Where variance drops < T)
    # P3: Shank Start (Where variance stabilizes < T_smooth)
    # P4: Shank End (Where variance rises > T_jump)
    
    print("\n--- Variance Analysis ---")
    thresholds = [0.2, 0.3, 0.5, 1.0, 1.5, 2.0, 5.0, 10.0]
    for t in thresholds:
        # Find first index where signal drops below t for 50px
        p_drop = -1
        count = 0
        for i, v in enumerate(sig):
            if v < t: count += 1
            else: count = 0
            if count > 50:
                p_drop = x_range[i-50]
                break
        
        # Find first index where signal jumps above t for 50px (from right or middle)
        p_jump = -1
        count = 0
        if p_drop != -1:
            start_idx = x_range.index(p_drop) + 100
            for i in range(start_idx, len(sig)):
                if sig[i] > t: count += 1
                else: count = 0
                if count > 20: 
                    p_jump = x_range[i-20]
                    break
        
        print(f"Threshold {t:3.1f}: Drop @ {p_drop:4}, Jump @ {p_jump:4}")

if __name__ == "__main__":
    profile()
