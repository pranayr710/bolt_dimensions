from PIL import Image
import os

def analyze():
    img = Image.open("/home/meghapranay/bolt_dimensions-main/testcase_required.bmp").convert('L')
    w, h = img.size
    pixels = img.load()
    
    print("--- 100% Accuracy Feature Scan ---")
    
    # 1. Precise Hole Bounds
    # Scan from Y=800 to 1200, check central pixels
    hole_y = []
    for y in range(800, 1200):
        # average 10 pixels at the center
        sample = [pixels[x, y] for x in range(w//2 - 5, w//2 + 5)]
        avg = sum(sample) / len(sample)
        if avg > 150: # The hole is very bright
            hole_y.append(y)
    
    if hole_y:
        h_start, h_end = min(hole_y), max(hole_y)
        print(f"Hole Visual Bounds: Y={h_start} to Y={h_end} (Length: {h_end - h_start})")
    
    # 2. Precise Shoulder Expansion
    # Scan from Y=600 to 900, check width
    shoulder_y = []
    for y in range(600, 900):
        row_bolt = [x for x in range(700, 1400) if pixels[x, y] < 60]
        if row_bolt:
            width = max(row_bolt) - min(row_bolt)
            if width > 650:
                shoulder_y.append(y)
    
    if shoulder_y:
        s_start, s_end = min(shoulder_y), max(shoulder_y)
        print(f"Shoulder Visual Bounds: Y={s_start} to Y={s_end} (Length: {s_end - s_start})")

    # 3. Precise Thread End
    # Threads are at the bottom. We look for where the width stops oscillating.
    # Scan from P1 (1929) upwards.
    # We step up and check if the width is stable for 10 consecutive pixels.
    widths = []
    for y in range(1930, 1300, -1):
        row_bolt = [x for x in range(700, 1400) if pixels[x, y] < 60]
        if row_bolt:
            widths.append((y, max(row_bolt) - min(row_bolt)))
            
    # Find the transition from oscillating width to stable width
    # Threads have high width variation
    for i in range(10, len(widths)):
        w_sample = [w[1] for w in widths[i-10:i]]
        w_var = max(w_sample) - min(w_sample)
        if w_var < 5: # Stable shank
            print(f"Threads Visually End at: Y={widths[i][0]}")
            break

if __name__ == "__main__":
    analyze()
