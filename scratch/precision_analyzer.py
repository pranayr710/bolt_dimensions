from PIL import Image
import numpy as np

def analyze_transitions():
    img = Image.open("/home/meghapranay/bolt_dimensions-main/testcase_required.bmp").convert('L')
    w, h = img.size
    pixels = np.array(img)
    
    # Analyze transitions around the requested points
    # P2: Thread end (current 1380). Move "a bit above" -> lower Y.
    # We look for the last significant zigzag peak from bottom up.
    
    # P3: Hole bottom (current 1050). Move "a bit below" -> higher Y.
    # P4: Hole top (current 910). Move "a bit high" -> lower Y.
    
    # P5: Shoulder bottom (current 830). Move "a bit high" -> lower Y.
    
    print("--- Detailed transition scan ---")
    
    # 1. Thread-Shank Transition (P2)
    # Scan from 1450 down to 1300
    for y in range(1450, 1300, -2):
        row = pixels[y, 700:1400]
        bolt_x = np.where(row < 60)[0]
        if len(bolt_x) > 0:
            edge_x_std = np.std([bolt_x[0], bolt_x[-1]]) # Placeholder for complex zigzag check
            # Real zigzag check: Row-to-row width variance
            pass
            
    # I'll use a more robust logic: 
    # Find the hole bounds by central intensity
    hole_y = []
    for y in range(800, 1200):
        center_pixels = pixels[y, w//2 - 50 : w//2 + 50]
        if np.mean(center_pixels) > 120: # Internal light
            hole_y.append(y)
    if hole_y:
        print(f"Hole found from Y={min(hole_y)} to Y={max(hole_y)}")
        
    # Find Shoulder bounds by width jump
    widths = []
    for y in range(600, 900):
        row = pixels[y, 600:1500]
        bolt_x = np.where(row < 60)[0]
        widths.append(len(bolt_x))
    
    # Find where width > 650 (Shank is around 566)
    shoulder_y = [y for i, y in enumerate(range(600, 900)) if widths[i] > 650]
    if shoulder_y:
        print(f"Shoulder found from Y={min(shoulder_y)} to Y={max(shoulder_y)}")

if __name__ == "__main__":
    analyze_transitions()
