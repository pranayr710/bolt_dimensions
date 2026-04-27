import numpy as np
from PIL import Image
import os

# MASTER STANDARDS
MASTER_SCALE = 0.0203883
B_THRESH = 110

def get_variation_signal(widths):
    # Calculate sliding window standard deviation to capture "jitter"
    window = 10
    signal = np.zeros_like(widths)
    for i in range(window, len(widths) - window):
        signal[i] = np.std(widths[i-window:i+window])
    return signal

def analyze_signal():
    img_path = "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main/validtestcases/testcase_required.bmp"
    img = Image.open(img_path).convert('L')
    pix = img.load()
    w, h = img.size
    
    # 1. Width Profile
    cx = 1023 # From previous check
    widths = np.zeros(h)
    for y in range(h):
        dark_xs = [x for x in range(cx-600, cx+600) if pix[x, y] < B_THRESH]
        if dark_xs:
            w_px = max(dark_xs) - min(dark_xs)
            if w_px > 50: widths[y] = w_px

    # 2. Variation Signal
    sig = get_variation_signal(widths)
    
    # 3. Print values at the user's points to see the signal characteristics
    points = {"P1": 1929, "P2": 1380, "P3": 1050, "P4": 910, "P5": 830, "P6": 660, "P7": 384}
    print("--- Signal values at Reference Points ---")
    for name, y in points.items():
        v = sig[y] if y < len(sig) else 0
        w_val = widths[y] if y < len(widths) else 0
        print(f"{name} ({y}): VarSignal={v:.2f}, Width={w_val:.2f}")

    # 4. Search for transitions
    print("\n--- Detected Transitions (Peaks/Drops) ---")
    # Threads: high signal, then drop
    # Hole/Shoulder: locally high signal (gradient)
    for y in range(100, h - 100):
        if sig[y] > 5.0: # Arbitrary threshold for now
             print(f"High Var @ Y={y}: {sig[y]:.2f}")

if __name__ == "__main__":
    analyze_signal()
