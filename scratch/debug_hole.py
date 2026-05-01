import numpy as np
from PIL import Image
import os

def analyze_signals():
    img_path = "validtestcases/testcase_required.bmp"
    img = Image.open(img_path).convert('L')
    pix = img.load()
    w, h = img.size
    cx = 1023
    
    widths = np.zeros(h)
    void_widths = np.zeros(h)
    for y in range(h):
        dark_xs = [x for x in range(cx-600, cx+600) if pix[x, y] < 120]
        if dark_xs:
            widths[y] = max(dark_xs) - min(dark_xs)
            inner_row = [pix[x, y] for x in range(min(dark_xs), max(dark_xs)+1)]
            void_widths[y] = len([v for v in inner_row if v > 150])

    # Let's see some samples of void_widths in the middle
    print("--- Void Width Samples (Middle Region) ---")
    center_y = 1000
    for y in range(center_y-50, center_y+50, 10):
        print(f"Y={y} VoidW={void_widths[y]}")

    # Calculate Gradient of Void Width
    v_grad = np.abs(np.diff(void_widths, prepend=0))
    print("\n--- Void Gradient Samples ---")
    for y in range(center_y-100, center_y+100, 10):
        if v_grad[y] > 5:
            print(f"Y={y} VoidGrad={v_grad[y]}")

if __name__ == "__main__":
    analyze_signals()
