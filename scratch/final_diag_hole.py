import numpy as np
from PIL import Image
import os

def final_diag():
    img_path = "validtestcases/testcase_required.bmp"
    img = Image.open(img_path).convert('L')
    pix = img.load()
    w, h = img.size
    cx = 1023
    
    void_widths = np.zeros(h)
    for y in range(h):
        dark_xs = [x for x in range(cx-600, cx+600) if pix[x, y] < 120]
        if dark_xs:
            inner_row = [pix[x, y] for x in range(min(dark_xs)+10, max(dark_xs)-10)]
            # High threshold for true hole light
            void_widths[y] = len([v for v in inner_row if v > 150])

    # Find the cluster of high void_width (The Hole)
    hole_cluster = np.where(void_widths > 150)[0]
    if len(hole_cluster) > 50:
         print(f"Hole Region Detected: {min(hole_cluster)} to {max(hole_cluster)}")
    else:
         print("Hole Region NOT detected with T=150")
         # Check max void_width
         print(f"Max void_width observed: {np.max(void_widths)}")

if __name__ == "__main__":
    final_diag()
