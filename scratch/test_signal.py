import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os

# STANDARDS
B_THRESH = 110

def generate_variation_map(img_path, out_path):
    img = Image.open(img_path).convert('L')
    pix = img.load()
    w, h = img.size
    
    # 1. Detect CX
    cx = w // 2
    row_center = [x for x in range(cx-500, cx+500) if pix[x, h//2] < B_THRESH]
    if row_center: cx = (min(row_center) + max(row_center)) // 2

    # 2. Extract Widths
    widths = np.zeros(h)
    for y in range(h):
        dark_xs = [x for x in range(cx-600, cx+600) if pix[x, y] < B_THRESH]
        if dark_xs:
             widths[y] = max(dark_xs) - min(dark_xs)

    # 3. Create Visualization (Horizontal Plot like the reference)
    # Reference style: Horizontal signal, Green line, P-lines marked.
    plot_w, plot_h = 2400, 800
    plot = Image.new('RGB', (plot_w, plot_h), (255, 255, 255))
    draw = ImageDraw.Draw(plot)
    
    # Normalize widths for plotting
    min_w, max_w = np.min(widths[widths>0]), np.max(widths)
    def scale_w(w): return 700 - ((w - min_w) / (max_w - min_w) * 600)
    def scale_x(y): return (y / h) * plot_w
    
    # Draw Signal
    points = []
    for y in range(h):
        if widths[y] > 0:
            points.append((scale_x(y), scale_w(widths[y])))
    
    if len(points) > 1:
        draw.line(points, fill=(50, 200, 50), width=3)

    # Draw Grid/Baselines
    draw.line([(0, 400), (plot_w, 400)], fill=(200, 200, 255), width=1) # Baseline
    
    # Marker Detection (Simple for research)
    p1 = np.where(widths > 0)[0][-1]
    p7 = np.where(widths > 0)[0][0]
    
    for p, lbl in [(p1, "P1"), (p7, "P7")]:
        px = scale_x(p)
        draw.line([(px, 50), (px, 750)], fill=(0,0,0), width=2)
        draw.text((px-20, 20), lbl, fill=(0,0,0))

    plot.save(out_path)
    print(f"Research plot saved to {out_path}")

if __name__ == "__main__":
    generate_variation_map(
        "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main/validtestcases/testcase_required.bmp",
        "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main/scratch/variation_research_plot.jpg"
    )
