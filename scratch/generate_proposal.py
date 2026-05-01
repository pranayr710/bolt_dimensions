import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os

def generate_proposal(img_path, proposal_path):
    img = Image.open(img_path).convert('L')
    pix = img.load()
    w, h = img.size
    
    # 1. Width Extraction
    # Use a more robust cx detection
    cx = w // 2
    row = [pix[x, h//2] for x in range(cx-500, cx+500)]
    cx = (min([i for i, v in enumerate(row) if v < 110]) + max([i for i, v in enumerate(row) if v < 110])) // 2 + (cx-500)
    
    widths = np.zeros(h)
    for y in range(h):
        dark_xs = [x for x in range(cx-600, cx+600) if pix[x, y] < 110]
        if dark_xs:
            widths[y] = max(dark_xs) - min(dark_xs)

    # 2. Transition Detection (The "Auto-Fixing" Logic)
    valid_y = np.where(widths > 50)[0]
    p1 = max(valid_y)
    p7 = min(valid_y)
    
    # Find P5/P6 (Shoulder) - Sharpest jumps in top half
    grad = np.abs(np.diff(widths, prepend=0))
    region_head = np.arange(p7, p7 + (p1-p7)//3)
    p56_indices = region_head[np.argsort(grad[region_head])[-10:]]
    p6 = min(p56_indices)
    p5 = max(p56_indices)
    
    # Find P2 (Thread End) - Where width stabilizes or jitter drops
    # Thread part is bottom, so search from P1 upwards
    p2 = p1
    for y in range(p1-100, p5, -1):
        # Calculate local variance to find where thread "oscillations" end
        window = widths[y-15:y+15]
        if np.std(window) < 1.5: 
            p2 = y
            break
            
    # Find P3/P4 (Hole) - Shoulders are P5/P6. Hole is between P2 and P5.
    region_mid = np.arange(p5, p2)
    # The hole shows as a local variation in width in this specific bolt
    p34_indices = region_mid[np.argsort(grad[region_mid])[-20:]]
    # filter for peaks separated by at least 100px
    p3 = max(p34_indices)
    p4 = min(p34_indices)

    points = {"P1": p1, "P2": p2, "P3": p3, "P4": p4, "P5": p5, "P6": p6, "P7": p7}

    # 3. Plotting
    pw, ph = 2000, 600
    plot = Image.new('RGB', (pw, ph), (255, 255, 255))
    draw = ImageDraw.Draw(plot)
    
    # Scale Y to X (Horizontal plot)
    def to_x(y): return ((p1 - y) / (p1 - p7)) * (pw - 200) + 100
    def to_y(w): return ph - 100 - (w / 1000 * 400) # Baseline at ph-100
    
    # Plot Width Signal
    pts = []
    for y in range(p7, p1):
        if widths[y] > 0:
            pts.append((to_x(y), to_y(widths[y])))
    draw.line(pts, fill=(34, 180, 45), width=2)
    
    # Plot Markers
    try: font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    except: font = ImageFont.load_default()

    for name, py in points.items():
        px = to_x(py)
        draw.line([(px, 50), (px, ph-50)], fill=(0,0,0, 100), width=1)
        draw.text((px-20, ph-40), f"{name}\n({py})", fill=(0,0,0), font=font)

    # Highlight metrics
    scale = 0.0203883
    draw.text((10, 10), f"PROPOSED VARIATION MAP | AUTO-DETECTION v2", fill=(0,0,0), font=font)
    draw.text((10, 40), f"P1-P2 (Threads): {abs(p1-p2)*scale:.2f}mm", fill=(0,0,0), font=font)
    draw.text((10, 70), f"P3-P4 (Hole): {abs(p3-p4)*scale:.2f}mm", fill=(0,0,0), font=font)

    plot.save(proposal_path)
    return points

if __name__ == "__main__":
    generate_proposal(
        "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main/validtestcases/testcase_required.bmp",
        "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main/scratch/proposal_graph.jpg"
    )
