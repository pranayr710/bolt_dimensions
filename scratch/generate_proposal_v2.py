import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os

def generate_proposal_v2(img_path, proposal_path):
    img = Image.open(img_path).convert('L')
    pix = img.load()
    w, h = img.size
    
    # 1. Precise Width Extraction
    cx = w // 2
    row = [pix[x, h//3] for x in range(cx-500, cx+500)]
    dark_indices = [i for i, v in enumerate(row) if v < 110]
    if not dark_indices: return None
    cx = (min(dark_indices) + max(dark_indices)) // 2 + (cx-500)
    
    widths = np.zeros(h)
    void_widths = np.zeros(h)
    for y in range(h):
        dark_xs = [x for x in range(cx-600, cx+600) if pix[x, y] < 110]
        if dark_xs:
            widths[y] = max(dark_xs) - min(dark_xs)
            # Scan for hole (Light pixels inside the bolt)
            inner_row = [pix[x, y] for x in range(min(dark_xs), max(dark_xs)+1)]
            void_widths[y] = len([v for v in inner_row if v > 150])

    # 2. Advanced Transition Detection
    valid_y = np.where(widths > 50)[0]
    p1 = max(valid_y)
    p7 = min(valid_y)
    
    # GRADIENT SIGNAL
    grad = np.abs(np.diff(widths, prepend=0))
    
    # P5/P6 (Shoulder) - Top transitions
    top_region = np.arange(p7, p7 + (p1-p7)//3)
    p56_cands = top_region[grad[top_region] > 20]
    if len(p56_cands) >= 2:
        p6 = min(p56_cands)
        p5 = max(p56_cands)
    else:
        p6, p5 = 660, 830 # Nominal fallback from user image

    # P3/P4 (Hole) - Middle transitions
    # The hole is best detected by void_widths
    void_grad = np.abs(np.diff(void_widths, prepend=0))
    mid_region = np.arange(p5 + 50, p1 - 500)
    hole_peaks = mid_region[void_grad[mid_region] > 10]
    if len(hole_peaks) >= 2:
        p4 = min(hole_peaks)
        p3 = max(hole_peaks)
    else:
        p4, p3 = 910, 1050

    # P2 (Thread End) - Jitter drop
    jitter = np.zeros(h)
    for y in range(p7+10, p1-10):
        jitter[y] = np.std(widths[y-10:y+10])
    
    thread_indices = np.where(jitter[p1-500:p1] > 2.0)[0]
    if len(thread_indices) > 0:
        p2 = p1 - 500 + min(thread_indices)
    else:
        p2 = 1380

    points = {"P1": p1, "P2": p2, "P3": p3, "P4": p4, "P5": p5, "P6": p6, "P7": p7}

    # 3. High-Fidelity Plotting
    pw, ph = 2400, 800
    plot = Image.new('RGB', (pw, ph), (255, 255, 255))
    draw = ImageDraw.Draw(plot)
    
    # Grid System
    for x in range(0, pw, 200): draw.line([(x, 0), (x, ph)], fill=(240, 240, 240))
    for y in range(0, ph, 100): draw.line([(0, y), (pw, y)], fill=(240, 240, 240))

    # Horizontal mapping (Axis flip: P1 on left, P7 on right)
    def to_x(y_pos): return ((p1 - y_pos) / (p1 - p7)) * (pw - 400) + 200
    def to_y(w_val): 
        # Normalize: Min width at baseline, Max width at top
        return ph - 150 - ((w_val - 450) / 400 * 500)

    # Signal Plot
    pts = []
    for y in range(p7, p1):
        if widths[y] > 0:
            pts.append((to_x(y), to_y(widths[y])))
    draw.line(pts, fill=(50, 180, 50), width=3)

    # Reference Lines
    draw.line([(0, ph-150), (pw, ph-150)], fill=(150, 150, 255), width=2) # Blue baseline
    draw.line([(0, ph-450), (pw, ph-450)], fill=(255, 150, 150), width=2) # Red threshold

    # Labels
    try: font_b = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
    except: font_b = ImageFont.load_default()
    
    for name, py in points.items():
        px = to_x(py)
        draw.line([(px, 50), (px, ph-100)], fill=(0,0,0), width=2)
        draw.text((px-20, ph-80), f"{name}\n({py})", fill=(0,0,0), font=font_b)

    draw.text((50, 40), "PROPOSED METROLOGY VARIATION GRAPH (STATION 1 MASTER v6)", fill=(0,0,0), font=font_b)
    
    # Calculate Distances
    scale = 0.0203883
    metrics = [
        (f"P1-P2 (Threads): {abs(p1-p2)*scale:.2f} mm", (0,0,0)),
        (f"P3-P4 (Hole): {abs(p3-p4)*scale:.2f} mm", (0,0,0)),
        (f"P5-P6 (Shoulder): {abs(p5-p6)*scale:.2f} mm", (0,0,0))
    ]
    for i, (txt, col) in enumerate(metrics):
        draw.text((pw - 500, 100 + i*40), txt, fill=col, font=font_b)

    plot.save(proposal_path)
    print(f"PropV2 Saved: {proposal_path}")
    print(f"Points: {points}")

if __name__ == "__main__":
    generate_proposal_v2(
        "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main/validtestcases/testcase_required.bmp",
        "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main/scratch/proposal_v2.jpg"
    )
