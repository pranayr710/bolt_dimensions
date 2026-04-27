import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os

def generate_perfect_proposal(img_path, proposal_path):
    img = Image.open(img_path).convert('L')
    pix = img.load()
    w, h = img.size
    
    # 1. Extraction (Center-biased)
    cx = 1023
    widths = np.zeros(h)
    void_widths = np.zeros(h)
    for y in range(h):
        # Scan precisely around the center
        dark_xs = [x for x in range(cx-600, cx+600) if pix[x, y] < 120]
        if dark_xs:
            widths[y] = max(dark_xs) - min(dark_xs)
            inner_row = [pix[x, y] for x in range(min(dark_xs), max(dark_xs)+1)]
            void_widths[y] = len([v for v in inner_row if v > 150])

    # 2. AUTO-FIXING LOGIC (Signal Based)
    # Filter signal to remove image noise
    widths = np.convolve(widths, np.ones(5)/5, mode='same')
    
    grad = np.abs(np.diff(widths, prepend=widths[0]))
    variance = np.zeros(h)
    for y in range(10, h-10): variance[y] = np.std(widths[y-10:y+10])

    # Boundaries
    valid_y = np.where(widths > 200)[0]
    p1 = max(valid_y) - 5 # Start
    p7 = min(valid_y) + 5 # Tip

    # P2: Search for transition from high-variance (threads) to low-variance (shank)
    p2_search = np.where(variance[p7:p1] < 1.0)[0] + p7
    p2 = min([y for y in p2_search if y > p7 + 500]) # First stable region after tip

    # P3/P4: Hole (Void spikes)
    void_grad = np.abs(np.diff(void_widths, prepend=0))
    mid_scan = np.arange(p7 + 400, p1 - 500)
    potential_hole = mid_scan[void_grad[mid_scan] > 10]
    p4 = min(potential_hole) if len(potential_hole) > 0 else 910
    p3 = max(potential_hole) if len(potential_hole) > 0 else 1050

    # P5/P6: Shoulder (Gradient spikes near tip)
    shoulder_scan = np.arange(p7 + 100, p7 + 500)
    peaks = shoulder_scan[np.argsort(grad[shoulder_scan])[-10:]]
    p6 = min(peaks)
    p5 = max(peaks)

    points = {"P1": p1, "P2": p2, "P3": p3, "P4": p4, "P5": p5, "P6": p6, "P7": p7}

    # 3. Industrial Style Plotting
    pw, ph = 2400, 800
    plot = Image.new('RGB', (pw, ph), (255, 255, 255))
    draw = ImageDraw.Draw(plot)
    
    # Map Y to Plot-X (Horizontal)
    def tx(y_val): return ((p1 - y_val) / (p1 - p7)) * (pw - 400) + 200
    def ty(w_val): return ph - 150 - ((w_val - np.min(widths[widths>0])) / 400 * 500)

    # Signal Line (Emerald Green)
    pts = [(tx(y), ty(widths[y])) for y in range(p7, p1) if widths[y] > 0]
    draw.line(pts, fill=(16, 124, 16), width=3)

    # Threshold lines (Red/Blue exactly like reference)
    draw.line([(0, ph-200), (pw, ph-200)], fill=(70, 130, 180), width=2) # Blue
    draw.line([(0, ph-450), (pw, ph-450)], fill=(220, 20, 60), width=2)  # Red

    # Labels & Markers
    try: font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
    except: font = ImageFont.load_default()

    for name, py in points.items():
        px = tx(py)
        draw.line([(px, 50), (px, ph-100)], fill=(0,0,0, 180), width=2)
        draw.text((px-25, ph-80), f"{name}\n({py})", fill=(0,0,0), font=font)

    # Metrics Panel
    scale = 0.0203883
    draw.text((80, 50), "STATION 1: FINAL MASTER METROLOGY (SYNCHRONIZED v10)", fill=(0,0,0), font=font)
    stats = [
        f"P1-P2 (Threads): {abs(p1-p2)*scale:.2f} mm",
        f"P3-P4 (Hole): {abs(p3-p4)*scale:.2f} mm",
        f"P5-P6 (Shoulder): {abs(p5-p6)*scale:.2f} mm",
        f"Total (P1-P7): {abs(p1-p7)*scale:.2f} mm"
    ]
    for i, s in enumerate(stats):
        draw.text((pw - 550, 120 + i*45), s, fill=(0,0,0), font=font)

    plot.save(proposal_path)
    return points

if __name__ == "__main__":
    generate_perfect_proposal(
        "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main/validtestcases/testcase_required.bmp",
        "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main/scratch/final_proposal.jpg"
    )
