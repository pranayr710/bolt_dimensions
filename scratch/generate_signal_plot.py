from PIL import Image, ImageDraw, ImageFont
import math
import json
import os

PROJECT_ROOT = "/home/meghapranay/bolt_dimensions-main"
img_path = os.path.join(PROJECT_ROOT, "testcase_required.bmp")
output_viz = os.path.join(PROJECT_ROOT, "output_analysis", "testcase_required_signal_analysis.jpg")

PIXEL_TO_MM = 0.016264

def get_std(data):
    if not data: return 0
    mu = sum(data) / len(data)
    var = sum((x - mu)**2 for x in data) / len(data)
    return math.sqrt(var)

def generate_signal_plot():
    img = Image.open(img_path).convert('L')
    w, h = img.size
    pixels = img.load()
    
    y_profile = []
    x_lefts = []
    x_rights = []
    # Scan all rows in the light circle (897 to 2031 approx)
    # But let's just scan 300 to 2000
    for y in range(300, 2032):
        row_bolt = []
        for x in range(w):
            if pixels[x, y] < 50: row_bolt.append(x)
        if row_bolt:
            y_profile.append(y)
            x_lefts.append(min(row_bolt))
            x_rights.append(max(row_bolt))
            
    # Calculate Variance Bottom-to-Top
    y_rev = y_profile[::-1]
    xl_rev = x_lefts[::-1]
    xr_rev = x_rights[::-1]
    
    window = 5
    sig = []
    for i in range(len(y_rev) - window):
        v = (get_std(xl_rev[i:i+window]) + get_std(xr_rev[i:i+window])) / 2.0
        sig.append(v)
        
    # Plotting
    canvas_w, canvas_h = 3000, 1000
    canvas = Image.new('RGB', (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    
    # Mapping
    # X axis: Progress from Tip (0) to Head (len(sig))
    # Y axis: Variance value (0 to 5+)
    m_x = lambda i: int(50 + (i / len(sig)) * (canvas_w - 600))
    m_y = lambda v: int(canvas_h - 150 - (v / 5.0) * (canvas_h - 250))
    
    # Thresholds
    thresholds = [
        (1.5, (255, 0, 0), "T2: 1.5"),
        (1.0, (255, 165, 0), "T6: 1.0"),
        (0.5, (255, 0, 255), "T5: 0.5"),
        (0.3, (0, 0, 255), "T3/4: 0.3")
    ]
    
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        font_large = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 32)
    except:
        font = ImageFont.load_default()
        font_large = ImageFont.load_default()

    for val, col, lbl in thresholds:
        ty = m_y(val)
        draw.line([(50, ty), (canvas_w - 550, ty)], fill=col, width=3)
        draw.text((60, ty - 35), lbl, fill=col, font=font)
        
    # Signal Line (Green)
    for i in range(len(sig) - 1):
        draw.line([(m_x(i), m_y(sig[i])), (m_x(i+1), m_y(sig[i+1]))], fill=(0, 180, 0), width=3)
        
    # Markers (P1-P7)
    # P1: Tip (1932), P2: 1280, P3: 917, P4: 840, P5: 764, P6: 550, P7: 384
    p_targets = [
        ("P1: Start", 1932), ("P2: Thread End", 1280), ("P3: Shank Start", 917),
        ("P4: Shank End", 840), ("P5: Pilot Start", 764), ("P6: Tip Start?", 550),
        ("P7: End", 384)
    ]
    
    for lbl, y_val in p_targets:
        # Find index in y_rev
        try:
            # Find closest Y in y_rev
            closest_idx = min(range(len(y_rev)), key=lambda k: abs(y_rev[k] - y_val))
            px = m_x(closest_idx)
            draw.line([(px, 50), (px, canvas_h - 150)], fill=(0, 0, 0), width=4)
            draw.text((px + 5, 80 + (p_targets.index((lbl, y_val))%3)*100), f"{lbl} ({y_val})", fill=(0, 0, 0), font=font)
        except: pass

    # Summary Stats (Top Right)
    thread_mm = (1932 - 1280) * PIXEL_TO_MM
    shank_mm = (1180 - 840) * PIXEL_TO_MM # Shank is between threads and shoulder
    # Use better estimates
    stats = [
        f"Thread (P1-P2): {thread_mm:.2f} mm",
        f"Shank (P2-P5): {(1280-764)*PIXEL_TO_MM:.2f} mm",
        f"Head (P5-P7): {(764-384)*PIXEL_TO_MM:.2f} mm",
        f"Overall (Sum): {(1932-384)*PIXEL_TO_MM:.2f} mm"
    ]
    for i, s in enumerate(stats):
        draw.text((canvas_w - 530, 50 + i*60), s, fill=(0, 0, 0), font=font_large)

    canvas.save(output_viz)
    print(f"Signal analysis plot saved to {output_viz}")

if __name__ == "__main__":
    generate_signal_plot()
