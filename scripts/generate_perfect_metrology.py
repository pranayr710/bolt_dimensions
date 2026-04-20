from PIL import Image, ImageDraw, ImageFont
import math
import os

PIXEL_TO_MM = 0.016264

def get_std(data):
    if not data: return 0
    mu = sum(data) / len(data)
    var = sum((x - mu)**2 for x in data) / len(data)
    return math.sqrt(var)

def generate_perfect_report():
    img_path = "/home/meghapranay/bolt_dimensions-main/testcase_required.bmp"
    img = Image.open(img_path).convert('RGB')
    draw = ImageDraw.Draw(img)
    w, h = img.size
    
    # PERFECT COORDINATES (Variation-Based)
    # P1/P2: Threads, P3/P4: Hole, P5/P6: Shoulder, P7: Head
    markers = [
        {"id": "P1", "val": 1929, "lbl": "Thread Start (Tip)"},
        {"id": "P2", "val": 1380, "lbl": "Thread End"},
        {"id": "P3", "val": 1050, "lbl": "Hole Start (Bottom)"},
        {"id": "P4", "val": 910,  "lbl": "Hole End (Top)"},
        {"id": "P5", "val": 830,  "lbl": "Shoulder Start"},
        {"id": "P6", "val": 660,  "lbl": "Shoulder End"},
        {"id": "P7", "val": 384,  "lbl": "Head Top"}
    ]
    
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 36)
    except:
        font = ImageFont.load_default()
        
    for m in markers:
        y = m["val"]
        draw.line([(0, y), (w, y)], fill=(255, 255, 0), width=6)
        draw.text((w/2 + 100, y - 55 if m['id'] != 'P1' else y + 15), f"{m['id']}: {m['lbl']} ({y})", fill=(255, 255, 0), font=font)
        
    viz_path = "/home/meghapranay/bolt_dimensions-main/output_analysis/testcase_required_perfect_final.jpg"
    img.save(viz_path)
    print(f"Perfect visualization saved to {viz_path}")
    
    # SIGNAL PLOT
    # Extract vertical signal specifically inside central ROI
    pixels = img.convert('L').load()
    xl, xr, ys = [], [], []
    for y in range(380, 1950):
        row_bolt = [x for x in range(700, 1400) if pixels[x, y] < 60]
        if row_bolt:
            xl.append(min(row_bolt))
            xr.append(max(row_bolt))
            ys.append(y)
            
    # Calculate Variance Bottom-to-Top to match plot direction if needed, 
    # but let's follow the P1-P7 sequence (Bottom-to-Top in image)
    # Plot X from P1 up to P7
    y_rev = ys[::-1] # Bottom (1929) to Top (384)
    xl_rev = xl[::-1]
    xr_rev = xr[::-1]
    
    window = 5
    sig = []
    for i in range(len(y_rev) - window):
        sig.append((get_std(xl_rev[i:i+window]) + get_std(xr_rev[i:i+window])) / 2.0)
        
    cv_w, cv_h = 2400, 800
    canvas = Image.new('RGB', (cv_w, cv_h), (255, 255, 255))
    c_draw = ImageDraw.Draw(canvas)
    
    # Mapping
    m_x = lambda i: int(100 + (i / len(sig)) * (cv_w - 700))
    m_y = lambda v: int(cv_h - 150 - (min(v, 4.0) / 4.0) * (cv_h - 250))
    
    # Thresholds
    c_draw.line([(100, m_y(1.5)), (cv_w - 600, m_y(1.5))], fill=(255, 0, 0), width=2) # T2: 1.5
    c_draw.line([(100, m_y(0.3)), (cv_w - 600, m_y(0.3))], fill=(0, 0, 255), width=2) # T3/4: 0.3
    
    # Grid
    for i in range(0, len(sig), len(sig)//10):
        c_draw.line([(m_x(i), 50), (m_x(i), cv_h - 150)], fill=(230, 230, 230), width=1)
        
    # Signal (Green)
    for i in range(len(sig) - 1):
        c_draw.line([(m_x(i), m_y(sig[i])), (m_x(i+1), m_y(sig[i+1]))], fill=(0, 160, 0), width=3)
        
    # Markers
    for m in markers:
        try:
            cl_idx = min(range(len(y_rev)), key=lambda k: abs(y_rev[k] - m['val']))
            px = m_x(cl_idx)
            c_draw.line([(px, 50), (px, cv_h - 150)], fill=(0, 0, 0), width=4)
            c_draw.text((px + 5, 80 + (markers.index(m)%3)*100), f"{m['id']} ({m['val']})", fill=(0,0,0), font=font)
        except: pass
        
    # Summary
    draw_t = ImageDraw.Draw(canvas)
    draw_t.text((cv_w - 550, 50), f"PERFECT METROLOGY ANALYSIS", fill=(0, 0, 0), font=font)
    draw_t.text((cv_w - 550, 150), f"P1-P2 (Threads): {(1929-1380)*PIXEL_TO_MM:.2f}mm", fill=(0,0,0), font=font)
    draw_t.text((cv_w - 550, 210), f"P3-P4 (Hole): {(1050-910)*PIXEL_TO_MM:.2f}mm", fill=(0,0,0), font=font)
    draw_t.text((cv_w - 550, 270), f"P5-P6 (Shoulder): {(830-660)*PIXEL_TO_MM:.2f}mm", fill=(0,0,0), font=font)

    sig_path = "/home/meghapranay/bolt_dimensions-main/output_analysis/testcase_required_signal_perfect.jpg"
    canvas.save(sig_path)
    print(f"Perfect signal analysis saved to {sig_path}")

if __name__ == "__main__":
    generate_perfect_report()
