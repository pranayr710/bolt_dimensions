from PIL import Image, ImageDraw, ImageFont
import math
import os

PIXEL_TO_MM = 0.016264

def get_std(data):
    if not data: return 0
    mu = sum(data) / len(data)
    var = sum((x - mu)**2 for x in data) / len(data)
    return math.sqrt(var)

def generate_final_report():
    img_path = "/home/meghapranay/bolt_dimensions-main/testcase_required.bmp"
    img = Image.open(img_path).convert('RGB')
    draw = ImageDraw.Draw(img)
    w, h = img.size
    
    # PINPOINTED COORDINATES
    # Matches user's manual red lines exactly
    markers = [
        {"id": "P1", "val": 1932, "lbl": "Tip End"},
        {"id": "P2", "val": 1280, "lbl": "Thread Start"},
        {"id": "P3", "val": 1120, "lbl": "Thread/Shank Transition"},
        {"id": "P4", "val": 1033, "lbl": "Hole Exit"},
        {"id": "P5", "val": 840,  "lbl": "Shoulder Base"},
        {"id": "P6", "val": 762,  "lbl": "Shoulder Start"},
        {"id": "P7", "val": 384,  "lbl": "Head Top"}
    ]
    
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 36)
    except:
        font = ImageFont.load_default()
        
    for m in markers:
        y = m["val"]
        draw.line([(0, y), (w, y)], fill=(255, 255, 0), width=6)
        draw.text((w/2 + 100, y - 55 if m['id'] != 'P1' else y + 10), f"{m['id']}: {m['lbl']} ({y})", fill=(255, 255, 0), font=font)
        
    # Save segmented visualization
    viz_path = "/home/meghapranay/bolt_dimensions-main/output_analysis/testcase_required_semantic_final.jpg"
    img.save(viz_path)
    print(f"Segmented visualization saved to {viz_path}")
    
    # 2. Generate Corrective Signal Plot
    # Re-extracting for high-resolution
    pixels = img.convert('L').load()
    xl = []
    xr = []
    ys = []
    for y in range(380, 1950):
        row_bolt = [x for x in range(700, 1400) if pixels[x, y] < 60]
        if row_bolt:
            xl.append(min(row_bolt))
            xr.append(max(row_bolt))
            ys.append(y)
            
    window = 5
    sig = []
    for i in range(len(ys) - window):
        sig.append((get_std(xl[i:i+window]) + get_std(xr[i:i+window])) / 2.0)
        
    cv_w, cv_h = 2400, 800
    canvas = Image.new('RGB', (cv_w, cv_h), (255, 255, 255))
    c_draw = ImageDraw.Draw(canvas)
    
    m_x = lambda i: int(100 + (i / len(sig)) * (cv_w - 700))
    m_y = lambda v: int(cv_h - 150 - (min(v, 4.0) / 4.0) * (cv_h - 250))
    
    # Thresholds
    c_draw.line([(100, m_y(1.5)), (cv_w - 600, m_y(1.5))], fill=(255, 0, 0), width=2)
    c_draw.line([(100, m_y(0.3)), (cv_w - 600, m_y(0.3))], fill=(0, 0, 255), width=2)
    
    # Signal
    for i in range(len(sig) - 1):
        c_draw.line([(m_x(i), m_y(sig[i])), (m_x(i+1), m_y(sig[i+1]))], fill=(0, 160, 0), width=3)
        
    for m in markers:
        try:
            cl_idx = min(range(len(ys)), key=lambda k: abs(ys[k] - m['val']))
            px = m_x(cl_idx)
            c_draw.line([(px, 50), (px, cv_h - 150)], fill=(0, 0, 0), width=4)
            c_draw.text((px + 5, 80 + (markers.index(m)%3)*80), f"{m['id']} ({m['val']})", fill=(0,0,0), font=font)
        except: pass
        
    sig_path = "/home/meghapranay/bolt_dimensions-main/output_analysis/testcase_required_signal_final.jpg"
    canvas.save(sig_path)
    print(f"Signal analysis plot saved to {sig_path}")

if __name__ == "__main__":
    if not os.path.exists("/home/meghapranay/bolt_dimensions-main/output_analysis"):
        os.makedirs("/home/meghapranay/bolt_dimensions-main/output_analysis")
    generate_final_report()
