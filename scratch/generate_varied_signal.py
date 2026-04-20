from PIL import Image, ImageDraw, ImageFont
import math
import os

PIXEL_TO_MM = 0.016264

def get_std(data):
    if not data: return 0
    mu = sum(data) / len(data)
    var = sum((x - mu)**2 for x in data) / len(data)
    return math.sqrt(var)

def generate_varied_signal():
    img = Image.open("/home/meghapranay/bolt_dimensions-main/testcase_required.bmp").convert('L')
    w, h = img.size
    pixels = img.load()
    
    # ROI: Y=384 to 1930. Central columns X=800-1300.
    xl = []
    xr = []
    ys = []
    
    for y in range(380, 1950):
        row_bolt = []
        for x in range(700, 1400):
            if pixels[x, y] < 60:
                row_bolt.append(x)
        if row_bolt:
            xl.append(min(row_bolt))
            xr.append(max(row_bolt))
            ys.append(y)
            
    # Calculate Variance
    window = 5
    sig = []
    for i in range(len(ys) - window):
        v = (get_std(xl[i:i+window]) + get_std(xr[i:i+window])) / 2.0
        sig.append(v)
        
    # Plotting (Head-to-Tip)
    canvas_w, canvas_h = 2400, 800
    canvas = Image.new('RGB', (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    
    m_x = lambda i: int(100 + (i / len(sig)) * (canvas_w - 700))
    m_y = lambda v: int(canvas_h - 150 - (min(v, 4.0) / 4.0) * (canvas_h - 250))
    
    # Thresholds
    draw.line([(100, m_y(1.5)), (canvas_w - 600, m_y(1.5))], fill=(255, 0, 0), width=2) # T=1.5
    draw.line([(100, m_y(0.3)), (canvas_w - 600, m_y(0.3))], fill=(0, 0, 255), width=2) # T=0.3
    
    # Signal (Green)
    for i in range(len(sig) - 1):
        draw.line([(m_x(i), m_y(sig[i])), (m_x(i+1), m_y(sig[i+1]))], fill=(0, 150, 0), width=2)
        
    # Markers
    markers = [
        ("P1: Head Start", 384),
        ("P2: Shoulder", 740), # Width jump earlier found at 740-760
        ("P3: Hole", 1025),
        ("P4: Thread Start", 1370), # Var jump at 1380
        ("P7: Tip End", 1930)
    ]
    
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        font_large = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 32)
    except:
        font = ImageFont.load_default()
        font_large = ImageFont.load_default()

    for lbl, y_val in markers:
        try:
            closest_idx = min(range(len(ys)), key=lambda k: abs(ys[k] - y_val))
            px = m_x(closest_idx)
            draw.line([(px, 50), (px, canvas_h - 150)], fill=(0, 0, 0), width=3)
            draw.text((px + 5, 100), f"{lbl} ({y_val})", fill=(0, 0, 0), font=font)
        except: pass

    # Summary Text
    draw.text((canvas_w - 550, 50), f"Signal Analysis: testcase_required.bmp", fill=(0, 0, 0), font=font_large)
    draw.text((canvas_w - 550, 120), f"Thread Range: ~{1930-1370}px", fill=(0, 0, 0), font=font)
    draw.text((canvas_w - 550, 160), f"Total length: ~{(1930-384)*PIXEL_TO_MM:.2f} mm", fill=(0, 0, 0), font=font)

    viz_path = "/home/meghapranay/bolt_dimensions-main/output_analysis/testcase_required_signal_varied_final.jpg"
    canvas.save(viz_path)
    print(f"Corrective signal analysis saved to {viz_path}")

if __name__ == "__main__":
    generate_varied_signal()
