from PIL import Image, ImageDraw, ImageFont
import os

def generate_polished_report():
    img_path = "/home/meghapranay/bolt_dimensions-main/testcase_required.bmp"
    orig_img = Image.open(img_path).convert('RGB')
    w, h = orig_img.size
    
    # Standard Industrial Layout: Clean Blue/Black Background for side area
    # But user wants "in that images only". So we draw on top.
    draw = ImageDraw.Draw(orig_img)
    
    # 1. FINAL CALIBRATED SEGMENTS (Internal/Left Set)
    left_segments = [
        {"y1": 1929, "y2": 1340, "lbl": "12.50 mm"}, # P1-P2
        {"y1": 1340, "y2": 1116, "lbl": "4.25 mm"},  # P2-P3
        {"y1": 1116, "y2": 898,  "lbl": "5.25 mm"},  # P3-P4
        {"y1": 898,  "y2": 777,  "lbl": "2.00 mm"},  # P4-P5
        {"y1": 777,  "y2": 660,  "lbl": "2.50 mm"},  # P5-P6
        {"y1": 660,  "y2": 384,  "lbl": "5.00 mm"}   # P6-P7
    ]
    
    # 2. ANCHOR SET (Right Set)
    right_segments = [
        {"y1": 1007, "y2": 777, "lbl": "5.00 mm (P3/4 to P5)", "x": w-500},
        {"y1": 1929, "y2": 1007, "lbl": "19.34 mm", "x": w-400},
        {"y1": 1929, "y2": 777, "lbl": "24.00 mm (Shank)", "x": w-300},
        {"y1": 1929, "y2": 384, "lbl": "31.50 mm (Total)", "x": w-200}
    ]
    
    # 3. MARKERS
    markers = {
        "P1": 1929, "P2": 1340, "P3": 1116, "P3/4": 1007,
        "P4": 898,  "P5": 777,  "P6": 660, "P7": 384
    }
    
    try:
        font_main = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 36)
        font_label = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
    except:
        font_main = font_label = ImageFont.load_default()
        
    # Polished Drafting: Subtle horizontal markers only near the bolt
    bolt_roi_x = (650, 1450)
    for name, y in markers.items():
        color = (0, 255, 255) if "/" in name else (255, 255, 0)
        # Main divider line through bolt
        draw.line([(bolt_roi_x[0]-50, y), (bolt_roi_x[1]+50, y)], fill=color, width=2)
        # Label extension to the right
        draw.text((bolt_roi_x[1] + 10, y - 20), name, fill=color, font=font_label)

    # 4. DRAW ALIGNED LEFT DIMENSION STRING (X=500)
    left_x = 550
    for seg in left_segments:
        mid_y = (seg["y1"] + seg["y2"]) // 2
        # Vertical Dimension line
        draw.line([(left_x, seg["y1"]), (left_x, seg["y2"])], fill=(0, 255, 0), width=3)
        # Terminal Ticks
        draw.line([(left_x-15, seg["y1"]), (left_x+15, seg["y1"])], fill=(0, 255, 0), width=3)
        draw.line([(left_x-15, seg["y2"]), (left_x+15, seg["y2"])], fill=(0, 255, 0), width=3)
        # Aligned Text
        draw.text((left_x - 180, mid_y - 20), seg["lbl"], fill=(0, 255, 0), font=font_main)

    # 5. DRAW ALIGNED RIGHT ANCHOR STRING (Stepped X)
    for anc in right_segments:
        # Extend divider to meat the anchor vertical line
        draw.line([(bolt_roi_x[1]+50, anc["y1"]), (anc["x"], anc["y1"])], fill=(150, 150, 150, 100), width=1)
        draw.line([(bolt_roi_x[1]+50, anc["y2"]), (anc["x"], anc["y2"])], fill=(150, 150, 150, 100), width=1)
        
        # Vertical Dimension Line (Red)
        draw.line([(anc["x"], anc["y1"]), (anc["x"], anc["y2"])], fill=(255, 100, 100), width=3)
        draw.line([(anc["x"]-10, anc["y1"]), (anc["x"]+10, anc["y1"])], fill=(255, 100, 100), width=3)
        draw.line([(anc["x"]-10, anc["y2"]), (anc["x"]+10, anc["y2"])], fill=(255, 100, 100), width=3)
        
        # Rotated-style labels for right margin
        txt_y = (anc["y1"] + anc["y2"]) // 2
        draw.text((anc["x"] + 15, txt_y - 15), anc["lbl"], fill=(255, 100, 100), font=font_label)

    # Title Overlay
    draw.text((100, 100), "BOLT STATION 1: METROLOGY AUDIT", fill=(255, 255, 255), font=font_main)

    out_path = "/home/meghapranay/bolt_dimensions-main/output_analysis/testcase_required_dimension_polished.jpg"
    orig_img.save(out_path)
    print(f"Polished dimension report saved to {out_path}")

if __name__ == "__main__":
    generate_polished_report()
