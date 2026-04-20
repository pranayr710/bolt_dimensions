from PIL import Image, ImageDraw, ImageFont
import os

def generate_final_v5():
    img_path = "/home/meghapranay/bolt_dimensions-main/testcase_required.bmp"
    img = Image.open(img_path).convert('RGB')
    draw = ImageDraw.Draw(img)
    w, h = img.size
    
    cx = 1052
    markers = {
        "P1": 1929, "P2": 1340, "P3": 1116, "P3/4": 1007,
        "P4": 898,  "P5": 777,  "P6": 660, "P7": 384
    }
    
    # 1. VERTICAL LENGTHS (Green) - RE-INCLUDED ALL
    vert_segments = [
        {"y1": 1929, "y2": 1340, "lbl": "12.50 mm", "x": 200},
        {"y1": 1340, "y2": 1116, "lbl": "4.25 mm",  "x": 200},
        {"y1": 1116, "y2": 898,  "lbl": "5.25 mm",  "x": 200},
        {"y1": 898,  "y2": 777,  "lbl": "2.00 mm",  "x": 200},
        {"y1": 777,  "y2": 660,  "lbl": "2.50 mm",  "x": 200},
        {"y1": 660,  "y2": 384,  "lbl": "5.00 mm",  "x": 200}
    ]
    
    # 2. VERTICAL ANCHORS (Red) - RE-INCLUDED ALL
    vert_anchors = [
        {"y1": 1007, "y2": 777,  "lbl": "5.00 mm (P3/4-P5)", "x": w-550},
        {"y1": 1929, "y2": 1007, "lbl": "19.34 mm",           "x": w-450},
        {"y1": 1929, "y2": 777,  "lbl": "24.00 mm (Shank)",   "x": w-350},
        {"y1": 1929, "y2": 384,  "lbl": "31.50 mm (Total)",   "x": w-250}
    ]
    
    # 3. HORIZONTAL DIAMETERS (Magenta) - LOCKED FROM v4
    horiz_dims = [
        {"y": 1634, "lbl": "CORE 11.95 mm",  "x1": cx-288, "x2": cx+288},
        {"y": 833,  "lbl": "SHANK 11.95 mm", "x1": cx-288, "x2": cx+288},
        {"y": 1007, "lbl": "PILOT 5.15 mm",  "x1": cx-124, "x2": cx+124},
        {"y": 718,  "lbl": "DIA 17.00 mm",   "x1": cx-410, "x2": cx+410}
    ]
    
    try:
        font_main = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 36)
        font_dim = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
        font_lbl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except:
        font_main = font_dim = font_lbl = ImageFont.load_default()
        
    for name, y in markers.items():
        color = (0, 255, 255) if "/" in name else (255, 255, 0)
        draw.line([(cx-510, y), (cx+510, y)], fill=color, width=2)
        draw.text((cx + 520, y - 15), name, fill=color, font=font_lbl)

    # Draw Green Segments
    for seg in vert_segments:
        mid_y = (seg["y1"] + seg["y2"]) // 2
        draw.line([(seg["x"], seg["y1"]), (seg["x"], seg["y2"])], fill=(0, 255, 0), width=4)
        draw.line([(seg["x"]-15, seg["y1"]), (seg["x"]+15, seg["y1"])], fill=(0, 255, 0), width=4)
        draw.line([(seg["x"]-15, seg["y2"]), (seg["x"]+15, seg["y2"])], fill=(0, 255, 0), width=4)
        draw.text((seg["x"] + 25, mid_y - 15), seg["lbl"], fill=(0, 255, 0), font=font_dim)

    # Draw Red Anchors
    for anc in vert_anchors:
        mid_y = (anc["y1"] + anc["y2"]) // 2
        draw.line([(anc["x"], anc["y1"]), (anc["x"], anc["y2"])], fill=(255, 100, 100), width=3)
        draw.line([(anc["x"]-10, anc["y1"]), (anc["x"]+10, anc["y1"])], fill=(255, 100, 100), width=3)
        draw.line([(anc["x"]-10, anc["y2"]), (anc["x"]+10, anc["y2"])], fill=(255, 100, 100), width=3)
        draw.text((anc["x"] + 15, mid_y - 15), anc["lbl"], fill=(255, 100, 100), font=font_lbl)

    # Draw Magenta Diameters
    col_mag = (255, 0, 255)
    for dim in horiz_dims:
        draw.line([(dim["x1"], dim["y"]), (dim["x2"], dim["y"])], fill=col_mag, width=4)
        draw.line([(dim["x1"], dim["y"]-15), (dim["x1"], dim["y"]+15)], fill=col_mag, width=4)
        draw.line([(dim["x2"], dim["y"]-15), (dim["x2"], dim["y"]+15)], fill=col_mag, width=4)
        draw.text((cx - 150, dim["y"] - 55), dim["lbl"], fill=col_mag, font=font_dim)

    draw.text((100, 100), "STATION 1: FINAL MASTER METROLOGY (SYNCHRONIZED v5)", fill=(255, 255, 255), font=font_main)
    
    out_path = "/home/meghapranay/bolt_dimensions-main/output_analysis/final_metrology_station1_v5.jpg"
    img.save(out_path)
    print(f"Final synchronized report saved to {out_path}")

if __name__ == "__main__":
    generate_final_v5()
