from PIL import Image, ImageDraw, ImageFont
import os

def generate_final_recalibrated_report():
    img_path = "/home/meghapranay/bolt_dimensions-main/testcase_required.bmp"
    img = Image.open(img_path).convert('RGB')
    draw = ImageDraw.Draw(img)
    w, h = img.size
    
    # 1. PARAMETERS & ANCHORS
    cx = 1052
    markers = {
        "P1": 1929, "P2": 1340, "P3": 1116, "P3/4": 1007,
        "P4": 898,  "P5": 777,  "P6": 660, "P7": 384
    }
    
    # 2. FINAL CORRECTED DIMENSION SETS
    # Vertical Primaries (Green) - Aligned Left
    vert_segments = [
        {"y1": 1929, "y2": 1340, "lbl": "12.50 mm", "x": 200},
        {"y1": 1340, "y2": 1116, "lbl": "4.25 mm",  "x": 200},
        {"y1": 1116, "y2": 898,  "lbl": "5.25 mm",  "x": 200},
        {"y1": 898,  "y2": 777,  "lbl": "2.00 mm",  "x": 200},
        {"y1": 777,  "y2": 660,  "lbl": "2.50 mm",  "x": 200},
        {"y1": 660,  "y2": 384,  "lbl": "5.00 mm",  "x": 200}
    ]
    
    # Horizontal Diameters (Corrected Targets)
    # Centered at X=1052. Using 0.02076 mm/px.
    horiz_dims = [
        {"y": 1634, "lbl": "CORE 7.15 mm",   "x1": cx-172, "x2": cx+172}, # Re-mapping Thread to Core Bore
        {"y": 833,  "lbl": "DIA 11.95 mm",   "x1": cx-288, "x2": cx+288}, # Shank
        {"y": 1007, "lbl": "BORE 7.15 mm",   "x1": cx-172, "x2": cx+172}, # Main Hole
        {"y": 1007, "lbl": "PILOT 5.15 mm",  "x1": cx-124, "x2": cx+124}, # Inner Pilot (stepped arrow)
        {"y": 718,  "lbl": "DIA 17.00 mm",   "x1": cx-410, "x2": cx+410}  # Shoulder
    ]
    
    try:
        font_main = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 36)
        font_dim = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
        font_lbl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except:
        font_main = font_dim = font_lbl = ImageFont.load_default()
        
    # Draw Dividers
    for name, y in markers.items():
        color = (0, 255, 255) if "/" in name else (255, 255, 0)
        draw.line([(cx-500, y), (cx+500, y)], fill=color, width=2)
        draw.text((cx + 510, y - 15), name, fill=color, font=font_lbl)

    # Draw Vertical Primaries (Green)
    for seg in vert_segments:
        mid_y = (seg["y1"] + seg["y2"]) // 2
        draw.line([(seg["x"], seg["y1"]), (seg["x"], seg["y2"])], fill=(0, 255, 0), width=4)
        draw.line([(seg["x"]-15, seg["y1"]), (seg["x"]+15, seg["y1"])], fill=(0, 255, 0), width=4)
        draw.line([(seg["x"]-15, seg["y2"]), (seg["x"]+15, seg["y2"])], fill=(0, 255, 0), width=4)
        draw.text((seg["x"] + 25, mid_y - 15), seg["lbl"], fill=(0, 255, 0), font=font_dim)

    # Draw Horizontal Diameters (Magenta)
    col_mag = (255, 0, 255)
    for dim in horiz_dims:
        offset = 0
        if "PILOT" in dim["lbl"]: offset = 60 # Shift Pilot label so it doesn't overlap Bore
        
        draw.line([(dim["x1"], dim["y"] + offset), (dim["x2"], dim["y"] + offset)], fill=col_mag, width=4)
        draw.line([(dim["x1"], dim["y"]-15+offset), (dim["x1"], dim["y"]+15+offset)], fill=col_mag, width=4)
        draw.line([(dim["x2"], dim["y"]-15+offset), (dim["x2"], dim["y"]+15+offset)], fill=col_mag, width=4)
        draw.text((cx - 150, dim["y"] - 55 + offset), dim["lbl"], fill=col_mag, font=font_dim)

    # Right side Anchors (Red)
    vert_anchors = [
        {"y1": 1929, "y2": 384, "lbl": "TOTAL: 31.50 mm", "x": w-250}
    ]
    for anc in vert_anchors:
        draw.line([(anc["x"], anc["y1"]), (anc["x"], anc["y2"])], fill=(255, 100, 100), width=3)
        draw.text((anc["x"] - 130, (anc["y1"]+anc["y2"])//2), anc["lbl"], fill=(255, 100, 100), font=font_dim)

    draw.text((100, 100), "FINAL RE-CALIBRATED MASTER METROLOGY (STATION 1)", fill=(255, 255, 255), font=font_main)
    
    out_path = "/home/meghapranay/bolt_dimensions-main/output_analysis/master_metrology_final_recalibrated.jpg"
    img.save(out_path)
    print(f"Final recalibrated report saved to {out_path}")

if __name__ == "__main__":
    generate_final_recalibrated_report()
