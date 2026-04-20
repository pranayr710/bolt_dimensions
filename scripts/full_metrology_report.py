from PIL import Image, ImageDraw, ImageFont
import os

def generate_full_report():
    img_path = "/home/meghapranay/bolt_dimensions-main/testcase_required.bmp"
    img = Image.open(img_path).convert('RGB')
    draw = ImageDraw.Draw(img)
    w, h = img.size
    
    # 1. MARKERS & CALIBRATION
    markers = {
        "P1": 1929, "P2": 1340, "P3": 1116, "P3/4": 1007,
        "P4": 898,  "P5": 777,  "P6": 660, "P7": 384
    }
    horiz_calib = 0.02076  # Based on 17.0mm Shoulder
    
    # 2. DIMENSION SETS
    # Vertical (Lengths)
    vert_dims = [
        {"y1": 1929, "y2": 1340, "val": "12.50 mm", "x": 250}, # P1-P2
        {"y1": 1116, "y2": 898,  "val": "5.25 mm",  "x": 250}, # P3-P4
        {"y1": 1007, "y2": 777,  "val": "5.00 mm",  "x": 250}, # P3/4-P5
        {"y1": 1929, "y2": 384,  "val": "31.50 mm", "x": w-250} # Total
    ]
    
    # Horizontal (Diameters) - Centered at X=1052
    cx = 1052
    horiz_dims = [
        {"y": 1634, "px": 525, "lbl": "DIA 10.90 mm", "x1": cx-262, "x2": cx+263},
        {"y": 833,  "px": 573, "lbl": "DIA 11.89 mm", "x1": cx-286, "x2": cx+287},
        {"y": 1007, "px": 216, "lbl": "DIA 4.48 mm",  "x1": cx-108, "x2": cx+108},
        {"y": 718,  "px": 819, "lbl": "DIA 17.00 mm", "x1": cx-409, "x2": cx+410}
    ]
    
    try:
        font_main = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 36)
        font_label = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
    except:
        font_main = font_label = ImageFont.load_default()
        
    # Draw Dividers
    for name, y in markers.items():
        color = (0, 255, 255) if "/" in name else (255, 255, 0)
        draw.line([(600, y), (1500, y)], fill=color, width=3)
        draw.text((1510, y - 20), name, fill=color, font=font_label)

    # Draw Lengths (Green/Left)
    for dim in vert_dims:
        mid_y = (dim["y1"] + dim["y2"]) // 2
        draw.line([(dim["x"], dim["y1"]), (dim["x"], dim["y2"])], fill=(0, 255, 0), width=4)
        draw.line([(dim["x"]-20, dim["y1"]), (dim["x"]+20, dim["y1"])], fill=(0, 255, 0), width=4)
        draw.line([(dim["x"]-20, dim["y2"]), (dim["x"]+20, dim["y2"])], fill=(0, 255, 0), width=4)
        draw.text((dim["x"] - 180, mid_y - 20), dim["val"], fill=(0, 255, 0), font=font_main)

    # Draw Diameters (Magenta/Horizontal)
    color_dia = (255, 0, 255)
    for dim in horiz_dims:
        draw.line([(dim["x1"], dim["y"]), (dim["x2"], dim["y"])], fill=color_dia, width=4)
        draw.line([(dim["x1"], dim["y"]-15), (dim["x1"], dim["y"]+15)], fill=color_dia, width=4)
        draw.line([(dim["x2"], dim["y"]-15), (dim["x2"], dim["y"]+15)], fill=color_dia, width=4)
        # Center the label above the line
        mid_x = (dim["x1"] + dim["x2"]) // 2
        draw.text((mid_x - 100, dim["y"] - 60), dim["lbl"], fill=color_dia, font=font_main)

    draw.text((150, 100), "COMPLETE BOLT METROLOGY (STATION 1)", fill=(255, 255, 255), font=font_main)
    
    out_path = "/home/meghapranay/bolt_dimensions-main/output_analysis/testcase_required_full_metrology.jpg"
    img.save(out_path)
    print(f"Full metrology report saved to {out_path}")

if __name__ == "__main__":
    generate_full_report()
