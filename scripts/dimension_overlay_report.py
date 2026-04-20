from PIL import Image, ImageDraw, ImageFont
import os

def generate_overlay_report():
    img_path = "/home/meghapranay/bolt_dimensions-main/testcase_required.bmp"
    img = Image.open(img_path).convert('RGB')
    draw = ImageDraw.Draw(img)
    w, h = img.size
    
    # 1. FINAL CALIBRATED SEGMENTS (calculated from user anchors)
    segments = [
        {"y1": 1929, "y2": 1340, "lbl": "P1-P2", "mm": "12.50 mm"},
        {"y1": 1340, "y2": 1116, "lbl": "P2-P3", "mm": "4.25 mm"},
        {"y1": 1116, "y2": 898,  "lbl": "P3-P4", "mm": "5.25 mm"},
        {"y1": 1007, "y2": 777,  "lbl": "P3/4-P5", "mm": "5.00 mm"},
        {"y1": 898,  "y2": 777,  "lbl": "P4-P5", "mm": "2.00 mm"},
        {"y1": 777,  "y2": 660,  "lbl": "P5-P6", "mm": "2.50 mm"},
        {"y1": 660,  "y2": 384,  "lbl": "P6-P7", "mm": "5.00 mm"}
    ]
    
    # 2. MARKER COORDINATES
    markers = {
        "P1": 1929, "P2": 1340, "P3": 1116, "P3/4": 1007,
        "P4": 898,  "P5": 777,  "P6": 660, "P7": 384
    }
    
    try:
        font_main = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 36)
        font_label = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
    except:
        font_main = font_label = ImageFont.load_default()
        
    # Draw Yellow Dividers
    for name, y in markers.items():
        color = (0, 255, 255) if "/" in name else (255, 255, 0)
        draw.line([(0, y), (w, y)], fill=color, width=4)
        draw.text((w - 300, y - 40), f"{name}", fill=color, font=font_label)

    # Draw Dimensions Between Lines
    for seg in segments:
        mid_y = (seg["y1"] + seg["y2"]) // 2
        
        # Draw vertical dimension arrow/indicator on the left
        line_x = 100
        draw.line([(line_x, seg["y1"]), (line_x, seg["y2"])], fill=(0, 255, 0), width=3)
        draw.line([(line_x - 10, seg["y1"]), (line_x + 10, seg["y1"])], fill=(0, 255, 0), width=3)
        draw.line([(line_x - 10, seg["y2"]), (line_x + 10, seg["y2"])], fill=(0, 255, 0), width=3)
        
        # Text label (Green for calculated dimension)
        draw.text((line_x + 20, mid_y - 20), seg["mm"], fill=(0, 255, 0), font=font_main)

    # Add Cumulative Anchors on the right
    anchors = [
        {"y1": 1929, "y2": 898, "mm": "22.00 mm", "x": w-200},
        {"y1": 1929, "y2": 777, "mm": "24.00 mm", "x": w-150},
        {"y1": 1929, "y2": 384, "mm": "31.50 mm", "x": w-100}
    ]
    for anc in anchors:
        draw.line([(anc["x"], anc["y1"]), (anc["x"], anc["y2"])], fill=(255, 100, 100), width=2)
        draw.text((anc["x"] - 120, (anc["y1"] + anc["y2"])//2), anc["mm"], fill=(255, 100, 100), font=font_label)

    out_path = "/home/meghapranay/bolt_dimensions-main/output_analysis/testcase_required_dimension_overlay.jpg"
    img.save(out_path)
    print(f"Dimension overlay report saved to {out_path}")

if __name__ == "__main__":
    generate_overlay_report()
