from PIL import Image, ImageDraw, ImageFont
import json
import os

PROJECT_ROOT = "/home/meghapranay/bolt_dimensions-main"
img_path = os.path.join(PROJECT_ROOT, "testcase_required.bmp")
output_viz = os.path.join(PROJECT_ROOT, "output_analysis", "testcase_required_viz_final.jpg")

def generate_viz():
    img = Image.open(img_path).convert('RGB')
    draw = ImageDraw.Draw(img)
    
    # Points verified during profiling
    # P1: 16, P2: 245, P3: 1185, P4: 1457, P7: 2031
    # We'll estimate P5 and P6 based on the jumps found in profiling
    # Profiler: Jump @ 1800 (T=1.5), Jump @ 1850 (T=2.0)
    # Let's set P5=1800, P6=1850 or similar.
    
    major_pts = [
        {"p": "P1", "val": 16, "lbl": "Start"},
        {"p": "P2", "val": 245, "lbl": "Thread End"},
        {"p": "P3", "val": 1185, "lbl": "Shank Start"},
        {"p": "P4", "val": 1457, "lbl": "Shank End"},
        {"p": "P5", "val": 1800, "lbl": "Pilot Start"},
        {"p": "P6", "val": 1850, "lbl": "Tip Start"},
        {"p": "P7", "val": 2031, "lbl": "End"}
    ]
    
    width, height = img.size
    
    # Try to load a font, fallback to default
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 40)
    except:
        font = ImageFont.load_default()

    for item in major_pts:
        x = item["val"]
        # Draw vertical yellow line
        draw.line([(x, 0), (x, height)], fill=(255, 255, 0), width=5)
        # Draw text
        text = f"{item['p']}: {item['lbl']} ({x})"
        draw.text((x + 10, 100 + (major_pts.index(item) % 4) * 80), text, fill=(255, 255, 0), font=font)

    # Convert and save
    img.save(output_viz)
    print(f"Visualization saved to {output_viz}")

if __name__ == "__main__":
    if not os.path.exists(os.path.dirname(output_viz)):
        os.makedirs(os.path.dirname(output_viz))
    generate_viz()
