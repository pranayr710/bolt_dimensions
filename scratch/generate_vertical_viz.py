from PIL import Image, ImageDraw, ImageFont
import os

PROJECT_ROOT = "/home/meghapranay/bolt_dimensions-main"
img_path = os.path.join(PROJECT_ROOT, "testcase_required.bmp")
output_viz = os.path.join(PROJECT_ROOT, "output_analysis", "testcase_required_vertical_divisions.jpg")

def generate():
    img = Image.open(img_path).convert('RGB')
    draw = ImageDraw.Draw(img)
    w, h = img.size
    
    # Coordinates from research (Scanning Bottom-to-Top to match user's reference signal)
    # P1: Start (Tip), P2: Thread End, P3: Shank Start, P4: Shank End, P5: Pilot Start, P7: End (Head)
    markers = [
        {"id": "P1", "val": 1930, "lbl": "Start (Tip)"},
        {"id": "P2", "val": 1380, "lbl": "Thread End"},
        {"id": "P3", "val": 1280, "lbl": "Shank Start"},
        {"id": "P4", "val": 1180, "lbl": "Shank End"},
        {"id": "P5", "val": 780,  "lbl": "Pilot Start"}, 
        {"id": "P6", "val": 480,  "lbl": "Tip Start?"}, # Reusing name from ref
        {"id": "P7", "val": 384,  "lbl": "End (Head)"}
    ]
    
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 35)
    except:
        font = ImageFont.load_default()
        
    for m in markers:
        y = m["val"]
        # Horizontal divider line (Yellow like reference)
        draw.line([(0, y), (w, y)], fill=(255, 255, 0), width=6)
        
        # Label (Yellow)
        text = f"{m['id']}: {m['lbl']} ({y})"
        draw.text((w/2 + 100, y - 50 if m['id'] != 'P1' else y + 10), text, fill=(255, 255, 0), font=font)
        
    img.save(output_viz)
    print(f"Vertical visualization saved to {output_viz}")

if __name__ == "__main__":
    if not os.path.exists(os.path.dirname(output_viz)):
        os.makedirs(os.path.dirname(output_viz))
    generate()
