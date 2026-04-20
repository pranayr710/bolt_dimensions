from PIL import Image, ImageDraw, ImageFont
import os

PROJECT_ROOT = "/home/meghapranay/bolt_dimensions-main"
img_path = os.path.join(PROJECT_ROOT, "testcase_required.bmp")
output_viz = os.path.join(PROJECT_ROOT, "output_analysis", "testcase_required_final_calibrated.jpg")

def generate_final():
    img = Image.open(img_path).convert('RGB')
    draw = ImageDraw.Draw(img)
    w, h = img.size
    
    # HEAVY FINETUNED COORDINATES
    # Mapped from visual identification and user feedback
    # Optimized for Bottom-to-Top scan (P1=Tip, P7=Head)
    markers = [
        {"id": "P1", "val": 1932, "lbl": "Start (Tip)"},
        {"id": "P2", "val": 1280, "lbl": "Thread End"},
        {"id": "P3", "val": 917,  "lbl": "Hole Center"},
        {"id": "P4", "val": 840,  "lbl": "Shank End"},
        {"id": "P5", "val": 764,  "lbl": "Shoulder Start"},
        {"id": "P6", "val": 550,  "lbl": "Head Feature"},
        {"id": "P7", "val": 384,  "lbl": "End (Head Top)"}
    ]
    
    try:
        # Bold font for industrial clarity
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 36)
    except:
        font = ImageFont.load_default()
        
    for m in markers:
        y = m["val"]
        # Draw Horizontal Divider (Yellow)
        draw.line([(0, y), (w, y)], fill=(255, 255, 0), width=6)
        
        # Draw Label (Yellow)
        text = f"{m['id']}: {m['lbl']} ({y})"
        # Offset text slightly for readability
        txt_x = w/2 + 100
        txt_y = y - 55 if m['id'] != 'P1' else y + 15
        draw.text((txt_x, txt_y), text, fill=(255, 255, 0), font=font)
        
    # Save the final result
    img.save(output_viz)
    print(f"Final calibrated visualization saved to {output_viz}")

if __name__ == "__main__":
    if not os.path.exists(os.path.dirname(output_viz)):
        os.makedirs(os.path.dirname(output_viz))
    generate_final()
