
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from engine import MetrologyEngine
import os
import glob

def render_full_folder():
    # Find all images in uploads folder
    extensions = ['*.bmp', '*.png', '*.jpg', '*.jpeg']
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join("uploads", ext)))
    
    # Sort them for consistent output
    image_paths.sort()
    
    print(f"Found {len(image_paths)} images to process.")
    
    for img_path in image_paths:
        try:
            # Create a safe name for the output
            base_name = os.path.basename(img_path).replace(' ', '_')
            
            inspector = MetrologyEngine(img_path)
            inspector.analyze()
            
            pil = Image.fromarray(cv2.cvtColor(inspector.img_bgr, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil)
            
            try:
                fb = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 44)
                fs = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 26)
            except:
                fb = fs = ImageFont.load_default()

            pts = inspector.points
            res = inspector.results
            cx = inspector.bolt_cx
            
            # 1. Clean Header
            draw.rectangle([0, 0, inspector.w, 100], fill=(0, 0, 0))
            draw.text((30, 30), f"FULL AUDIT — {base_name}", fill=(255, 255, 255), font=fb)
            
            # 2. Yellow P-Lines
            for pid, y in pts.items():
                draw.line([(cx-450, y), (cx+450, y)], fill=(255, 220, 0), width=2)
                draw.text((cx+460, y-13), pid, fill=(255, 220, 0), font=fs)

            # 3. Axial Green Tree (Left)
            lx = cx - 480
            dims = [
                ("TOTAL", pts["P7"], pts["P1"], res.get("TOTAL (P7-P1)", 0)),
                ("TIP", pts["P7"], pts["P6"], res.get("TIP (P7-P6)", 0)),
                ("SHOULDER", pts["P6"], pts["P5"], res.get("SHOULDER (P6-P5)", 0)),
                ("SHANK", pts["P5"], pts["P2"], res.get("SHANK (P5-P2)", 0)),
            ]
            for label, y1, y2, val in dims:
                draw.line([(lx, y1), (lx, y2)], fill=(0, 255, 120), width=4)
                draw.line([(lx-15, y1), (lx+15, y1)], fill=(0, 255, 120), width=4)
                draw.line([(lx-15, y2), (lx+15, y2)], fill=(0, 255, 120), width=4)
                draw.text((lx-350, (y1+y2)//2 - 13), f"{label}: {val:.3f}mm", fill=(0, 255, 120), font=fs)
                lx -= 40

            # 4. Cyan Diameters
            if "P6" in pts and "P5" in pts:
                fy = (pts["P6"]+pts["P5"])//2
                fw_px = int(res.get('DIA (Flange 17mm)', 0) / inspector.w_scale / 2) if inspector.w_scale > 0 else 100
                draw.line([(cx - fw_px, fy), (cx + fw_px, fy)], fill=(0, 230, 255), width=4)
                draw.text((cx + fw_px + 20, fy - 13), f"Ø Flange: {res.get('DIA (Flange 17mm)', 0):.3f}mm", fill=(0, 230, 255), font=fs)

            # 5. Internal Metrology
            if hasattr(inspector, "cl_pin") and inspector.cl_pin:
                cp = inspector.cl_pin
                draw.ellipse([cp.cx-cp.radius, cp.cy-cp.radius, cp.cx+cp.radius, cp.cy+cp.radius], outline=(255, 0, 255), width=8)
                draw.line([(cp.cx, cp.cy), (cp.cx, pts["P1"])], fill=(255, 255, 0), width=8)
                
                if hasattr(inspector, "cl_core") and inspector.cl_core:
                    cc = inspector.cl_core
                    draw.ellipse([cc.cx-cc.radius, cc.cy-cc.radius, cc.cx+cc.radius, cc.cy+cc.radius], outline=(0, 230, 255), width=8)
                    draw.line([(cp.cx, cp.cy), (cc.cx, cc.cy)], fill=(255, 128, 0), width=10)
                    draw.text((max(cp.cx, cc.cx) + 40, (cp.cy + cc.cy)//2), f"CL-CL: {res.get('CL-CL (Pin-Core)', 0):.3f}mm", fill=(255, 128, 0), font=fb)

            out_path = f"scratch/FULL_AUDIT_{base_name}.png"
            pil.save(out_path)
            print(f"Processed: {img_path} -> {out_path}")
            
        except Exception as e:
            print(f"Error processing {img_path}: {e}")

if __name__ == "__main__":
    render_full_folder()
