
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


            # 3. Vertical Callouts (Left Side) - GREEN
            lx = cx - 450
            draw.line([(cx, pts["P7"]), (cx, pts["P1"])], fill=(255, 220, 0), width=3) # Main Centerline
            
            segs = [
                ("TIP",      "TIP (P7-P6)",      pts["P7"], pts["P6"], -120),
                ("SHOULDER", "SHOULDER (P6-P5)", pts["P6"], pts["P5"], -180),
                ("SHANK",    "SHANK (P5-P2)",    pts["P5"], pts["P2"], -240),
                ("TOTAL",    "TOTAL (P7-P1)",    pts["P7"], pts["P1"], -300),
            ]
            for label, key, yt, yb, xoff in segs:
                cur_lx = lx + xoff
                draw.line([(cur_lx, yt), (cur_lx, yb)], fill=(0, 255, 120), width=2)
                draw.line([(cur_lx-12, yt), (cur_lx+12, yt)], fill=(0, 255, 120), width=2)
                draw.line([(cur_lx-12, yb), (cur_lx+12, yb)], fill=(0, 255, 120), width=2)
                v = res.get(key, 0.0)
                draw.text((cur_lx + 15, (yt+yb)//2 - 13), f"{label}: {v:.3f}mm", fill=(0, 255, 120), font=fs)

            # 4. Horizontal Callouts (Diameters) - CYAN
            dspecs = [
                ("Ø Flange", (pts["P6"]+pts["P5"])//2, "DIA (Flange 17mm)"),
            ]
            for dlabel, y, key in dspecs:
                v = res.get(key, 0.0)
                wpx = int(v / inspector.w_scale / 2) if inspector.w_scale > 0 else 200
                draw.line([(cx - wpx, y), (cx + wpx, y)], fill=(0, 220, 255), width=3)
                draw.text((cx + wpx + 10, y - 13), f"{dlabel}: {v:.3f}mm", fill=(0, 220, 255), font=fs)

            # 5. Radial Callouts (Circle/Arc) - MAGENTA/ORANGE
            if hasattr(inspector, "cl_pin") and inspector.cl_pin:
                cp = inspector.cl_pin
                draw.ellipse([cp.cx-cp.radius, cp.cy-cp.radius, cp.cx+cp.radius, cp.cy+cp.radius], outline=(255, 60, 250), width=5)
                draw.line([(cp.cx-15, cp.cy), (cp.cx+15, cp.cy)], fill=(255, 60, 250), width=2)
                draw.line([(cp.cx, cp.cy-15), (cp.cx, cp.cy+15)], fill=(255, 60, 250), width=2)

            if hasattr(inspector, "cl_core") and inspector.cl_core:
                cc = inspector.cl_core
                draw.ellipse([cc.cx-cc.radius, cc.cy-cc.radius, cc.cx+cc.radius, cc.cy+cc.radius], outline=(0, 220, 255), width=5)
                # CL-CL Diagonal Line
                if inspector.cl_pin:
                    draw.line([(inspector.cl_pin.cx, inspector.cl_pin.cy), (cc.cx, cc.cy)], fill=(255, 150, 0), width=4)
                    v = res.get("CL-CL (Pin-Core)", 0.0)
                    draw.text((cc.cx + 50, (inspector.cl_pin.cy + cc.cy)//2), f"CL-CL: {v:.3f}mm", fill=(255, 150, 0), font=fb)

            pil.save(f"scratch/FULL_AUDIT_{base_name}.png", quality=95)
            
            # --- TERMINAL DIMENSIONAL ANALYSIS ---
            print(f"\n{'='*60}")
            print(f" DIMENSIONAL ANALYSIS: {base_name}")
            print(f"{'='*60}")
            print(f"{'METRIC':<25} {'NOMINAL':>8} {'ACTUAL':>8} {'DIFF':>8} {'STATUS'}")
            print(f"{'-'*60}")
            for d in inspector.qc_details:
                col = "\033[92m" if d['status'] == "OK" else "\033[91m"
                print(f"{d['metric']:<25} {d['nominal']:>8.3f} {d['actual']:>8.3f} {d['diff']:>8.3f} {col}{d['status']}\033[0m")
            print(f"{'='*60}\n")
            
            print(f"Saved: scratch/FULL_AUDIT_{base_name}.png")
            
        except Exception as e:
            print(f"Error processing {img_path}: {e}")

if __name__ == "__main__":
    render_full_folder()
