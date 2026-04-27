
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from engine import MetrologyEngine
import os

def render_final_report():
    img_path = "uploads/260418_190749_0000001306_HEAD-A_NG.bmp"
    inspector = MetrologyEngine(img_path)
    inspector.analyze()
    
    # Use the internal PIL-based generator we just optimized
    # But I'll do it explicitly here to guarantee the style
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
    
    # 1. Header
    draw.rectangle([0, 0, inspector.w, 100], fill=(0, 0, 0))
    draw.text((30, 30), "STATION 1 — FINAL METROLOGY v25.4", fill=(255, 255, 255), font=fb)
    
    qc_color = (255, 60, 60) # RED for NG
    draw.rectangle([inspector.w//2 - 150, 20, inspector.w//2 + 150, 80], outline=qc_color, width=4)
    draw.text((inspector.w//2 - 120, 28), "QC FAILED", fill=qc_color, font=fb)

    # 2. Yellow P-Lines
    for pid, y in pts.items():
        draw.line([(cx-450, y), (cx+450, y)], fill=(255, 220, 0), width=2)
        draw.text((cx+460, y-13), pid, fill=(255, 220, 0), font=fs)

    # 3. Axial Green Tree (Left)
    lx = cx - 480
    dims = [
        ("TIP", pts["P7"], pts["P6"], res.get("TIP (P7-P6)", 0)),
        ("SHOULDER", pts["P6"], pts["P5"], res.get("SHOULDER (P6-P5)", 0)),
        ("SHANK", pts["P5"], pts["P2"], res.get("SHANK (P5-P2)", 0)),
        ("TOTAL", pts["P7"], pts["P1"], res.get("TOTAL (P7-P1)", 0))
    ]
    for label, y1, y2, val in dims:
        draw.line([(lx, y1), (lx, y2)], fill=(0, 255, 120), width=4)
        draw.line([(lx-15, y1), (lx+15, y1)], fill=(0, 255, 120), width=4)
        draw.line([(lx-15, y2), (lx+15, y2)], fill=(0, 255, 120), width=4)
        draw.text((lx-350, (y1+y2)//2 - 13), f"{label}: {val:.3f}mm", fill=(0, 255, 120), font=fs)
        lx -= 40 # Step out for next dim

    # 4. Cyan Diameters (Right) - Full Width
    # Flange
    fy = (pts["P6"]+pts["P5"])//2
    fw_px = int(res.get('DIA (Flange 17mm)', 0) / inspector.w_scale / 2)
    draw.line([(cx - fw_px, fy), (cx + fw_px, fy)], fill=(0, 230, 255), width=4)
    draw.text((cx + fw_px + 20, fy - 13), f"Ø Flange 17mm {res.get('DIA (Flange 17mm)', 0):.3f}mm", fill=(0, 230, 255), font=fs)

    # Shank
    sy = (pts["P5"]+pts["P2"])//2
    sw_px = int(res.get('DIA (Shank 11.95)', 0) / inspector.w_scale / 2)
    draw.line([(cx - sw_px, sy), (cx + sw_px, sy)], fill=(0, 230, 255), width=4)
    draw.text((cx + sw_px + 20, sy - 13), f"Ø Shank 11.95 {res.get('DIA (Shank 11.95)', 0):.3f}mm", fill=(0, 230, 255), font=fs)

    # 5. Internal Metrology (Circles & CL-CL / CL-LN)
    if hasattr(inspector, "cl_pin") and inspector.cl_pin:
        cp = inspector.cl_pin
        print(f"REPORT DEBUG: Pin Hole Center at ({cp.cx:.1f}, {cp.cy:.1f}), Radius: {cp.radius:.1f}")
        # Draw Pin Circle (Magenta)
        draw.ellipse([cp.cx-cp.radius, cp.cy-cp.radius, cp.cx+cp.radius, cp.cy+cp.radius], outline=(255, 0, 255), width=8)
        # Add White Crosshair for precision
        draw.line([(cp.cx-30, cp.cy), (cp.cx+30, cp.cy)], fill=(255, 255, 255), width=3)
        draw.line([(cp.cx, cp.cy-30), (cp.cx, cp.cy+30)], fill=(255, 255, 255), width=3)
        
        # CL-LN Height Line (Yellow)
        p1_y = pts["P1"]
        draw.line([(cp.cx, cp.cy), (cp.cx, p1_y)], fill=(255, 255, 0), width=8)
        draw.text((cp.cx - 350, (cp.cy + p1_y)//2), f"CL-LN Height: {res.get('CL-LN (Height)', 0):.3f}mm", fill=(255, 255, 0), font=fs)

        if hasattr(inspector, "cl_core") and inspector.cl_core:
            cc = inspector.cl_core
            # Draw Core Circle (Cyan)
            draw.ellipse([cc.cx-cc.radius, cc.cy-cc.radius, cc.cx+cc.radius, cc.cy+cc.radius], outline=(0, 230, 255), width=8)
            # CL-CL Line (Orange)
            draw.line([(cp.cx, cp.cy), (cc.cx, cc.cy)], fill=(255, 128, 0), width=10)
            draw.text((max(cp.cx, cc.cx) + 40, (cp.cy + cc.cy)//2), f"CL-CL Dist: {res.get('CL-CL (Pin-Core)', 0):.3f}mm", fill=(255, 128, 0), font=fb)

    pil.save("scratch/FINAL_METROLOGY_1306_V5.png")
    print("Final report saved to scratch/FINAL_METROLOGY_1306_V5.png")

if __name__ == "__main__":
    render_final_report()
