
import cv2
import numpy as np
from engine import MetrologyEngine
import os

def render_visual():
    img_path = "uploads/260418_190749_0000001306_HEAD-A_NG.bmp"
    inspector = MetrologyEngine(img_path)
    inspector.analyze()
    
    # The analyze method likely saves to 'output/...' or similar.
    # I will create a dedicated rendering for this request.
    overlay = inspector.img_bgr.copy()
    
    # Draw LN-LN Axial Datums (Horizontal Lines)
    for name, y in inspector.points.items():
        cv2.line(overlay, (inspector.bolt_cx - 400, int(y)), (inspector.bolt_cx + 400, int(y)), (0, 255, 0), 2)
        cv2.putText(overlay, name, (inspector.bolt_cx + 410, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Draw Pin Hole Circle and Center
    if inspector.cl_pin:
        cp = inspector.cl_pin
        cv2.circle(overlay, (int(cp.cx), int(cp.cy)), 5, (0, 0, 255), -1)
        cv2.circle(overlay, (int(cp.cx), int(cp.cy)), int(cp.radius), (0, 0, 255), 2)
        cv2.putText(overlay, f"CL (Pin) - {cp.cx:.1f}, {cp.cy:.1f}", (int(cp.cx)+20, int(cp.cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # Draw Core Bore Circle
    if hasattr(inspector, 'cl_core') and inspector.cl_core:
        cc = inspector.cl_core
        cv2.circle(overlay, (int(cc.cx), int(cc.cy)), 5, (255, 255, 0), -1)
        cv2.circle(overlay, (int(cc.cx), int(cc.cy)), int(cc.radius), (255, 255, 0), 2)

    # Save final report
    output_path = "scratch/report_1306.png"
    cv2.imwrite(output_path, overlay)
    print(f"Visual report saved to {output_path}")

if __name__ == "__main__":
    render_visual()
