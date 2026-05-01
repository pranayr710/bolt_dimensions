
import cv2
import numpy as np
from engine import MetrologyEngine

def export_roi():
    img_path = "uploads/260418_190749_0000001306_HEAD-A_NG.bmp"
    inspector = MetrologyEngine(img_path)
    inspector.analyze()
    
    # Get the pin hole ROI
    pts = inspector.points
    bolt_cx = inspector.bolt_cx
    roi_y = (int(pts["P4"]-50), int(pts["P3"]+50))
    roi_x = (int(bolt_cx-200), int(bolt_cx+200))
    
    roi = inspector.gray[roi_y[0]:roi_y[1], roi_x[0]:roi_x[1]]
    cv2.imwrite("scratch/roi_debug_1306.png", roi)
    print(f"ROI saved to scratch/roi_debug_1306.png. Y-Range: {roi_y}")

if __name__ == "__main__":
    export_roi()
