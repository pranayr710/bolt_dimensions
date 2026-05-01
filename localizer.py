import cv2
import numpy as np
import math
from typing import Optional, Tuple
from utils import BoltFrame

class Localizer:
    def __init__(self, gray: np.ndarray):
        self.gray = gray
        self.h, self.w = gray.shape

    def find_bolt_frame(self, nominal_l_mm: float) -> Optional[BoltFrame]:
        """
        Robust Alignment using RANSAC for Datum P7
        """
        # 1. Threshold to find bolt silhouette
        thresh_val = np.percentile(self.gray, 30) + 10
        _, thresh = cv2.threshold(self.gray, thresh_val, 255, cv2.THRESH_BINARY_INV)
        
        # Clean up noise
        kernel = np.ones((5,5), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        
        # 2. Find Bolt Centerline (cx)
        # Scan middle rows to find average horizontal center
        mid_y = self.h // 2
        profile = np.sum(thresh[mid_y-100:mid_y+100, :], axis=0)
        indices = np.where(profile > np.max(profile)*0.5)[0]
        if len(indices) == 0: return None
        bolt_cx = (indices[0] + indices[-1]) / 2.0
        
        # 3. Find Bolt Tip (P7) - datum line fitting
        # We scan from top for the first horizontal feature that is narrower than housing
        top_pts = []
        cx_int = int(bolt_cx)
        for y in range(0, self.h):
            row = thresh[y, cx_int-100:cx_int+100]
            if np.sum(row) > 255 * 10: # At least 10px wide
                # We found a potential top edge
                # Sample points across the tip
                for x in range(cx_int-50, cx_int+50, 5):
                    # Vertical scan for sub-pixel top edge
                    v_line = self.gray[y-20:y+20, x].astype(np.float32)
                    if len(v_line) < 40: continue
                    grad = np.diff(v_line)
                    p = np.argmin(grad) # Dark tip top (Light -> Dark)
                    if p > 0 and p < 39:
                        top_pts.append((x, (y-20) + p))
                if len(top_pts) > 10: break
        
        if len(top_pts) < 5: return None
        
        # Fit a robust line to the top points (P7 Datum)
        from fitters import fit_line_robust
        a, b, c = fit_line_robust(top_pts)
        
        # P7 Origin is where this line crosses the bolt_cx
        p7_y = -(a * bolt_cx + c) / b
        
        # 4. Find Bolt Bottom (P1) for scale
        p1_y = p7_y + 1000 # Default fallback
        for y in range(self.h-1, 0, -1):
            row = thresh[y, cx_int-100:cx_int+100]
            if np.sum(row) > 255 * 10:
                p1_y = y
                break
                
        total_px = p1_y - p7_y
        l_scale = nominal_l_mm / total_px if total_px > 0 else 0.02
        w_scale = l_scale # Assume square pixels
        
        print(f"DEBUG_LOC_V2: cx={bolt_cx:.1f}, p7_y={p7_y:.1f}, total_px={total_px:.1f}")
        
        return BoltFrame(
            cx=bolt_cx,
            cy=p7_y,
            theta=0.0,
            l_scale=l_scale,
            w_scale=w_scale,
            total_px=total_px
        )
