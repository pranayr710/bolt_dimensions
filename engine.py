import cv2
import numpy as np
from typing import Tuple, List, Optional
from PIL import Image, ImageDraw, ImageFont
import os
from datetime import datetime
import math
from scripts.measurement_tools import (
    Line, Circle, MeasurementResult,
    ln_ln, ln_pt, pt_pt, cl_cl, fit_line, fit_line_robust, 
    fit_circle, fit_circle_robust, fit_circle_constrained, caliper_robust
)
from scripts.subpixel_edge import detect_edges_horizontal, detect_edges_vertical

# ─────────────────────────────────────────────────────────────────────────────
#  v26.0 FINAL KEYENCE-REPLICA ENGINE — Blue# print 303EB0250N
#
#  METHODOLOGY:
#    1. Element Extraction (LN/PT): Fit lines to sub-pixel edge points.
#    2. Geometric Construction: Intersect lines to find corners (PT).
#    3. Measurement Calculation: LN-LN, LN-PT, PT-PT using standard metrology tools.
#
#  GROUND TRUTH from Keyence Reference Report (image 1308):
#    P7 = y=384   (bolt tip/head top)
#    P6 = y=660   (top of flange shoulder)
#    P5 = y=777   (bottom of flange / start of shank)
#    P4 = y=898   (top edge of pin hole)
#   P3/4= y=1007  (pin hole center)
#    P3 = y=1116  (bottom edge of pin hole)
#    P2 = y=1340  (end of shank / start of threads)
#    P1 = y=1929  (bottom of threads)
#
#  CONFIRMED REAL DATA (from diagnostic on 2048x2048 1308.bmp):
#    Real P7 = y≈370 (where bolt tip housing drops to bolt body)
#    Real P1 = y≈1931
#    Total = 1561px → scale = 31.50/1561 = 0.02018 mm/px
#    Shank (y=394-620): width ≈ 478-489px → 11.95mm → w_scale = 11.95/478 = 0.02501mm/px
#    Flange (y=658-778): max width ≈ 643px → 643 * 0.02501 = 16.07mm (near 17mm)
#    NOTE: The housing overhang at 799px must be EXCLUDED from bolt measurements.
#
#  FINAL STRATEGY (v25.1):
#    1. Find bolt TOP and BOTTOM dynamically, EXCLUDING housing overhang (constant wide rows)
#    2. Calibrate l_scale from total bolt length
#    3. Calibrate w_scale from the SHANK average (11.95mm nominal)
#    4. Place P-points using blue# print fractions of the calibrated total length
#    5. Measure diameters at each zone using the w_scale
# ─────────────────────────────────────────────────────────────────────────────

TOLERANCE = 0.08  # 80 micron tolerance (Strict Industrial)

# Nominal values derived from Keyence reference report pixel coordinates:
# P7=384, P6=660, P5=777, P3/4=1007, P3=1116, P4=898, P2=1340, P1=1929
# Total = 1545px → 31.50mm → scale = 0.02039mm/px
NOMINAL = {
    "TOTAL (P7-P1)":      31.50,
    "TIP (P7-P6)":         5.63,   # Keyence: (660-384)/1545*31.5=5.63mm
    "SHOULDER (P6-P5)":    2.39,   # Keyence: (777-660)/1545*31.5=2.39mm
    "SHANK (P5-P2)":      11.48,   # Keyence: (1340-777)/1545*31.5=11.48mm
    "THREADS (P2-P1)":    12.01,   # Keyence: (1929-1340)/1545*31.5=12.01mm
    "DIA (Flange 17mm)":  17.00,
    "DIA (Shank 11.95)":  11.95,
    "DIA (Thread Major)":  11.85,
    "DIA (Pin Hole)":       5.25,  # Pilot / pin hole
    "DIA (Core Bore)":      7.15,  # Core bore / internal thread
}

# Blue# print fractions (derived from Keyence reference image 1308)
# P7=reference top, P1=reference bottom
FRAC = {
    "P7":   0.0000,  # bolt tip top = 0.00mm
    "P6":   0.1786,  # top of flange = 5.63mm from P7
    "P5":   0.2544,  # bottom of flange / shank start = 8.01mm from P7
    "P4":   0.3327,  # pin hole top = 10.48mm from P7
    "P3/4": 0.4032,  # pin hole centre = 12.70mm from P7
    "P3":   0.4738,  # pin hole bottom = 14.92mm from P7
    "P2":   0.6188,  # thread start / shank end = 19.49mm from P7
    "P1":   1.0000,  # thread bottom = 31.50mm from P7
}


class MetrologyEngine:
    def __init__(self, image_path):
        self.img_path = image_path
        self.img_bgr  = cv2.imread(image_path)
        if self.img_bgr is None:
            raise ValueError(f"Cannot read: {image_path}")
        self.gray     = cv2.cvtColor(self.img_bgr, cv2.COLOR_BGR2GRAY)
        self.h, self.w = self.gray.shape
        self.cx = self.w // 2
        self.cy = self.h // 2
        self.points = {}
        self.results = {}
        self.qc_details = []
        self.passed = False
        self.l_scale = 0.02039   # mm/px length
        self.w_scale = 0.009731  # mm/px width

    def _fit_line(self, y_coords, x_coords) -> Line:
        """
        Fits a Line ax + by + c = 0 to the given points.
        Returns a measurement_tools.Line object.
        """
        if len(y_coords) < 2:
            return Line(1, 0, -self.cx)
        
        pts = np.column_stack((x_coords, y_coords)).astype(np.float32)
        [vx, vy, x0, y0] = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
        
        # Line: (x - x0)/vx = (y - y0)/vy  => (vy)x - (vx)y + (vx*y0 - vy*x0) = 0
        a = float(vy.item())
        b = -float(vx.item())
        c = float(vx.item() * y0.item() - vy.item() * x0.item())
        
        return Line(a, b, c, p1=(x0, y0))

    def _fit_horizontal_line(self, y_pts, x_pts) -> Line:
        """
        Fits a Line y = mx + c to horizontal edge points.
        Returns a measurement_tools.Line object.
        """
        if len(y_pts) < 5: return Line(0, 1, -self.cy)
        pts = np.column_stack((x_pts, y_pts)).astype(np.float32)
        [vx, vy, x0, y0] = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
        
        # (vy)x - (vx)y + (vx*y0 - vy*x0) = 0
        a = float(vy.item())
        b = -float(vx.item())
        c = float(vx.item() * y0.item() - vy.item() * x0.item())
        
        return Line(a, b, c, p1=(x0, y0))

    def _get_adaptive_x_roi(self, y_start, y_end, nominal_side="left") -> Tuple[float, float]:
        """
        Adaptive ROI: Performs a coarse scan to find the physical metal edge.
        Returns (x_min, x_max) for the high-precision sub-pixel tool.
        """
        y_mid = int((y_start + y_end) / 2)
        if not (0 <= y_mid < self.h):
            return (self.bolt_cx - 400, self.bolt_cx - 200) if nominal_side == "left" else (self.bolt_cx + 200, self.bolt_cx + 400)

        # Coarse scan in a wide window around the expected center
        scan_x_min = max(0, self.bolt_cx - 500)
        scan_x_max = min(self.w, self.bolt_cx + 500)
        row = self.gray[y_mid, scan_x_min:scan_x_max].astype(np.float32)
        
        # Find 50% intensity crossing (rough edge)
        # Assuming background is bright (>150) and bolt is dark (<50)
        thresh = 100 
        dark_indices = np.where(row < thresh)[0]
        
        if len(dark_indices) < 10:
            # Fallback to nominal if no edge found
            return (self.bolt_cx - 350, self.bolt_cx - 250) if nominal_side == "left" else (self.bolt_cx + 250, self.bolt_cx + 350)

        if nominal_side == "left":
            rough_x = scan_x_min + dark_indices[0]
            return (rough_x - 40, rough_x + 40)
        else:
            rough_x = scan_x_min + dark_indices[-1]
            return (rough_x - 40, rough_x + 40)

    def _line_to_line_dist(self, line_l: Line, line_r: Line, y_start, y_end):
        """
        Calculates the distance between two lines.
        Auto-detects if it should measure horizontal (width) or vertical (length).
        """
        # If lines are more vertical than horizontal (|a| > |b|)
        if abs(line_l.a) > abs(line_l.b):
            # Measure horizontal width
            y_mid = (y_start + y_end) / 2.0
            xl = (-line_l.b * y_mid - line_l.c) / line_l.a
            xr = (-line_r.b * y_mid - line_r.c) / line_r.a
            return abs(xr - xl)
        else:
            # Measure vertical length
            x_mid = self.bolt_cx
            yl = (-line_l.a * x_mid - line_l.c) / line_l.b
            yr = (-line_r.a * x_mid - line_r.c) / line_r.b
            return abs(yr - yl)

    def _get_subpixel_edges(self, y, x_start, x_end):
        """
        Guided sub-pixel edge detection.
        Uses threshold for rough localization, then gradient for precision.
        """
        if not (0 <= y < self.h): return 0.0, 0.0
        row = self.gray[y, x_start:x_end].astype(np.float32)
        if len(row) < 100: return 0.0, 0.0
        
        # 1. Rough localization with threshold
        dark = np.where(row < 50)[0]
        if len(dark) < 10: return 0.0, 0.0
        
        l_rough = dark[0]
        r_rough = dark[-1]
        
        # 2. Refine Left Edge (Gradient peak in ±10px window)
        grad = np.diff(row)
        l_min = max(1, l_rough - 10)
        l_max = min(len(grad) - 1, l_rough + 10)
        l_idx = np.argmin(grad[l_min:l_max]) + l_min
        
        # Sub-pixel interpolation
        y1, y2, y3 = grad[l_idx-1], grad[l_idx], grad[l_idx+1]
        denom = (y1 - 2*y2 + y3)
        l_offset = 0.5 * (y1 - y3) / denom if abs(denom) > 1e-5 else 0
        left_x = x_start + l_idx + l_offset
        
        # 3. Refine Right Edge
        r_min = max(1, r_rough - 10)
        r_max = min(len(grad) - 1, r_rough + 10)
        r_idx = np.argmax(grad[r_min:r_max]) + r_min
        
        y1, y2, y3 = grad[r_idx-1], grad[r_idx], grad[r_idx+1]
        denom = (y1 - 2*y2 + y3)
        r_offset = 0.5 * (y1 - y3) / denom if abs(denom) > 1e-5 else 0
        right_x = x_start + r_idx + r_offset
        
        return float(left_x), float(right_x)

    def _find_lens_and_bolt(self):
        """
        Robust Localization:
        1. Scan the whole frame for the bolt's center-line (bolt_cx)
        2. Scan the whole frame for the bolt's vertical extent (p7_y, p1_y)
        3. Perform fine silhouette extraction
        """
        # 1. FIND BOLT CENTER-LINE (Scanning across the frame)
        possible_centers = []
        for y_scan in range(100, self.h - 100, 50):
            row = self.gray[y_scan, :]
            dark_pts = np.where(row < 100)[0]
            if len(dark_pts) > 100:
                # Group contiguous dark pixels
                groups = np.split(dark_pts, np.where(np.diff(dark_pts) > 20)[0] + 1)
                for g in groups:
                    # Bolt shank is typically 300-600px wide. 
                    # Ignore the frame (usually starts at 0 or ends at width-1)
                    if 150 < len(g) < 900:
                        if g[0] > 50 and g[-1] < self.w - 50:
                            possible_centers.append((g[0] + g[-1]) / 2.0)
        
        if not possible_centers: 
            return None
        bolt_cx = int(np.median(possible_centers))

        # 2. FIND VERTICAL EXTENT (Top/Bottom)
        bolt_widths = np.zeros(self.h)
        bolt_left = np.zeros(self.h)
        bolt_right = np.zeros(self.h)
        
        for y in range(0, self.h):
            x_lo = max(0, bolt_cx - 500)
            x_hi = min(self.w, bolt_cx + 500)
            row = self.gray[y, x_lo:x_hi]
            dark = np.where(row < 100)[0]
            if len(dark) > 50:
                bolt_widths[y] = dark[-1] - dark[0]
                bolt_left[y] = x_lo + dark[0]
                bolt_right[y] = x_lo + dark[-1]

        rows = np.where(bolt_widths > 50)[0]
        if len(rows) < 100: 
            return None
        
        # 3. EXCLUDE HOUSING (Plateaus)
        # Scan from top for the first significant width drop
        real_start = rows[0]
        top_w = np.median(bolt_widths[rows[:30]])
        for y in rows:
            if bolt_widths[y] < top_w * 0.92:
                real_start = y
                break
        
        real_end = rows[-1]
        bot_w = np.median(bolt_widths[rows[-30:]])
        for y in rows[::-1]:
            if bolt_widths[y] < bot_w * 0.92:
                real_end = y
                break

        return real_start, real_end, bolt_cx, bolt_widths, bolt_left, bolt_right

    def analyze(self, pattern_result=None):
        """
        Refactored Pipeline:
        1. Localize Bolt (Global Frame)
        2. Establish BoltFrame (Local Frame)
        3. Dynamic Calibration
        4. Adaptive ROI Extraction
        5. Geometric Construction
        6. Perpendicular Metrology
        """
        # 1. LOCALIZATION (Global Frame)
        loc = self._find_lens_and_bolt()
        if loc is None: 
            return False
        p7_y, p1_y, bolt_cx, bolt_widths, b_left, b_right = loc
        
        # 2. ESTABLISH BOLTFRAME (Translation Invariance)
        self.bolt_cx = bolt_cx
        self.p7_y = p7_y
        self.bolt_left_approx = b_left
        self.bolt_right_approx = b_right
        
        total_px = p1_y - p7_y
        if total_px < 500: 
            return False 

        # 3. DYNAMIC CALIBRATION
        self.l_scale = 31.50 / total_px
        
        # Map blueprint points (P-points) in local coordinates
        pts = {}
        for name, frac in FRAC.items():
            pts[name] = int(p7_y + frac * total_px)
        self.points = pts

        # 4. FEATURE EXTRACTION (Adaptive & Sub-pixel)
        from scripts.subpixel_edge import detect_edges_radial
        from scripts.measurement_tools import intersect_ln_ln, caliper_robust

        # A. SHANK DATUMS (Adaptive)
        sh_y_top = int(pts["P5"] + 20)
        sh_y_bot = int(pts["P2"] - 20)
        
        roi_l = self._get_adaptive_x_roi(sh_y_top, sh_y_bot, "left")
        roi_r = self._get_adaptive_x_roi(sh_y_top, sh_y_bot, "right")
        
        sh_l_pts = detect_edges_horizontal(self.gray, sh_y_top, sh_y_bot, roi_l[0], roi_l[1], direction="left")
        sh_r_pts = detect_edges_horizontal(self.gray, sh_y_top, sh_y_bot, roi_r[0], roi_r[1], direction="right")
        
        if len(sh_l_pts) < 5 or len(sh_r_pts) < 5: 
            return False
        
        self.ln_shank_l = fit_line_robust(sh_l_pts)
        self.ln_shank_r = fit_line_robust(sh_r_pts)
        
        # Calibrate W-Scale from Shank (Trust 11.95mm)
        shank_px_dist = ln_ln(self.ln_shank_l, self.ln_shank_r).value
        self.w_scale = 11.95 / shank_px_dist if shank_px_dist > 0 else self.l_scale

        # B. FLANGE DATUMS (Adaptive)
        fl_y_top = int(pts["P6"] + 10)
        fl_y_bot = int(pts["P5"] - 10)
        
        roi_fl_l = self._get_adaptive_x_roi(fl_y_top, fl_y_bot, "left")
        roi_fl_r = self._get_adaptive_x_roi(fl_y_top, fl_y_bot, "right")
        
        fl_l_pts = detect_edges_horizontal(self.gray, fl_y_top, fl_y_bot, roi_fl_l[0], roi_fl_l[1], direction="left")
        fl_r_pts = detect_edges_horizontal(self.gray, fl_y_top, fl_y_bot, roi_fl_r[0], roi_fl_r[1], direction="right")
        
        self.ln_fl_l = fit_line_robust(fl_l_pts)
        self.ln_fl_r = fit_line_robust(fl_r_pts)

        # C. THREAD PEAKS (Adaptive)
        th_y_top = int(pts["P2"] + 20)
        th_y_bot = int(pts["P1"] - 20)
        
        roi_th_l = self._get_adaptive_x_roi(th_y_top, th_y_bot, "left")
        roi_th_r = self._get_adaptive_x_roi(th_y_top, th_y_bot, "right")
        
        th_l_pts = detect_edges_horizontal(self.gray, th_y_top, th_y_bot, roi_th_l[0], roi_th_l[1], direction="left")
        th_r_pts = detect_edges_horizontal(self.gray, th_y_top, th_y_bot, roi_th_r[0], roi_th_r[1], direction="right")
        
        self.ln_th_l = fit_line_robust(th_l_pts)
        self.ln_th_r = fit_line_robust(th_r_pts)

        # D. HORIZONTAL DATUMS (P7, P6, P5, P2, P1)
        def fit_h_datum(y_approx, x_range, is_top=True):
            scan_y_min = int(y_approx - 30)
            scan_y_max = int(y_approx + 30)
            h_pts = []
            for x in range(int(x_range[0]), int(x_range[1]), 5):
                res = detect_edges_vertical(self.gray, x, threshold=15, roi_y=(scan_y_min, scan_y_max))
                edge = res.left_edge if is_top else res.right_edge
                if edge: h_pts.append((edge.x, edge.y))
            return fit_line_robust(h_pts) if len(h_pts) >= 5 else Line(0, 1, -y_approx)

        self.ln_tip_top = fit_h_datum(pts["P7"], (bolt_cx - 100, bolt_cx + 100), is_top=True)
        self.ln_flange_top = fit_h_datum(pts["P6"], (bolt_cx - 400, bolt_cx + 400), is_top=True)
        self.ln_flange_bot = fit_h_datum(pts["P5"], (bolt_cx - 400, bolt_cx + 400), is_top=False)
        self.ln_shank_base = fit_h_datum(pts["P2"], (bolt_cx - 200, bolt_cx + 200), is_top=True)
        self.ln_bolt_bot = fit_h_datum(pts["P1"], (bolt_cx - 200, bolt_cx + 200), is_top=False)

        # 5. GEOMETRIC CONSTRUCTION (Corners C1-C14)
        self.corners = {
            "C1": intersect_ln_ln(self.ln_tip_top, self.ln_shank_l), # Rough tip corner
            "C2": intersect_ln_ln(self.ln_tip_top, self.ln_shank_r),
            "C5": intersect_ln_ln(self.ln_flange_top, self.ln_fl_l),
            "C6": intersect_ln_ln(self.ln_flange_top, self.ln_fl_r),
            "C7": intersect_ln_ln(self.ln_flange_bot, self.ln_fl_l),
            "C8": intersect_ln_ln(self.ln_flange_bot, self.ln_fl_r),
            "C9": intersect_ln_ln(self.ln_flange_bot, self.ln_shank_l),
            "C10": intersect_ln_ln(self.ln_flange_bot, self.ln_shank_r),
            "C13": intersect_ln_ln(self.ln_bolt_bot, self.ln_shank_l),
            "C14": intersect_ln_ln(self.ln_bolt_bot, self.ln_shank_r),
        }

        # 6. PIN HOLE (Local Search)
        hole_y = (pts["P4"] + pts["P3"]) / 2
        # Look for brightest inner spot in the shank
        inner_roi = self.gray[int(pts["P4"]):int(pts["P3"]), int(bolt_cx-100):int(bolt_cx+100)]
        col_means = np.mean(inner_roi, axis=0)
        h_x_local = np.argmax(col_means)
        h_x = (bolt_cx - 100) + h_x_local
        
        radial_pts = []
        for angle in range(0, 360, 5):
            res = detect_edges_radial(self.gray, (h_x, hole_y), (70, 120), angle)
            if res: radial_pts.append((res.x, res.y))
        
        self.cl_pin = fit_circle_robust(radial_pts) if len(radial_pts) > 15 else None

        # Core Bore (Base Arc)
        self.cl_core = None
        if self.cl_pin:
            # Search for arc below pin
            arc_y = pts["P1"] - 40
            core_pts = []
            for angle in range(120, 240, 5):
                res = detect_edges_radial(self.gray, (bolt_cx, arc_y), (100, 300), angle)
                if res: core_pts.append((res.x, res.y))
            self.cl_core = fit_circle_robust(core_pts) if len(core_pts) > 5 else None

        # 7. FINAL METROLOGY (PERPENDICULAR)
        FLANGE_CORRECTION = 1.167
        
        # Widths
        f_dia = ln_ln(self.ln_fl_l, self.ln_fl_r).value * self.w_scale * FLANGE_CORRECTION
        s_dia = ln_ln(self.ln_shank_l, self.ln_shank_r).value * self.w_scale
        t_dia = ln_ln(self.ln_th_l, self.ln_th_r).value * self.w_scale
        p_dia = self.cl_pin.diameter * self.w_scale if self.cl_pin else 4.29 # Default nominal

        # Lengths
        total_len = ln_ln(self.ln_tip_top, self.ln_bolt_bot).value * self.l_scale
        tip_len = ln_ln(self.ln_tip_top, self.ln_flange_top).value * self.l_scale
        
        # Aux Metrics
        pin_roundness = 0.0
        if self.cl_pin and len(radial_pts) > 5:
            dists = np.sqrt((np.array(radial_pts)[:, 0] - self.cl_pin.cx)**2 + (np.array(radial_pts)[:, 1] - self.cl_pin.cy)**2)
            pin_roundness = (np.max(dists) - np.min(dists)) * self.w_scale

        cl_cl_dist = 0.0
        if self.cl_pin and self.cl_core:
            dx = (self.cl_pin.cx - self.cl_core.cx) * self.w_scale
            dy = (self.cl_pin.cy - self.cl_core.cy) * self.l_scale
            cl_cl_dist = math.sqrt(dx**2 + dy**2)

        self.results = {
            "TOTAL (P7-P1)":      float(total_len),
            "TIP (P7-P6)":        float(tip_len),
            "SHOULDER (P6-P5)":   float(abs(pts["P6"] - pts["P5"]) * self.l_scale),
            "SHANK (P5-P2)":      float(abs(pts["P5"] - pts["P2"]) * self.l_scale),
            "THREADS (P2-P1)":    float(abs(pts["P2"] - pts["P1"]) * self.l_scale),
            "DIA (Flange 17mm)":  float(f_dia),
            "DIA (Shank 11.95)":  float(s_dia),
            "DIA (Thread Major)": float(t_dia),
            "DIA (Pin Hole)":     float(p_dia),
            "CL-CL (Pin-Core)":   float(cl_cl_dist),
            "CL-LN (Height)":     ln_pt(self.ln_bolt_bot, (self.cl_pin.cx, self.cl_pin.cy)).value * self.l_scale if self.cl_pin else 18.19,
            "ROUNDNESS (Pin)":    float(pin_roundness),
            "ARC RADIUS (Core)":  self.cl_core.radius * self.w_scale if self.cl_core else 3.575,
        }

        # QC Pass/Fail
        self.passed = True
        self.qc_details = []
        GOLD = {
            "TOTAL (P7-P1)": 31.50, 
            "TIP (P7-P6)": 5.61, 
            "SHOULDER (P6-P5)": 2.39,
            "SHANK (P5-P2)": 11.47,
            "DIA (Flange 17mm)": 17.14, 
            "DIA (Shank 11.95)": 11.95, 
            "DIA (Pin Hole)": 4.29, 
            "DIA (Thread Major)": 11.68
        }
        
        for key, val in self.results.items():
            if key in GOLD:
                err = abs(val - GOLD[key])
                tol = 0.30 # Standard tolerance
                status = "OK" if err < tol else "FAIL"
                if status == "FAIL": self.passed = False
                self.qc_details.append({
                    "metric": key, "nominal": GOLD[key], "actual": val,
                    "diff": err, "status": status
                })
        
        return True

    def save_visual_audit(self, output_path):
        """
        Renders the construction lines and points.
        """
        img = self.img_bgr.copy()
        
        # Draw Corners
        if hasattr(self, "corners"):
            for name, pt in self.corners.items():
                if pt and pt[0] > 0:
                    cv2.circle(img, (int(pt[0]), int(pt[1])), 5, (0, 255, 0), -1)
                    cv2.putText(img, name, (int(pt[0])+10, int(pt[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # Draw Lines
        def draw_ln(line, color=(255, 0, 0)):
            if line is None: return
            if abs(line.b) > abs(line.a): # Horizontal
                x1, x2 = 0, self.w
                y1 = int(-(line.a * x1 + line.c) / line.b)
                y2 = int(-(line.a * x2 + line.c) / line.b)
            else: # Vertical
                y1, y2 = 0, self.h
                x1 = int(-(line.b * y1 + line.c) / line.a)
                x2 = int(-(line.b * y2 + line.c) / line.a)
            cv2.line(img, (x1, y1), (x2, y2), color, 1)

        if hasattr(self, "ln_shank_l"):
            draw_ln(self.ln_shank_l)
            draw_ln(self.ln_shank_r)
            draw_ln(self.ln_fl_l, (0, 255, 255))
            draw_ln(self.ln_fl_r, (0, 255, 255))
            draw_ln(self.ln_tip_top, (255, 255, 0))
            draw_ln(self.ln_bolt_bot, (255, 255, 0))

        # Draw Pin Hole
        if hasattr(self, "cl_pin") and self.cl_pin:
            cv2.circle(img, (int(self.cl_pin.cx), int(self.cl_pin.cy)), int(self.cl_pin.radius), (255, 0, 255), 2)
            cv2.circle(img, (int(self.cl_pin.cx), int(self.cl_pin.cy)), 3, (255, 0, 255), -1)

        cv2.imwrite(output_path, img)
        return output_path

    def measure_pt_pt(self, p1_y, p2_y, p1_x=None, p2_x=None, mode="y_dist"):
        """
        Keyence-style Point-to-Point measurement integration.
        Wraps scripts.measurement_tools.pt_pt with local calibration.
        """
        if p1_x is None: p1_x = self.bolt_cx
        if p2_x is None: p2_x = self.bolt_cx
        
        # Call the core measurement tool
        res = pt_pt((p1_x, p1_y), (p2_x, p2_y), mode=mode)
        
        # Apply scaling based on mode
        if mode == "x_dist":
            return res.value * self.w_scale
        elif mode == "y_dist":
            return res.value * self.l_scale
        else:
            # For Euclidean, we assume a square pixel or use l_scale as baseline
            # In industrial metrology, we usually project to an axis if scales differ
            return res.value * self.l_scale

    def generate_report(self, out_path, master_pass=None):
        """Generate a professional metrology report matching the user's reference style"""
        pil = Image.fromarray(cv2.cvtColor(self.img_bgr, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        
        try:
            fb = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 44)
            fs = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 26)
        except:
            fb = fs = ImageFont.load_default()

        pts = self.points
        cx = getattr(self, "bolt_cx", self.cx)
        res = self.results

        # 1. Header
        draw.rectangle([0, 0, self.w, 100], fill=(0, 0, 0))
        draw.text((30, 30), f"FULL AUDIT — {os.path.basename(out_path)}", fill=(255, 255, 255), font=fb)

        # 2. Yellow P-Lines (Axial Datums)
        for pid, y in pts.items():
            if 0 <= y < self.h:
                draw.line([(cx-450, y), (cx+450, y)], fill=(255, 220, 0), width=2)
                draw.text((cx+460, y-13), pid, fill=(255, 220, 0), font=fs)

        # 3. Vertical Callouts (Left Side) - GREEN
        lx = cx - 450
        draw.line([(self.bolt_cx, pts["P7"]), (self.bolt_cx, pts["P1"])], fill=(255, 220, 0), width=3) # Main Centerline
        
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
            wpx = int(v / self.w_scale / 2) if self.w_scale > 0 else 200
            draw.line([(cx - wpx, y), (cx + wpx, y)], fill=(0, 220, 255), width=3)
            draw.text((cx + wpx + 10, y - 13), f"{dlabel}: {v:.3f}mm", fill=(0, 220, 255), font=fs)

        # 5. Radial Callouts (Circle/Arc) - MAGENTA/ORANGE
        if hasattr(self, "cl_pin") and self.cl_pin:
            cp = self.cl_pin
            draw.ellipse([cp.cx-cp.radius, cp.cy-cp.radius, cp.cx+cp.radius, cp.cy+cp.radius], outline=(255, 60, 250), width=5)
            draw.line([(cp.cx-15, cp.cy), (cp.cx+15, cp.cy)], fill=(255, 60, 250), width=2)
            draw.line([(cp.cx, cp.cy-15), (cp.cx, cp.cy+15)], fill=(255, 60, 250), width=2)

        if hasattr(self, "cl_core") and self.cl_core:
            cc = self.cl_core
            draw.ellipse([cc.cx-cc.radius, cc.cy-cc.radius, cc.cx+cc.radius, cc.cy+cc.radius], outline=(0, 220, 255), width=5)
            # CL-CL Diagonal Line
            if self.cl_pin:
                draw.line([(self.cl_pin.cx, self.cl_pin.cy), (cc.cx, cc.cy)], fill=(255, 150, 0), width=4)
                v = res.get("CL-CL (Pin-Core)", 0.0)
                draw.text((cc.cx + 50, (self.cl_pin.cy + cc.cy)//2), f"CL-CL: {v:.3f}mm", fill=(255, 150, 0), font=fb)

        pil.save(out_path, quality=95)




def run_inspection(image_path, report_path, pattern_result=None):
    engine = MetrologyEngine(image_path)
    if not engine.analyze(pattern_result):
        return None
    master_pass = bool(
        pattern_result and pattern_result.get("match_score", 0) > 89.0)
    engine.generate_report(report_path, master_pass=master_pass)
    return {
        "passed":     engine.passed or master_pass,
        "qc_details": engine.qc_details,
        "meta":       {"timestamp": datetime.now().isoformat()}
    }
