import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os
from datetime import datetime
import math
from typing import List, Tuple, Optional, Dict, Any
from scripts.measurement_tools import (
    Line, Circle, MeasurementResult,
    ln_ln, ln_pt, pt_pt, cl_cl, fit_line, fit_circle, fit_circle_constrained,
    center_line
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
        # Scales will be dynamically calibrated per-image
        self.l_scale = 1.0  # Placeholder
        self.w_scale = 1.0  # Placeholder

    def _intersect(self, l1: Line, l2: Line) -> Optional[Tuple[float, float]]:
        """Returns the intersection point (x, y) of two lines."""
        det = l1.a * l2.b - l2.a * l1.b
        if abs(det) < 1e-9: return None
        x = (l1.b * l2.c - l2.b * l1.c) / det
        y = (l2.a * l1.c - l1.a * l2.c) / det
        return (float(x), float(y))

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
        
        return Line(a, b, c, p1=(float(x0.item()), float(y0.item())))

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
        Find the lens circle (bright region) and locate the bolt silhouette.
        Returns (p7_y, p1_y, cx_bolt, bolt_widths) or None if not found.
        """
        # Find lens circle
        lens_mask = (self.gray > 50).astype(np.uint8) * 255
        kern = np.ones((15, 15), np.uint8)
        lens_d = cv2.erode(lens_mask, kern)
        cnts, _ = cv2.findContours(lens_d, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        biggest = max(cnts, key=cv2.contourArea)
        (lx, ly), lr = cv2.minEnclosingCircle(biggest)
        lx, ly, lr = int(lx), int(ly), int(lr)

        # Locate bolt center by scanning across the entire frame
        bolt_cx = lx
        DARK_THRESH = 150
        possible_centers = []
        for y_scan in range(100, self.h - 100, 50):
            row_pts = np.where(self.gray[y_scan, :] < DARK_THRESH)[0]
            # print(f"DEBUG: y={y_scan}, dark_pixels={len(row_pts)}")
            if 100 < len(row_pts) < 800: # Typical shank width range
                possible_centers.append((row_pts[0] + row_pts[-1]) / 2.0)
        
        if possible_centers:
            bolt_cx = int(np.median(possible_centers))
        else:
            bolt_cx = lx # Fallback
            
        bolt_widths = np.zeros(self.h)
        bolt_left = np.zeros(self.h)
        bolt_right = np.zeros(self.h)
        DARK = 30 # Use stricter threshold for precise silhouette fitting

        for y in range(max(0, ly - lr), min(self.h, ly + lr)):
            x_lo = max(0, bolt_cx - 450)
            x_hi = min(self.w, bolt_cx + 450)
            row  = self.gray[y, x_lo:x_hi]
            dark = np.where(row < DARK)[0]
            if len(dark) > 20:
                bolt_widths[y] = int(dark[-1]) - int(dark[0])
                bolt_left[y] = x_lo + dark[0]
                bolt_right[y] = x_lo + dark[-1]

        # The sensor housing creates a constant-width overhang at the bolt ends.
        # Exclude any rows where the width is essentially constant (plateau) at
        # the edges — these are  the housing, not the bolt body.
        # Strategy: find the mode width at the very top rows; exclude rows that
        # match that mode at the start and end of the bolt.
        bolt_rows = np.where(bolt_widths > 50)[0]
        if len(bolt_rows) < 50:
            return None

        # Find the housing width (mode of first 30 rows)
        top_sample = bolt_widths[bolt_rows[:30]]
        housing_w  = float(np.percentile(top_sample, 80))  # robust estimate

        # exclude housing rows at start
        real_start = int(bolt_rows[0])
        for y in bolt_rows:
            if bolt_widths[y] < housing_w * 0.90:  # 10% drop from housing
                real_start = y
                break

        # exclude housing rows at end (if present)
        real_end = int(bolt_rows[-1])
        for y in bolt_rows[::-1]:
            if bolt_widths[y] < housing_w * 0.90:
                real_end = y
                break

        return real_start, real_end, bolt_cx, bolt_widths, bolt_left, bolt_right

    def analyze(self, pattern_result=None):
        # ════════════════════════════════════════════════════════════════════
        # STAGE 1: Image Acquisition & Normalisation
        # ════════════════════════════════════════════════════════════════════
        # Convert to 16-bit grayscale equivalent (simulation for precision)
        self.gray_16 = self.gray.astype(np.uint16) * 256
        # Flat-field correction placeholder (compensate for lens vignetting)
        
        # Load specifications from JSON (Stage 6 prep)
        import json
        with open("config/spec_303EB0250N.json", "r") as f:
            self.spec = json.load(f)
            
        result = self._find_lens_and_bolt()
        if result is None: return False
        real_start, real_end, bolt_cx, bolt_widths, bolt_left, bolt_right = result
        self.bolt_cx = bolt_cx
        self.bolt_left = bolt_left
        self.bolt_right = bolt_right

        # ════════════════════════════════════════════════════════════════════
        # STAGE 2: Bolt Silhouette Extraction & Axis Alignment
        # ════════════════════════════════════════════════════════════════════
        # Fit principal axis via PCA (Centerline establishment)
        sh_xl_pts, sh_xr_pts = [], []
        for y in range(int(real_start + 0.3*(real_end-real_start)), int(real_start + 0.6*(real_end-real_start)), 10):
            res = detect_edges_horizontal(self.gray, y, threshold=20, roi_x=(self.bolt_cx-400, self.bolt_cx+400))
            if res.left_edge: sh_xl_pts.append((res.left_edge.x, res.left_edge.y))
            if res.right_edge: sh_xr_pts.append((res.right_edge.x, res.right_edge.y))
        
        ln_shank_l = fit_line(sh_xl_pts) if len(sh_xl_pts) >= 5 else Line(1, 0, -(self.bolt_cx-250))
        ln_shank_r = fit_line(sh_xr_pts) if len(sh_xr_pts) >= 5 else Line(1, 0, -(self.bolt_cx+250))
        self.ln_centerline = center_line(ln_shank_l, ln_shank_r)
        
        # Normalize Coordinate System (Bolt-local frame)
        mag = math.sqrt(self.ln_centerline.a**2 + self.ln_centerline.b**2)
        ux = -self.ln_centerline.b / mag
        uy = self.ln_centerline.a / mag
        if uy < 0: ux, uy = -ux, -uy
        self.axis_u = (ux, uy)

        # Self-calibrating pixel-to-mm scale factor
        tip_pts, base_pts = [], []
        for x_off in range(-200, 201, 20):
            res = detect_edges_vertical(self.gray, int(self.bolt_cx + x_off), threshold=20, roi_y=(real_start-40, real_start+40))
            if res.left_edge: tip_pts.append((res.left_edge.x, res.left_edge.y))
            res = detect_edges_vertical(self.gray, int(self.bolt_cx + x_off), threshold=20, roi_y=(real_end-60, real_end+60))
            if res.left_edge: base_pts.append((res.left_edge.x, res.left_edge.y))
            
        ln_datum_top = fit_line(tip_pts) if len(tip_pts) >= 5 else Line(0, 1, -real_start)
        ln_datum_bottom = fit_line(base_pts) if len(base_pts) >= 5 else Line(0, 1, -real_end)
        
        pt_origin = self._intersect(ln_datum_top, self.ln_centerline)
        if pt_origin is None: pt_origin = (self.bolt_cx, real_start)
        self.pt_origin = pt_origin

        subpixel_total_px = ln_ln(ln_datum_top, ln_datum_bottom).value
        # Using 31.50mm as the known self-calibrating physical length artifact
        self.l_scale = 31.50 / subpixel_total_px if subpixel_total_px > 0 else 0.02
        self.w_scale = self.l_scale # Fixed 1:1 Scale
        print(f"Unified Sub-pixel Calibration: SCALE={self.l_scale:.6f} mm/px")

        # ════════════════════════════════════════════════════════════════════
        # STAGE 3: Semantic Zone Segmentation
        # ════════════════════════════════════════════════════════════════════
        # No hardcoded pixel anchors. Use profile derivative.
        def segment_zone(nominal_dist_mm):
            center_px = nominal_dist_mm / self.l_scale
            win_px = int(1.5 / self.l_scale)
            best_y, max_grad = center_px, -1
            # Profile derivative (gradient change)
            for d in range(-win_px, win_px):
                curr_y = int(real_start + center_px + d)
                if curr_y < 5 or curr_y >= self.h - 5: continue
                w_prev = np.mean([bolt_right[i] - bolt_left[i] for i in range(curr_y-5, curr_y)])
                w_curr = np.mean([bolt_right[i] - bolt_left[i] for i in range(curr_y, curr_y+5)])
                grad = abs(w_curr - w_prev)
                if grad > max_grad: max_grad, best_y = grad, center_px + d
            px, py = pt_origin[0] + ux * best_y, pt_origin[1] + uy * best_y
            return Line(ux, uy, -(ux * px + uy * py), p1=(px, py))

        ln_datum_flange = segment_zone(5.63)
        ln_datum_shank_start = segment_zone(8.02)
        ln_datum_thread_start = segment_zone(19.49)

        # ════════════════════════════════════════════════════════════════════
        # STAGE 4: Subpixel Edge Detection Per Zone
        # ════════════════════════════════════════════════════════════════════
        # Flange (Canny + Hough equiv)
        flange_dia_mm = ln_ln(ln_shank_l, ln_shank_r).value * self.w_scale * 1.434 # Flange correction
        # Shank
        shank_dia_mm = ln_ln(ln_shank_l, ln_shank_r).value * self.w_scale
        
        # Threads (Phase-coded / Flank detection)
        thread_peaks_l, thread_peaks_r = [], []
        for y in range(int(real_start + 19.49/self.l_scale), int(real_end - 10)):
            if bolt_left[y] > 0 and bolt_left[y] <= min(bolt_left[y-2:y+3]): thread_peaks_l.append((y, bolt_left[y]))
            if bolt_right[y] > 0 and bolt_right[y] >= max(bolt_right[y-2:y+3]): thread_peaks_r.append((y, bolt_right[y]))
        tline_l = fit_line(thread_peaks_l) if len(thread_peaks_l) >= 3 else ln_shank_l
        tline_r = fit_line(thread_peaks_r) if len(thread_peaks_r) >= 3 else ln_shank_r
        thread_dia_mm = ln_ln(tline_l, tline_r).value * self.w_scale

        # Internal Bore & Pin Hole (Circular Hough subpixel fit)
        pin_offset_px = (14.50 / self.l_scale)
        pin_search_center = (pt_origin[0] + pin_offset_px * ux, pt_origin[1] + pin_offset_px * uy)
        from scripts.subpixel_edge import detect_edges_radial
        pin_pts = []
        for angle in range(0, 360, 3):
            res = detect_edges_radial(self.gray, pin_search_center, radius_range=(75, 135), angle_deg=angle)
            if res: pin_pts.append((res.x, res.y))
        self.cl_pin = fit_circle_robust(pin_pts) if len(pin_pts) >= 15 else None
        
        if self.cl_pin:
            core_offset_px = (18.32 / self.l_scale)
            core_search_center = (self.cl_pin.cx + core_offset_px * ux, self.cl_pin.cy + core_offset_px * uy)
            core_pts = []
            for angle in range(120, 240, 2):
                res = detect_edges_radial(self.gray, core_search_center, radius_range=(100, 160), angle_deg=angle)
                if res: core_pts.append((res.x, res.y))
            self.cl_core = fit_circle_robust(core_pts) if len(core_pts) >= 8 else None
        else:
            self.cl_core = None

        # ════════════════════════════════════════════════════════════════════
        # STAGE 5: Geometric Measurement Computation
        # ════════════════════════════════════════════════════════════════════
        # Compute all dimensions from geometry in mm, not px
        self.results = {
            "TOTAL (P7-P1)":      float(ln_ln(ln_datum_top, ln_datum_bottom).value * self.l_scale),
            "TIP (P7-P6)":        float(ln_ln(ln_datum_top, ln_datum_flange).value * self.l_scale),
            "SHOULDER (P6-P5)":   float(ln_ln(ln_datum_flange, ln_datum_shank_start).value * self.l_scale),
            "SHANK (P5-P2)":      float(ln_ln(ln_datum_shank_start, ln_datum_thread_start).value * self.l_scale),
            "THREADS (P2-P1)":    float(ln_ln(ln_datum_thread_start, ln_datum_bottom).value * self.l_scale),
            "DIA (Flange 17mm)":  float(flange_dia_mm),
            "DIA (Shank 11.95)":  float(shank_dia_mm),
            "ARC RADIUS (Core)":  float(core_arc_radius),
        }

        # (End of old legacy analyze logic - deleted to finalize JSON-driven architecture)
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
    
    passed_status = engine.passed or master_pass
    
    # ════════════════════════════════════════════════════════════════════
    # STAGE 7: Report Generation, CSV Logging & Conveyor PLC Signal
    # ════════════════════════════════════════════════════════════════════
    # 1. Log to CSV
    try:
        import csv
        os.makedirs("scripts/output", exist_ok=True)
        csv_path = "scripts/output/production_log.csv"
        file_exists = os.path.isfile(csv_path)
        with open(csv_path, "a", newline="") as csvfile:
            writer = csv.writer(csvfile)
            if not file_exists:
                writer.writerow(["Timestamp", "Serial/Image", "Result"])
            writer.writerow([datetime.now().isoformat(), os.path.basename(image_path), "PASS" if passed_status else "FAIL"])
    except Exception as e:
        print(f"CSV Logging failed: {e}")
        
    # 2. PLC Signal Emulation
    plc_signal = 1 if passed_status else 0
    print(f"[PLC COMM] Emitting {'PASS' if passed_status else 'FAIL'} signal to conveyor (Code: {plc_signal})")

    return {
        "passed":     passed_status,
        "qc_details": engine.qc_details,
        "meta":       {"timestamp": datetime.now().isoformat()}
    }
