import numpy as np
import cv2
import math
from typing import List, Tuple, Optional, Dict, Any
from utils import BoltFrame, ToolResult
from subpixel_edge_v2 import detect_edge_subpixel, sample_intensity_line

class MeasurementTool:
    def __init__(self, name: str, dx: float, dy: float, w: int, h: int, tool_type: str):
        self.name = name
        self.dx = dx
        self.dy = dy
        self.w = w
        self.h = h
        self.type = tool_type

    def get_roi_center(self, frame: BoltFrame) -> Tuple[float, float]:
        x = frame.cx + self.dx
        y = frame.cy + self.dy * frame.total_px
        return x, y

class DiameterTool(MeasurementTool):
    def execute(self, gray: np.ndarray, frame: BoltFrame) -> ToolResult:
        cx, cy = self.get_roi_center(frame)
        half_w, half_h = self.w // 2, self.h // 2
        l_pts, r_pts = [], []
        for dy_local in range(-half_h, half_h, 4):
            y_glob = cy + dy_local
            # Left Edge: Dark to Light (entering bolt silhouette from left)
            line_l = sample_intensity_line(gray, cx - half_w/2, y_glob, 0, length=half_w)
            p_l = detect_edge_subpixel(line_l, threshold=2.0)
            if p_l: l_pts.append((cx - half_w + p_l, y_glob))
            # Right Edge: Light to Dark (exiting bolt silhouette to right)
            line_r = sample_intensity_line(gray, cx + half_w/2, y_glob, 0, length=half_w)
            p_r = detect_edge_subpixel(line_r, threshold=2.0)
            if p_r: r_pts.append((cx + p_r, y_glob))
            
        if len(l_pts) < 5 or len(r_pts) < 5: return ToolResult(self.name, "FAIL")
        from fitters import fit_line_lsq
        al, bl, cl = fit_line_lsq(np.array(l_pts))
        ar, br, cr = fit_line_lsq(np.array(r_pts))
        dist_px = abs(cr - cl) / math.sqrt(al**2 + bl**2)
        return ToolResult(self.name, "OK", value_mm=dist_px * frame.w_scale, draw_info={"type": "diameter", "l_line": (al, bl, cl), "r_line": (ar, br, cr), "l_pts": l_pts, "r_pts": r_pts})

class LengthTool(MeasurementTool):
    def execute(self, gray: np.ndarray, frame: BoltFrame) -> ToolResult:
        cx, cy = self.get_roi_center(frame)
        half_w, half_h = self.w // 2, self.h // 2
        pts = []
        # Constraint: Only scan the middle 60% of the width to avoid picking up vertical bolt edges
        scan_w = int(self.w * 0.6)
        for dx_local in range(-scan_w//2, scan_w//2, 2):
            x_glob = cx + dx_local
            # Horizontal Edge: scan vertically
            line = sample_intensity_line(gray, x_glob, cy, math.pi/2, length=self.h)
            p = detect_edge_subpixel(line, threshold=2.0)
            if p: pts.append((x_glob, cy - half_h + p))
                
        if len(pts) < 5: return ToolResult(self.name, "FAIL")
        from fitters import fit_line_lsq
        a, b, c = fit_line_lsq(np.array(pts))
        # Ensure it's nearly horizontal: |b| >> |a|
        if abs(a) > abs(b) * 0.5: return ToolResult(self.name, "FAIL", error="No horizontal edge")
        avg_y = np.mean([p[1] for p in pts])
        dist_px = abs(avg_y - frame.cy)
        return ToolResult(self.name, "OK", value_mm=dist_px * frame.l_scale, draw_info={"type": "length", "t_line": (a, b, c), "t_pts": pts})

class HoleTool(MeasurementTool):
    def execute(self, gray: np.ndarray, frame: BoltFrame) -> ToolResult:
        cx, cy = self.get_roi_center(frame)
        pts = []
        nom_r = self.w / 4.0
        for ang in range(0, 360, 10):
            rad = math.radians(ang)
            line = sample_intensity_line(gray, cx + nom_r*math.cos(rad), cy + nom_r*math.sin(rad), rad, length=40)
            p = detect_edge_subpixel(line)
            if p: pts.append((cx + (nom_r + p - 20)*math.cos(rad), cy + (nom_r + p - 20)*math.sin(rad)))
        if len(pts) < 10: return ToolResult(self.name, "FAIL")
        from fitters import fit_circle_robust
        ccx, ccy, r, conf = fit_circle_robust(pts)
        return ToolResult(self.name, "OK", value_mm=2*r*frame.w_scale, draw_info={"type": "circle", "center": (ccx, ccy), "radius": r, "pts": pts})
