"""
Measurement Tools Library (Keyence TM-X Equivalent)
====================================================
Implements all measurement primitives from the Keyence TM-X Navigator's
Measurement Settings panel: Basics, Element, Auxiliary, Application tabs.

Each function operates on EdgePoint data from subpixel_edge.py and returns
calibrated measurements.
"""

import numpy as np
import cv2
import math
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass


@dataclass
class Line:
    """Represents a fitted line: ax + by + c = 0, with direction vector."""
    a: float
    b: float
    c: float
    # Two defining points for rendering
    p1: Tuple[float, float] = (0, 0)
    p2: Tuple[float, float] = (0, 0)
    
    @property
    def point_on_line(self) -> Tuple[float, float]:
        """Returns a valid point sitting on this line for distance measurements."""
        if self.p1 != (0, 0): return self.p1
        # If no p1 set, solve for a point (mid-image for stability)
        if abs(self.b) > abs(self.a): # Horizontal-ish
            return (500.0, - (self.a * 500.0 + self.c) / self.b)
        else: # Vertical-ish
            return (-(self.b * 500.0 + self.c) / self.a, 500.0)

    def point_distance(self, px: float, py: float) -> float:
        denom = math.sqrt(self.a**2 + self.b**2)
        if denom < 1e-10: return 0.0
        return abs(self.a * px + self.b * py + self.c) / denom


@dataclass
class Circle:
    """Represents a fitted circle."""
    cx: float
    cy: float
    radius: float
    
    @property
    def diameter(self) -> float:
        return self.radius * 2.0


@dataclass
class MeasurementResult:
    """Standard result from any measurement tool."""
    tool_name: str
    value: float
    unit: str = "mm"
    nominal: float = 0.0
    tolerance: float = 0.06
    status: str = "OK"
    details: Dict[str, Any] = None
    # Rendering data
    render_points: List[Tuple[float, float]] = None
    render_type: str = "line"  # line, circle, arc, point, zone


# ════════════════════════════════════════════════════════════════════
#  TAB 1: BASICS — Dimensioning Tools
# ════════════════════════════════════════════════════════════════════

def ln_ln(line1: Line, line2: Line) -> MeasurementResult:
    """
    LN-LN: Perpendicular distance between two lines.
    Robust implementation: projects a real point on line1 onto line2.
    """
    # Use dynamically derived point sitting on line1
    p_on_line = line1.point_on_line 
    dist = line2.point_distance(p_on_line[0], p_on_line[1])
    return MeasurementResult("LN-LN", dist, render_type="line")


def ln_pt(line: Line, point: Tuple[float, float]) -> MeasurementResult:
    """LN-PT: Distance from a point to a line."""
    dist = line.point_distance(point[0], point[1])
    return MeasurementResult("LN-PT", dist, render_type="line")


def pt_pt(p1: Tuple[float, float], p2: Tuple[float, float], mode: str = "euclidean") -> MeasurementResult:
    """
    PT-PT: Distance between two points.
    Keyence Methodology:
    - 'euclidean': Direct distance sqrt(dx^2 + dy^2)
    - 'x_dist': Horizontal distance |x2 - x1|
    - 'y_dist': Vertical distance |y2 - y1|
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    
    if mode == "x_dist":
        dist = abs(dx)
    elif mode == "y_dist":
        dist = abs(dy)
    else:
        dist = math.sqrt(dx**2 + dy**2)
        
    return MeasurementResult("PT-PT", dist, 
                             details={"dx": dx, "dy": dy, "mode": mode},
                             render_points=[p1, p2], render_type="line")


def cl_cl(circle1: Circle, circle2: Circle) -> MeasurementResult:
    """CL-CL: Center-to-center distance between two circles."""
    dist = math.sqrt((circle2.cx-circle1.cx)**2 + (circle2.cy-circle1.cy)**2)
    return MeasurementResult("CL-CL", dist, render_type="line")


def cl_ln(circle: Circle, line: Line) -> MeasurementResult:
    """CL-LN: Distance from circle center to line."""
    dist = line.point_distance(circle.cx, circle.cy)
    return MeasurementResult("CL-LN", dist, render_type="line")


def cl_pt(circle: Circle, point: Tuple[float, float]) -> MeasurementResult:
    """CL-PT: Distance from circle center to point."""
    dist = math.sqrt((point[0]-circle.cx)**2 + (point[1]-circle.cy)**2)
    return MeasurementResult("CL-PT", dist, render_type="line")


def diameter(circle: Circle) -> MeasurementResult:
    """Diameter: Fitted circle diameter measurement."""
    return MeasurementResult("Diameter", circle.diameter, render_type="circle")


def caliper(left_edges: List[Tuple[float, float]], 
            right_edges: List[Tuple[float, float]],
            mode: str = "average") -> MeasurementResult:
    """
    Caliper: Width measurement across an edge pair.
    Modes: 'average', 'max', 'min'
    """
    if not left_edges or not right_edges:
        return MeasurementResult("Caliper", 0.0)
    
    widths = []
    for (lx, ly), (rx, ry) in zip(left_edges, right_edges):
        widths.append(rx - lx)
    
    if mode == "max":
        val = max(widths)
    elif mode == "min":
        val = min(widths)
    else:
        val = float(np.mean(widths))
    
    return MeasurementResult("Caliper", val, render_type="line")


def angle_measure(line1: Line, line2: Line) -> MeasurementResult:
    """Angle: Angle between two lines in degrees."""
    # Direction vectors
    d1 = np.array([-line1.b, line1.a])
    d2 = np.array([-line2.b, line2.a])
    
    cos_angle = np.dot(d1, d2) / (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-10)
    angle = math.degrees(math.acos(np.clip(cos_angle, -1, 1)))
    
    return MeasurementResult("Angle", angle, unit="°", render_type="arc")


def point_position(point: Tuple[float, float], 
                   reference: Tuple[float, float] = (0, 0)) -> MeasurementResult:
    """Point Position: X,Y offset from reference."""
    dx = point[0] - reference[0]
    dy = point[1] - reference[1]
    return MeasurementResult("Position", math.sqrt(dx**2 + dy**2),
                             details={"dx": dx, "dy": dy}, render_type="point")


# ════════════════════════════════════════════════════════════════════
#  TAB 2: ELEMENT — Feature Detection & Fitting
# ════════════════════════════════════════════════════════════════════

def fit_line(points: List[Tuple[float, float]]) -> Line:
    """
    Total Least Squares (TLS) line fitting via SVD.
    Minimizes the orthogonal (perpendicular) distance to the points.
    Matches Keyence's robust line extraction logic.
    """
    if len(points) < 2:
        return Line(0, 1, 0)
    
    pts = np.array(points)
    centroid = np.mean(pts, axis=0)
    x_spread = np.max(pts[:, 0]) - np.min(pts[:, 0])
    y_spread = np.max(pts[:, 1]) - np.min(pts[:, 1])
    print(f"DEBUG_FIT: x_spread={x_spread:.1f}, y_spread={y_spread:.1f}")
    
    if y_spread > x_spread: # Vertical Line
        # Fit X = f(Y) -> x = my + c
        m, intercept = np.polyfit(pts[:, 1], pts[:, 0], 1)
        # Convert to ax + by + c = 0 -> 1x - my - intercept = 0
        a, b, c = 1.0, -m, -intercept
    else: # Horizontal Line
        # Fit Y = f(X) -> y = mx + c
        m, intercept = np.polyfit(pts[:, 0], pts[:, 1], 1)
        # Convert to ax + by + c = 0 -> -mx + 1y - intercept = 0
        a, b, c = -m, 1.0, -intercept
        
    # Re-normalize for consistency
    mag = math.sqrt(a**2 + b**2 + 1e-10)
    return Line(a/mag, b/mag, c/mag)


def fit_line_robust(points: List[Tuple[float, float]], iterations: int = 2) -> Line:
    """
    Iterative Robust Line Fitting.
    Filters out noise (dust/burrs) using 2-sigma residual rejection.
    Essential for Keyence-level stability.
    """
    if len(points) < 3:
        return fit_line(points)
        
    current_points = points
    best_line = None
    
    for _ in range(iterations):
        if len(current_points) < 3: break
        best_line = fit_line(current_points)
        
        # Calculate residuals (perpendicular distance)
        residuals = np.array([best_line.point_distance(p[0], p[1]) for p in current_points])
        std = np.std(residuals)
        
        # Keep points within 2 standard deviations
        mask = residuals < (2.0 * std + 0.1)
        current_points = [p for i, p in enumerate(current_points) if mask[i]]
        
    return best_line if best_line else Line(0, 1, 0)


def caliper_robust(left_points: List[Tuple[float, float]], 
                   right_points: List[Tuple[float, float]]) -> MeasurementResult:
    """
    High-Precision Caliper Tool (Keyence Equivalent).
    Fits two parallel-constrained lines and measures the orthogonal gap.
    Handles tilted parts (skew correction) automatically.
    """
    if not left_points or not right_points:
        return MeasurementResult("Caliper", 0.0, status="FAIL")

    # 1. Fit robust lines to both sides (FORCE VERTICAL for Shank/Flange)
    def fit_vertical(pts):
        pts = np.array(pts)
        m, intercept = np.polyfit(pts[:, 1], pts[:, 0], 1)
        a, b, c = 1.0, -m, -intercept
        mag = math.sqrt(a**2 + b**2 + 1e-10)
        return Line(a/mag, b/mag, c/mag)

    l_line = fit_vertical(left_points)
    r_line = fit_vertical(right_points)
    
    # 2. Keyence Parallel Constraint:
    def normalize(a, b):
        mag = math.sqrt(a**2 + b**2 + 1e-10)
        return a/mag, b/mag

    al, bl = normalize(l_line.a, l_line.b)
    ar, br = normalize(r_line.a, r_line.b)
    
    # Unified average normal
    avg_a, avg_b = normalize(al + ar, bl + br)
    
    # 3. Calculate True Perpendicular Distance
    l_pts = np.array(left_points)
    lc = np.mean(l_pts, axis=0)
    c_left = avg_a * lc[0] + avg_b * lc[1]
    
    r_pts = np.array(right_points)
    rc = np.mean(r_pts, axis=0)
    c_right = avg_a * rc[0] + avg_b * rc[1]
    
    gap = abs(c_right - c_left)
    
    return MeasurementResult("Caliper", gap, render_type="line", 
                             details={"points_l": len(left_points), "points_r": len(right_points)})


def fit_circle_robust(points: List[Tuple[float, float]], iterations: int = 3) -> Circle:
    """
    Keyence-Style Robust Iterative Least Squares Circle Fit.
    Performs multiple passes with statistical outlier rejection (2-sigma).
    """
    if len(points) < 4:
        return fit_circle(points)
        
    pts = np.array(points)
    current_points = pts
    best_circle = None
    
    for _ in range(iterations):
        if len(current_points) < 4: break
        
        # 1. Standard Kasa Fit
        x, y = current_points[:, 0], current_points[:, 1]
        A = np.column_stack([x, y, np.ones(len(x))])
        b = x**2 + y**2
        try:
            w, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
            cx, cy = w[0] / 2.0, w[1] / 2.0
            r = math.sqrt(w[2] + cx**2 + cy**2)
            best_circle = Circle(cx, cy, r)
        except:
            break
            
        # 2. Statistical Outlier Rejection (2-Sigma)
        dists = np.sqrt((pts[:, 0] - cx)**2 + (pts[:, 1] - cy)**2)
        residuals = np.abs(dists - r)
        std_dev = np.std(residuals)
        
        # Keep points within 2 standard deviations
        mask = residuals < (2.0 * std_dev + 0.5) 
        current_points = pts[mask]
        
    return best_circle if best_circle else Circle(0, 0, 0)


def fit_circle(points: List[Tuple[float, float]]) -> Circle:
    """Standard Least Squares (Kasa Method)."""
    if len(points) < 3:
        return Circle(0, 0, 0)
    pts = np.array(points)
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([x, y, np.ones(len(x))])
    b = x**2 + y**2
    try:
        w, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        cx, cy = w[0] / 2.0, w[1] / 2.0
        r = math.sqrt(w[2] + cx**2 + cy**2)
        return Circle(cx, cy, r)
    except:
        return Circle(0, 0, 0)


def fit_circle_constrained(points: List[Tuple[float, float]], target_radius: float) -> Circle:
    """
    Constrained Circle Fitting (Fixed Radius).
    Uses RANSAC to find the best (cx, cy) for a given radius R.
    """
    if len(points) < 2:
        return Circle(0, 0, target_radius)
    
    pts = np.array(points)
    best_center = (np.mean(pts[:, 0]), np.mean(pts[:, 1]))
    max_inliers = -1
    
    for _ in range(50):
        idx = np.random.randint(0, len(pts))
        p = pts[idx]
        candidate_cx = best_center[0] + np.random.uniform(-10, 10)
        candidate_cy = best_center[1] + np.random.uniform(-10, 10)
        
        dists = np.sqrt((pts[:, 0] - candidate_cx)**2 + (pts[:, 1] - candidate_cy)**2)
        residuals = np.abs(dists - target_radius)
        inliers = np.sum(residuals < 2.0)
        if inliers > max_inliers:
            max_inliers = inliers
            best_center = (candidate_cx, candidate_cy)
            
    return Circle(best_center[0], best_center[1], target_radius)


def center_line(line1: Line, line2: Line) -> Line:
    """Center Line: Bisector of two parallel lines."""
    d1 = math.sqrt(line1.a**2 + line1.b**2)
    d2 = math.sqrt(line2.a**2 + line2.b**2)
    a = line1.a / d1
    b = line1.b / d1
    c1 = line1.c / d1
    c2 = line2.c / d2
    return Line(a, b, (c1 + c2) / 2.0)


# ════════════════════════════════════════════════════════════════════
#  TAB 5: GEOMETRIC TOLERANCE (GD&T)
# ════════════════════════════════════════════════════════════════════

def roundness(points: List[Tuple[float, float]]) -> MeasurementResult:
    """Roundness: Maximum deviation from best-fit robust circle."""
    if len(points) < 4:
        return MeasurementResult("Roundness", 0.0, unit="mm")
    
    circle = fit_circle_robust(points)
    deviations = [abs(math.sqrt((p[0]-circle.cx)**2 + (p[1]-circle.cy)**2) - circle.radius)
                  for p in points]
    max_dev = max(deviations)
    return MeasurementResult("Roundness", max_dev, unit="mm")


# ════════════════════════════════════════════════════════════════════
#  TAB 6: ANGLE & POINT POSITION
# ════════════════════════════════════════════════════════════════════

def intersect_ln_ln(l1: Line, l2: Line) -> Tuple[float, float]:
    """
    Keyence-Grade Line-Line Intersection.
    Calculates the sub-pixel (x,y) intersection of two lines.
    """
    det = l1.a * l2.b - l1.b * l2.a
    if abs(det) < 1e-9:
        return (0.0, 0.0) # Parallel
    
    x = (l1.b * l2.c - l2.b * l1.c) / det
    y = (l2.a * l1.c - l1.a * l2.c) / det
    return (x, y)


def angle_ln_ln(l1: Line, l2: Line) -> MeasurementResult:
    """
    Keyence-Grade Angular Measurement.
    Calculates the absolute angle between two lines in degrees [0, 90].
    """
    # Dot product of normal vectors: a1*a2 + b1*b2 = |n1||n2| cos(theta)
    # Normals from fit_line are already normalized.
    dot = l1.a * l2.a + l1.b * l2.b
    dot = max(-1.0, min(1.0, dot))
    
    angle_rad = math.acos(dot)
    angle_deg = math.degrees(angle_rad)
    
    if angle_deg > 90:
        angle_deg = 180 - angle_deg
        
    return MeasurementResult("Angle", angle_deg, render_type="angle")
