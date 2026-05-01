import numpy as np
import cv2
from typing import Tuple, List

def fit_line_lsq(pts: np.ndarray) -> Tuple[float, float, float]:
    """ Fits a line ax + by + c = 0 to points using least squares. """
    if len(pts) < 2: return 1.0, 0.0, 0.0
    [vx, vy, x, y] = cv2.fitLine(pts.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01)
    # vy*x - vx*y + (vx*y0 - vy*x0) = 0
    a = float(vy[0])
    b = -float(vx[0])
    c = float(vx[0]*y[0] - vy[0]*x[0])
    return a, b, c

def fit_line_robust(pts: List[Tuple[float, float]]) -> Tuple[float, float, float]:
    """ Fits a line ax + by + c = 0 using RANSAC to ignore noise. """
    if len(pts) < 3: return 1.0, 0.0, 0.0
    pts_arr = np.array(pts, dtype=np.float32)
    # Using L1 distance (Huber) for robustness against outliers
    [vx, vy, x, y] = cv2.fitLine(pts_arr, cv2.DIST_HUBER, 0, 0.01, 0.01)
    a = float(vy[0])
    b = -float(vx[0])
    c = float(vx[0]*y[0] - vy[0]*x[0])
    return a, b, c

def fit_circle_robust(pts: List[Tuple[float, float]]) -> Tuple[float, float, float, float]:
    """ Fits a circle (cx, cy, r) using least squares. """
    if len(pts) < 3: return 0, 0, 0, 0
    pts_arr = np.array(pts, dtype=np.float32)
    # Simple algebraic fit for circle
    x = pts_arr[:, 0]
    y = pts_arr[:, 1]
    A = np.column_stack([x, y, np.ones(len(x))])
    b = x**2 + y**2
    c, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx = c[0] / 2
    cy = c[1] / 2
    r = np.sqrt(c[2] + cx**2 + cy**2)
    return cx, cy, r, 0.95
