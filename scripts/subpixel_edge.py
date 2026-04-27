
import numpy as np
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple, Any

@dataclass
class EdgePoint:
    x: float
    y: float
    strength: float
    side: str  # "left" or "right"

@dataclass
class EdgeScanResult:
    scanline: int
    left_edge: Optional[EdgePoint] = None
    right_edge: Optional[EdgePoint] = None
    width_px: float = 0.0

def detect_edges_horizontal(gray, y, threshold=15, roi_x=None, hole_mode=False):
    h, w = gray.shape
    if not (0 <= y < h): return EdgeScanResult(scanline=y)
    start_x = roi_x[0] if roi_x else 0
    end_x = roi_x[1] if roi_x else w
    line = gray[y, start_x:end_x].astype(np.float32)
    kernel = np.array([-1, -8, 0, 8, 1], dtype=np.float32) / 12.0
    grad = np.convolve(line, kernel, mode='same')
    peaks = []
    for i in range(2, len(grad)-2):
        if abs(grad[i]) > threshold:
            if (grad[i] > grad[i-1] and grad[i] > grad[i+1]) or \
               (grad[i] < grad[i-1] and grad[i] < grad[i+1]):
                y1, y2, y3 = grad[i-1], grad[i], grad[i+1]
                denom = (y1 - 2*y2 + y3)
                if abs(denom) > 1e-6:
                    offset = 0.5 * (y1 - y3) / denom
                    precise_x = start_x + i + offset
                    is_rising = (grad[i] > 0)
                    if hole_mode:
                        side = "left" if is_rising else "right"
                    else:
                        side = "left" if not is_rising else "right"
                    peaks.append(EdgePoint(precise_x, y, abs(grad[i]), side))
    left_edges = [p for p in peaks if p.side == "left"]
    right_edges = [p for p in peaks if p.side == "right"]
    result = EdgeScanResult(scanline=y)
    if left_edges and right_edges:
        # For a HOLE, we want the LARGEST continuous span of light
        best_width = -1
        for l in left_edges:
            for r in right_edges:
                width = r.x - l.x
                if 2 < width < 350:
                    mid_x = int((l.x + r.x) / 2)
                    if 0 <= mid_x < w:
                        if gray[y, mid_x] > 150: # Strict intensity for true light
                            if width > best_width:
                                result.left_edge = l
                                result.right_edge = r
                                best_width = width
        if result.left_edge and result.right_edge:
            result.width_px = result.right_edge.x - result.left_edge.x
    return result

def detect_edges_vertical(gray, x, threshold=15, roi_y=None):
    h, w = gray.shape
    if not (0 <= x < w): return EdgeScanResult(scanline=x)
    start_y = roi_y[0] if roi_y else 0
    end_y = roi_y[1] if roi_y else h
    line = gray[start_y:end_y, x].astype(np.float32)
    kernel = np.array([-1, -8, 0, 8, 1], dtype=np.float32) / 12.0
    grad = np.convolve(line, kernel, mode='same')
    peaks = []
    for i in range(2, len(grad)-2):
        if abs(grad[i]) > threshold:
            if (grad[i] > grad[i-1] and grad[i] > grad[i+1]) or \
               (grad[i] < grad[i-1] and grad[i] < grad[i+1]):
                y1, y2, y3 = grad[i-1], grad[i], grad[i+1]
                denom = (y1 - 2*y2 + y3)
                if abs(denom) > 1e-6:
                    offset = 0.5 * (y1 - y3) / denom
                    precise_y = start_y + i + offset
                    is_falling = (grad[i] < 0)
                    side = "left" if is_falling else "right" # top/bottom mapping
                    peaks.append(EdgePoint(x, precise_y, abs(grad[i]), side))
    left_edges = [p for p in peaks if p.side == "left"]
    right_edges = [p for p in peaks if p.side == "right"]
    result = EdgeScanResult(scanline=x)
    if left_edges: result.left_edge = min(left_edges, key=lambda p: p.y)
    if right_edges: result.right_edge = max(right_edges, key=lambda p: p.y)
    return result

def detect_edges_radial(gray: np.ndarray, center: Tuple[float, float], radius_range: Tuple[float, float], angle_deg: float) -> Optional[EdgePoint]:
    """
    Keyence-Style Radial Edge Detection.
    Searches along a line radiating from the center at a specific angle.
    Used for high-precision Circle and Arc fitting.
    """
    h, w = gray.shape
    cx, cy = center
    r_min, r_max = radius_range
    angle_rad = math.radians(angle_deg)
    
    # Direction vector
    dx = math.cos(angle_rad)
    dy = math.sin(angle_rad)
    
    # Sample intensity along the radial line
    samples = []
    r_vals = np.linspace(r_min, r_max, int(r_max - r_min) * 2)
    for r in r_vals:
        px = cx + r * dx
        py = cy + r * dy
        if 0 <= px < w-1 and 0 <= py < h-1:
            # Bi-linear interpolation
            ix, iy = int(px), int(py)
            fx, fy = px - ix, py - iy
            val = (gray[iy, ix] * (1-fx) * (1-fy) +
                   gray[iy, ix+1] * fx * (1-fy) +
                   gray[iy+1, ix] * (1-fx) * fy +
                   gray[iy+1, ix+1] * fx * fy)
            samples.append(val)
        else:
            samples.append(0)
            
    # Sub-pixel edge detection along the 1D sample line
    if len(samples) < 5: return None
    samples = np.array(samples)
    grad = np.abs(np.diff(samples))
    if np.max(grad) < 5: return None # Lower threshold for faint internal arcs
    
    peak_idx = np.argmax(grad)
    # Parabolic fit for sub-pixel peak
    if 0 < peak_idx < len(grad) - 1:
        y1, y2, y3 = grad[peak_idx-1], grad[peak_idx], grad[peak_idx+1]
        offset = 0.5 * (y1 - y3) / (y1 - 2*y2 + y3 + 1e-10)
        sub_idx = peak_idx + offset
    else:
        sub_idx = peak_idx
        
    # Map back to image coordinates
    edge_r = r_vals[0] + (sub_idx / (len(grad)-1)) * (r_vals[-1] - r_vals[0])
    return EdgePoint(cx + edge_r * dx, cy + edge_r * dy, grad[peak_idx], angle_rad)
