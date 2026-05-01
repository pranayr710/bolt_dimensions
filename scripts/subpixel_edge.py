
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

def detect_edges_horizontal(gray, y_start, y_end, x_start, x_end, threshold=15, direction=None) -> List[Tuple[float, float]]:
    """
    Sub-pixel Horizontal Edge Detection (Caliper-Style).
    Scans a range of Y scanlines within an X-ROI and finds edge peaks.
    If 'direction' is specified, it only returns the strongest peak of that type:
    - 'left':  Dark-to-Light transition (falling gradient)
    - 'right': Light-to-Dark transition (rising gradient)
    """
    h, w = gray.shape
    y_start, y_end = max(0, int(y_start)), min(h, int(y_end))
    x_start, x_end = max(0, int(x_start)), min(w, int(x_end))
    
    edge_points = []
    kernel = np.array([-1, -8, 0, 8, 1], dtype=np.float32) / 12.0
    
    for y in range(y_start, y_end):
        line = gray[y, x_start:x_end].astype(np.float32)
        if len(line) < 5: continue
        grad = np.convolve(line, kernel, mode='same')
        
        # Lower threshold to 5 for soft shank edges
        threshold = 5
        
        best_peak = None
        max_abs_grad = 0
        
        for i in range(2, len(grad)-2):
            if abs(grad[i]) > threshold:
                # Local extreme (peak) check
                if (grad[i] > grad[i-1] and grad[i] > grad[i+1]) or \
                   (grad[i] < grad[i-1] and grad[i] < grad[i+1]):
                    
                    is_rising = (grad[i] > 0)
                    # Correct mapping: 
                    # Rising (Dark-to-Light) = RIGHT edge of bolt
                    # Falling (Light-to-Dark) = LEFT edge of bolt
                    if direction == "left" and is_rising: continue
                    if direction == "right" and not is_rising: continue
                    
                    y1, y2, y3 = grad[i-1], grad[i], grad[i+1]
                    denom = (y1 - 2*y2 + y3)
                    if abs(denom) > 1e-6:
                        offset = 0.5 * (y1 - y3) / denom
                        # CORRECT: Add x_start to get GLOBAL coordinates
                        precise_x = x_start + i + offset
                        
                        if abs(grad[i]) > max_abs_grad:
                            max_abs_grad = abs(grad[i])
                            best_peak = (precise_x, float(y))
        
        if best_peak:
            # ONLY return the strongest peak in the entire ROI for this scanline
            edge_points.append(best_peak)
            
    return edge_points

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
