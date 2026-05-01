import numpy as np
import cv2
from typing import Optional, Tuple

def get_subpixel_peak_parabola(vals: np.ndarray) -> Optional[float]:
    """3-point parabolic interpolation for sub-pixel peak"""
    if len(vals) < 3: return None
    peak_idx = np.argmax(np.abs(vals))
    if peak_idx == 0 or peak_idx == len(vals) - 1: return float(peak_idx)
    y1, y2, y3 = np.abs(vals[peak_idx-1]), np.abs(vals[peak_idx]), np.abs(vals[peak_idx+1])
    denom = (y1 - 2*y2 + y3)
    if abs(denom) < 1e-10: return float(peak_idx)
    return peak_idx + 0.5 * (y1 - y3) / denom

def detect_edge_subpixel(line_intensity: np.ndarray, threshold: float = 1.0) -> Optional[float]:
    """
    Find strongest sub-pixel edge with high sensitivity.
    Lowered default threshold to 1.0 to pick up subtle edges.
    """
    if len(line_intensity) < 5: return None
    # Use a wider Sobel-like kernel for better signal-to-noise
    grad = np.convolve(line_intensity, np.array([-1, -2, 0, 2, 1])/6.0, mode='same')
    
    # Ignore boundary effects
    grad[:2] = 0
    grad[-2:] = 0
    
    peak_idx = np.argmax(np.abs(grad))
    
    if np.abs(grad[peak_idx]) < threshold: 
        return None
        
    return get_subpixel_peak_parabola(grad)

def sample_intensity_line(img: np.ndarray, center_x: float, center_y: float, angle_rad: float, length: int) -> np.ndarray:
    dx, dy = np.cos(angle_rad), np.sin(angle_rad)
    samples = []
    h, w = img.shape
    
    # Use bilinear interpolation for smooth sub-pixel sampling
    for r in np.linspace(-length/2, length/2, length):
        px, py = center_x + r*dx, center_y + r*dy
        if 0 <= px < w-1 and 0 <= py < h-1:
            ix, iy = int(px), int(py)
            fx, fy = px-ix, py-iy
            v = (img[iy,ix]*(1-fx)*(1-fy) + img[iy,ix+1]*fx*(1-fy) +
                 img[iy+1,ix]*(1-fx)*fy + img[iy+1,ix+1]*fx*fy)
            samples.append(v)
        else:
            samples.append(128.0)
    return np.array(samples)
