import cv2
import numpy as np
import json
import os
import sys

# Setup paths
PROJECT_ROOT = "/home/meghapranay/bolt_dimensions-main"
img_path = os.path.join(PROJECT_ROOT, "testcase_required.bmp")
output_dir = os.path.join(PROJECT_ROOT, "scratch")
if not os.path.exists(output_dir): os.makedirs(output_dir)

def analyze_bolt(img_path):
    # 1. Extraction (similar to extract_boundaries.py)
    img = cv2.imread(img_path)
    if img is None: raise Exception(f"Failed to load {img_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    bolt_cnt = max(contours, key=cv2.contourArea)
    
    pts = np.array([[pt[0][0], pt[0][1]] for pt in bolt_cnt])
    min_x, max_x = np.min(pts[:, 0]), np.max(pts[:, 0])
    
    # 2. Section Analysis (similar to final_tuning_v2.py)
    min_x_idx, max_x_idx = np.argmin(pts[:, 0]), np.argmax(pts[:, 0])
    if min_x_idx < max_x_idx:
        h1, h2 = pts[min_x_idx:max_x_idx+1], np.vstack((pts[max_x_idx:], pts[:min_x_idx+1]))
    else:
        h1, h2 = pts[max_x_idx:min_x_idx+1], np.vstack((pts[min_x_idx:], pts[:max_x_idx+1]))
    t_h, b_h = (h1, h2) if np.mean(h1[:, 1]) < np.mean(h2[:, 1]) else (h2, h1)
    
    x_range = np.arange(int(min_x), int(max_x) + 1)
    def interp_h(h):
        s = h[np.argsort(h[:, 0])]
        ux, idx = np.unique(s[:, 0], return_index=True)
        return np.interp(x_range, ux, s[idx, 1])
    yt, yb = interp_h(t_h), interp_h(b_h)
    
    window = 5
    vars_raw = []
    for i in range(len(x_range) - window):
        vars_raw.append((np.std(yt[i:i+window]) + np.std(yb[i:i+window])) / 2)
    vars_raw = np.array(vars_raw)
    
    # Analyze thresholds
    # We want to find the transition points P1-P7
    # Current thresholds: 1.5, 0.3, 0.5, 1.0
    
    results = {
        "x_range": x_range.tolist(),
        "vars_raw": vars_raw.tolist(),
        "min_x": int(min_x),
        "max_x": int(max_x)
    }
    
    # Visualization for manual analysis
    h_px, w_px = 1000, 4000
    canvas = np.ones((h_px, w_px, 3), dtype=np.uint8) * 255
    m_x = lambda x: int(50+(x-min_x)/(max_x-min_x)*(w_px-100))
    m_y = lambda v: int(h_px-100-(v/5.0)*(h_px-200))
    
    for i in range(len(vars_raw)-1):
        cv2.line(canvas, (m_x(x_range[i]), m_y(vars_raw[i])), (m_x(x_range[i+1]), m_y(vars_raw[i+1])), (0,150,0), 2)
        
    # Draw current thresholds
    for val, col in [(0.3, (255,0,0)), (1.5, (0,0,255)), (0.5, (255,0,255)), (1.0, (0,165,255))]:
        ty = m_y(val)
        cv2.line(canvas, (50, ty), (w_px-50, ty), col, 2)

    cv2.imwrite(os.path.join(output_dir, "analysis_signal.jpg"), canvas)
    
    with open(os.path.join(output_dir, "analysis_data.json"), 'w') as f:
        json.dump(results, f)

if __name__ == "__main__":
    analyze_bolt(img_path)
