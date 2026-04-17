import json
import numpy as np
import cv2
import os

def final_tuned_analysis(json_path):
    with open(json_path, 'r') as f:
        points = json.load(f)
    pts = np.array([[p['x'], p['y']] for p in points])
    min_x, max_x = np.min(pts[:, 0]), np.max(pts[:, 0])
    
    # Analysis Logic
    min_x_idx, max_x_idx = np.argmin(pts[:, 0]), np.argmax(pts[:, 0])
    if min_x_idx < max_x_idx:
        h1, h2 = pts[min_x_idx:max_x_idx+1], np.vstack((pts[max_x_idx:], pts[:min_x_idx+1]))
    else:
        h1, h2 = pts[max_x_idx:min_x_idx+1], np.vstack((pts[min_x_idx:], pts[:max_x_idx+1]))
    t_h, b_h = (h1, h2) if np.mean(h1[:, 1]) < np.mean(h2[:, 1]) else (h2, h1)
    
    x_range = np.arange(min_x, max_x + 1)
    def interp_h(h):
        s = h[np.argsort(h[:, 0])]
        ux, idx = np.unique(s[:, 0], return_index=True)
        return np.interp(x_range, ux, s[idx, 1])
    yt, yb = interp_h(t_h), interp_h(b_h)
    
    # TUNED PARAMETERS
    window = 5 # Decreased from 10 to make transitions sharper
    look_dist = 40 # Decreased from 100 to detect transitions faster
    
    vars_raw = []
    for i in range(len(x_range) - window):
        vars_raw.append((np.std(yt[i:i+window]) + np.std(yb[i:i+window])) / 2)
    vars_raw = np.array(vars_raw)
    
    # State-based discovery
    p1 = int(x_range[0])
    
    # P2: Thread End (Var < 1.5)
    p2 = p1
    for i in range(int(len(vars_raw)*0.1), len(vars_raw) - look_dist):
        if np.all(vars_raw[i:i+look_dist] < 1.5):
            p2 = int(x_range[i]); break
            
    # P3: Shank Start (Var < 0.4)
    p3 = p2
    s_idx_p3 = p2 - p1
    for i in range(s_idx_p3, len(vars_raw) - look_dist):
        if np.all(vars_raw[i:i+look_dist] < 0.4):
            p3 = int(x_range[i]); break
            
    # P4: Shank End (Var > 0.4)
    p4 = p3
    s_idx_p4 = p3 - p1
    for i in range(s_idx_p4 + 100, len(vars_raw) - look_dist):
        if np.mean(vars_raw[i:i+look_dist]) > 0.4:
            p4 = int(x_range[i]); break
            
    p5 = int(x_range[-1])
    major_pts = [p1, p2, p3, p4, p5]

    # Visualizations
    w_px, h_px = 3000, 1000
    canvas_sig = np.ones((h_px, w_px, 3), dtype=np.uint8) * 255
    m_x, m_y = lambda x: int(50+(x-min_x)/(max_x-min_x)*(w_px-100)), lambda v: int(h_px-100-(v/5.0)*(h_px-200))
    for i in range(len(vars_raw)-1):
        cv2.line(canvas_sig, (m_x(x_range[i]), m_y(vars_raw[i])), (m_x(x_range[i+1]), m_y(vars_raw[i+1])), (0,150,0), 2)
    labels = ["Start", "Thread End", "Shank Start", "Shank End", "End"]
    for i, p in enumerate(major_pts):
        tx = m_x(p)
        cv2.line(canvas_sig, (tx, 50), (tx, h_px-100), (0,0,0), 3)
        cv2.putText(canvas_sig, f"P{i+1}: {labels[i]} ({p})", (tx+10, 200+(i%2)*200), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,0), 3)
    cv2.imwrite("/Users/pradhumnarahatkar/aqc/latest/bolt_dimensions/output_boundaries/tuned_major_signal.jpg", canvas_sig)

    canvas_dense = np.zeros((3672, 5496, 3), dtype=np.uint8)
    for i in range(len(pts)-1):
        cv2.line(canvas_dense, (int(pts[i][0]), int(pts[i][1])), (int(pts[i+1][0]), int(pts[i+1][1])), (255, 255, 255), 5)
    for i, p in enumerate(major_pts):
        cv2.line(canvas_dense, (p, 0), (p, 3672), (0, 255, 255), 8)
        cv2.putText(canvas_dense, f"P{i+1}: {labels[i]} ({p})", (p+15, 600+(i%2)*400), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 255), 10)
    small_dense = cv2.resize(canvas_dense, (0,0), fx=0.2, fy=0.2, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite("/Users/pradhumnarahatkar/aqc/latest/bolt_dimensions/output_boundaries/tuned_segmented_bolt.jpg", small_dense)
    
    return major_pts

# Process Case 1
json_p = "/Users/pradhumnarahatkar/aqc/latest/bolt_dimensions/output_boundaries/Pic_2026_03_31_143103_1_boundary.json"
res = final_tuned_analysis(json_p)
print(f"Tuned P-points (window=5): {res}")
