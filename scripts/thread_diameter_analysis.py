import json
import numpy as np
import cv2
import os
import glob
import csv

def analyze_thread_diameters(json_path, output_root=None):
    with open(json_path, 'r') as f:
        points = json.load(f)
    pts = np.array([[p['x'], p['y']] for p in points])
    
    # 1. Profile Extraction
    min_x, max_x = np.min(pts[:, 0]), np.max(pts[:, 0])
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
    
    # 2. Identify P1 and P2 (Thread Region) - Logic from final_tuning_v2
    window = 5
    vars_raw = np.array([(np.std(yt[i:i+window]) + np.std(yb[i:i+window])) / 2 for i in range(len(x_range) - window)])
    p1 = int(x_range[0])
    p2 = p1
    for i in range(int(len(vars_raw)*0.1), len(vars_raw) - 60):
        if np.all(vars_raw[i:i+60] < 1.5): p2 = int(x_range[i]); break
    
    # 3. Extract Thread Data
    mask = (x_range >= p1) & (x_range <= p2)
    x_t, yt_t, yb_t = x_range[mask], yt[mask], yb[mask]
    if len(x_t) < 100: return None
    
    # 4. Major/Minor Envelopes using Rolling Min/Max
    # Pitch is roughly 1-2mm -> 60-120 pixels. Use window of ~80.
    w_size = 80
    def rolling_op(data, op):
        res = np.zeros_like(data)
        for i in range(len(data)):
            low = max(0, i - w_size//2)
            high = min(len(data), i + w_size//2)
            res[i] = op(data[low:high])
        return res

    # Top boundary: Crests are MIN_Y, Roots are MAX_Y
    yt_crests = rolling_op(yt_t, np.min)
    yt_roots = rolling_op(yt_t, np.max)
    # Bottom boundary: Crests are MAX_Y, Roots are MIN_Y
    yb_crests = rolling_op(yb_t, np.max)
    yb_roots = rolling_op(yb_t, np.min)
    
    PIXEL_TO_MM = 0.016264
    major_dia_mm = (yb_crests - yt_crests) * PIXEL_TO_MM
    minor_dia_mm = (yb_roots - yt_roots) * PIXEL_TO_MM
    
    avg_major = np.mean(major_dia_mm)
    avg_minor = np.mean(minor_dia_mm)
    
    # 5. Visualization (Manual Chart)
    if output_root:
        case_name = os.path.basename(json_path).replace("_boundary.json", "")
        w, h = 2000, 1000
        canvas = np.ones((h, w, 3), dtype=np.uint8) * 255
        
        mx = lambda x: int(100 + (x - p1) / (p2 - p1 + 1) * (w - 200))
        my = lambda v: int(h/2 - (v - avg_major) * 500) # Magnified view
        
        # Plot Major and Minor profiles
        for i in range(len(x_t)-1):
            cv2.line(canvas, (mx(x_t[i]), my(major_dia_mm[i])), (mx(x_t[i+1]), my(major_dia_mm[i+1])), (255, 0, 0), 3) # Blue: Major
            cv2.line(canvas, (mx(x_t[i]), my(minor_dia_mm[i])), (mx(x_t[i+1]), my(minor_dia_mm[i+1])), (0, 0, 255), 3) # Red: Minor
            
        cv2.rectangle(canvas, (100, 100), (w-100, h-100), (0,0,0), 3)
        cv2.putText(canvas, f"THREAD DIAMETERS: {case_name}", (100, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,0), 3)
        cv2.putText(canvas, f"Major Avg: {avg_major:.3f} mm", (100, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(canvas, f"Minor Avg: {avg_minor:.3f} mm", (600, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        os.makedirs(output_root, exist_ok=True)
        cv2.imwrite(os.path.join(output_root, "thread_diameter_plot.jpg"), canvas)
        
        # High-res Overlay
        img = cv2.imread(json_path.replace("output_boundaries/", "testcases/").replace("_boundary.json", ".bmp"))
        if img is not None:
             # Draw major/minor segments at start, middle, end
             for idx in [int(len(x_t)*0.2), int(len(x_t)*0.5), int(len(x_t)*0.8)]:
                 xi = int(x_t[idx])
                 # Major
                 cv2.line(img, (xi, int(yt_crests[idx])), (xi, int(yb_crests[idx])), (255, 0, 0), 12)
                 cv2.putText(img, f"Major: {major_dia_mm[idx]:.2f}mm", (xi-300, int(yt_crests[idx])-100), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 0, 0), 10)
                 # Minor
                 cv2.line(img, (xi+50, int(yt_roots[idx])), (xi+50, int(yb_roots[idx])), (0, 0, 255), 12)
                 cv2.putText(img, f"Minor: {minor_dia_mm[idx]:.2f}mm", (xi-300, int(yb_roots[idx])+250), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 10)
             
             cv2.imwrite(os.path.join(output_root, "overlaid_thread_dia.jpg"), cv2.resize(img, (0,0), fx=0.3, fy=0.3))
             
    return {
        "case_name": case_name,
        "major_dia_avg_mm": avg_major,
        "minor_dia_avg_mm": avg_minor,
        "thread_height_mm": (avg_major - avg_minor) / 2
    }

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(script_dir)
    json_pattern = os.path.join(base_dir, "output_boundaries", "*_boundary.json")
    json_files = glob.glob(json_pattern)
    output_base = os.path.join(base_dir, "output_analysis_thread_dia")
    os.makedirs(output_base, exist_ok=True)
    
    summary = []
    print(f"Analyzing Thread Diameters for {len(json_files)} images...")
    for j_path in sorted(json_files):
        print(f"Processing {os.path.basename(j_path)}...")
        res = analyze_thread_diameters(j_path, output_root=os.path.join(output_base, os.path.basename(j_path).replace("_boundary.json", "")))
        if res: summary.append(res)
    
    with open(os.path.join(output_base, "summary.csv"), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=summary[0].keys())
        w.writeheader(); w.writerows(summary)
    print(f"Done. Results in {output_base}")
