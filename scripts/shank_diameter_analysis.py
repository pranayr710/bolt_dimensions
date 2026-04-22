import json
import numpy as np
import cv2
import os
import glob
import csv

def analyze_shank_diameter_cv2(json_path, output_root=None):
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
    
    # 2. Identify P3 and P4 (Shank Region) - Logic from final_tuning_v2
    window = 5
    vars_raw = np.array([(np.std(yt[i:i+window]) + np.std(yb[i:i+window])) / 2 for i in range(len(x_range) - window)])
    p1 = int(x_range[0])
    p2 = p1
    for i in range(int(len(vars_raw)*0.1), len(vars_raw) - 60):
        if np.all(vars_raw[i:i+60] < 1.5): p2 = int(x_range[i]); break
    p3 = p2
    for i in range(p2 - p1, len(vars_raw) - 60):
        if np.all(vars_raw[i:i+60] < 0.3): p3 = int(x_range[i]); break
    p4 = p3
    for i in range(p3 - p1 + 200, len(vars_raw) - 100):
        if np.all(vars_raw[i:i+100] > 0.3): p4 = int(x_range[i]); break
    if p4 <= p3: p4 = int(x_range[-1])

    # 3. Extract Shank Data
    mask = (x_range >= p3) & (x_range <= p4)
    x_s, yt_s, yb_s = x_range[mask], yt[mask], yb[mask]
    
    PIXEL_TO_MM = 0.016264
    dia_mm = (yb_s - yt_s) * PIXEL_TO_MM
    avg_dia, std_dia = np.mean(dia_mm), np.std(dia_mm)
    max_dia, min_dia = np.max(dia_mm), np.min(dia_mm)
    
    # 4. Visualization (CV2 Canvas)
    if output_root:
        case_name = os.path.basename(json_path).replace("_boundary.json", "")
        w, h = 2000, 1000
        canvas = np.ones((h, w, 3), dtype=np.uint8) * 255
        
        # Scaling for plot
        mx = lambda x: int(100 + (x - p3) / (p4 - p3 + 1) * (w - 200)) if p4 > p3 else 100
        my = lambda v: int(h/2 - (v - avg_dia) * 2000) # Highly magnified scale for diameter
        
        # Draw Average Line
        cv2.line(canvas, (100, h//2), (w-100, h//2), (200, 200, 200), 2)
        cv2.putText(canvas, f"Avg: {avg_dia:.3f} mm", (110, h//2 - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 2)
        
        # Plot Diameter Variation
        for i in range(len(x_s)-1):
            cv2.line(canvas, (mx(x_s[i]), my(dia_mm[i])), (mx(x_s[i+1]), my(dia_mm[i+1])), (0, 0, 255), 3)
            
        # Labels and Borders
        cv2.rectangle(canvas, (100, 100), (w-100, h-100), (0,0,0), 3)
        cv2.putText(canvas, f"SHANK DIAMETER: {case_name}", (100, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,0), 3)
        cv2.putText(canvas, f"Range: {max_dia-min_dia:.4f} mm | StdDev: {std_dia:.4f} mm", (100, h-50), cv2.FONT_HERSHEY_SIMPLEX, 1, (50,50,50), 2)
        
        os.makedirs(output_root, exist_ok=True)
        cv2.imwrite(os.path.join(output_root, "shank_diameter_plot.jpg"), canvas)
        
        # 5. High-Res Overlay with Diameter Callouts
        img = cv2.imread(json_path.replace("output_boundaries/", "testcases/").replace("_boundary.json", ".bmp"))
        if img is not None:
            # Draw Diameter Callouts every 200 pixels
            step = 300
            for i in range(0, len(x_s), step):
                xi, yt_i, yb_i = int(x_s[i]), int(yt_s[i]), int(yb_s[i])
                dia_v = (yb_i - yt_i) * PIXEL_TO_MM
                # Draw vertical diameter line
                cv2.line(img, (xi, yt_i), (xi, yb_i), (0, 255, 0), 10)
                # Draw small end caps
                cv2.line(img, (xi-20, yt_i), (xi+20, yt_i), (0, 255, 0), 10)
                cv2.line(img, (xi-20, yb_i), (xi+20, yb_i), (0, 255, 0), 10)
                # Add label
                cv2.putText(img, f"{dia_v:.2f}mm", (xi - 150, yt_i - 40), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 255, 0), 8)
            
            # Draw region bounds
            cv2.line(img, (int(p3), 0), (int(p3), 3672), (0, 100, 255), 15)
            cv2.line(img, (int(p4), 0), (int(p4), 3672), (0, 100, 255), 15)
            cv2.putText(img, "SHANK REGION (P3-P4)", (int(p3) + 50, 500), cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 100, 255), 12)
            
            cv2.imwrite(os.path.join(output_root, "overlaid_shank_dia.jpg"), cv2.resize(img, (0,0), fx=0.3, fy=0.3))
        
    return {
        "avg_diameter_mm": avg_dia,
        "std_dev_mm": std_dia,
        "max_mm": max_dia,
        "min_mm": min_dia,
        "range_mm": max_dia - min_dia
    }

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(script_dir)
    json_pattern = os.path.join(base_dir, "output_boundaries", "*_boundary.json")
    json_files = glob.glob(json_pattern)
    output_base = os.path.join(base_dir, "output_analysis_shank_dia")
    os.makedirs(output_base, exist_ok=True)
    
    summary = []
    print(f"Analyzing Shank Diameter for {len(json_files)} images...")
    for j_path in sorted(json_files):
        name = os.path.basename(j_path).replace("_boundary.json", "")
        res = analyze_shank_diameter_cv2(j_path, output_root=os.path.join(output_base, name))
        res["case_name"] = name
        summary.append(res)
    
    with open(os.path.join(output_base, "summary.csv"), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=summary[0].keys())
        w.writeheader(); w.writerows(summary)
    print(f"Done. Results in {output_base}")
