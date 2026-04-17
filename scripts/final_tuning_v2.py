import json
import numpy as np
import cv2
import os
import glob
import csv

def final_tuned_analysis_v2(json_path, output_root=None):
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
    
    x_range = np.arange(int(min_x), int(max_x) + 1)
    def interp_h(h):
        s = h[np.argsort(h[:, 0])]
        ux, idx = np.unique(s[:, 0], return_index=True)
        return np.interp(x_range, ux, s[idx, 1])
    yt, yb = interp_h(t_h), interp_h(b_h)
    
    window = 5 
    look_dist = 60 
    
    vars_raw = []
    for i in range(len(x_range) - window):
        vars_raw.append((np.std(yt[i:i+window]) + np.std(yb[i:i+window])) / 2)
    vars_raw = np.array(vars_raw)
    
    p1 = int(x_range[0])
    p2 = p1
    for i in range(int(len(vars_raw)*0.1), len(vars_raw) - look_dist):
        if np.all(vars_raw[i:i+look_dist] < 1.5):
            p2 = int(x_range[i]); break
            
    p3 = p2
    s_idx_p3 = p2 - p1
    for i in range(s_idx_p3, len(vars_raw) - look_dist):
        if np.all(vars_raw[i:i+look_dist] < 0.3):
            p3 = int(x_range[i]); break
            
    p4 = p3
    s_idx_p4 = p3 - p1
    look_dist_p4 = 100
    for i in range(s_idx_p4 + 200, len(vars_raw) - look_dist_p4):
        if np.all(vars_raw[i:i+look_dist_p4] > 0.3):
            p4 = int(x_range[i]); break
            
    if p4 <= p3 or p4 < p3 + 500:
        guess_idx = max_x_idx - int(min_x) - 500
        p4 = int(x_range[guess_idx]) if guess_idx < len(x_range) else p3
        for i in range(len(vars_raw)-1, s_idx_p4+500, -1):
            if i >= len(vars_raw): continue
            if vars_raw[i] > 1.0: p4 = int(x_range[i])
            elif vars_raw[i] < 0.3: p4 = int(x_range[i]); break

    p5_raw = int(x_range[-1])
    p5 = p5_raw
    s_idx_p5 = p4 - int(min_x)
    for i in range(s_idx_p5 + 50, len(vars_raw) - look_dist):
        if np.all(vars_raw[i:i+look_dist] < 0.5):
            p5 = int(x_range[i]); break
            
    p6 = p5_raw
    s_idx_p6 = p5 - int(min_x)
    for i in range(s_idx_p6 + 50, len(vars_raw) - 20):
        if vars_raw[i] > 1.0:
            p6 = int(x_range[i]); break

    p7 = int(x_range[-1])
    major_pts = [p1, p2, p3, p4, p5, p6, p7]

    PIXEL_TO_MM = 0.016264
    thread_len = p2 - p1
    shank_len = p4 - p3
    total_len = p7 - p1
    thread_mm = thread_len * PIXEL_TO_MM
    shank_mm = shank_len * PIXEL_TO_MM
    total_mm = total_len * PIXEL_TO_MM

    if output_root is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_root = os.path.join(os.path.dirname(script_dir), "output_analysis_v3")
    
    if not os.path.exists(output_root):
        os.makedirs(output_root)

    w_px, h_px = 3000, 1000
    canvas_sig = np.ones((h_px, w_px, 3), dtype=np.uint8) * 255
    m_x = lambda x: int(50+(x-min_x)/(max_x-min_x)*(w_px-100)) if max_x != min_x else 50
    m_y = lambda v: int(h_px-100-(v/5.0)*(h_px-200))

    thresh_data = [(1.5, (0, 0, 255), "T2: 1.5"), (1.0, (0, 165, 255), "T6: 1.0"), (0.3, (255, 0, 0), "T3/4: 0.3"), (0.5, (255, 0, 255), "T5: 0.5")]
    for i, (val, col, lbl) in enumerate(thresh_data):
        ty = m_y(val); cv2.line(canvas_sig, (50, ty), (w_px-50, ty), col, 5, cv2.LINE_AA)
        cv2.putText(canvas_sig, lbl, (100 + i*700, ty - 25 if val >= 1.0 else ty + 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, col, 4)

    for i in range(len(vars_raw)-1):
        cv2.line(canvas_sig, (m_x(x_range[i]), m_y(vars_raw[i])), (m_x(x_range[i+1]), m_y(vars_raw[i+1])), (0,180,0), 3)
    
    labels = ["Start", "Thread End", "Shank Start", "Shank End", "Pilot Start", "Tip Start", "End"]
    for i, p in enumerate(major_pts):
        tx = m_x(p); cv2.line(canvas_sig, (tx, 50), (tx, h_px-100), (0,0,0), 3)
        cv2.putText(canvas_sig, f"P{i+1}: {labels[i]} ({p})", (tx+10, 150+(i%3)*180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,0), 3)
    
    cv2.putText(canvas_sig, f"Thread: {thread_mm:.2f} mm", (w_px-650, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,0), 3)
    cv2.putText(canvas_sig, f"Shank: {shank_mm:.2f} mm", (w_px-650, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,0), 3)
    cv2.imwrite(os.path.join(output_root, "tuned_major_signal_v2.jpg"), canvas_sig)

    canvas_dense = np.zeros((3672, 5496, 3), dtype=np.uint8)
    for i in range(len(pts)-1):
        cv2.line(canvas_dense, (int(pts[i][0]), int(pts[i][1])), (int(pts[i+1][0]), int(pts[i+1][1])), (255, 255, 255), 5)
    
    # ------------------- DIMENSION PLOTTING -------------------
    def draw_dim(img, x1, x2, y, label, color):
        # Line
        cv2.line(img, (x1, y), (x2, y), color, 8)
        # End Ticks
        cv2.line(img, (x1, y-40), (x1, y+40), color, 8)
        cv2.line(img, (x2, y-40), (x2, y+40), color, 8)
        # Label
        cv2.putText(img, label, (int((x1+x2)/2)-300, y-60), cv2.FONT_HERSHEY_SIMPLEX, 2.5, color, 8)

    # Thread Length (Lower)
    draw_dim(canvas_dense, p1, p2, 3300, f"Thread: {thread_mm:.2f}mm", (0, 255, 0))
    # Shank Length (Higher)
    draw_dim(canvas_dense, p3, p4, 3550, f"Shank: {shank_mm:.2f}mm", (0, 255, 255))
    # Total Length (Top)
    draw_dim(canvas_dense, p1, p7, 300, f"Total: {total_mm:.2f}mm", (200, 200, 200))
    # -----------------------------------------------------------

    for i, p in enumerate(major_pts):
        cv2.line(canvas_dense, (p, 0), (p, 3672), (0, 100, 255), 4) # Thinner transition markers
        cv2.putText(canvas_dense, f"P{i+1}", (p+10, 1000+(i%3)*500), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 100, 255), 6)
    
    small_dense = cv2.resize(canvas_dense, (0,0), fx=0.2, fy=0.2, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(os.path.join(output_root, "tuned_segmented_bolt_v2.jpg"), small_dense)
    
    return {
        "points": major_pts,
        "thread_length_mm": round(thread_mm, 3),
        "shank_length_mm": round(shank_mm, 3),
        "total_length_mm": round(total_mm, 2)
    }

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(script_dir)
    json_pattern = os.path.join(base_dir, "output_boundaries", "*_boundary.json")
    json_files = glob.glob(json_pattern)
    
    results = []
    print(f"Found {len(json_files)} cases for analysis.")
    for j_path in sorted(json_files):
        case_name = os.path.basename(j_path).replace("_boundary.json", "")
        print(f"Processing {case_name}...")
        case_output = os.path.join(base_dir, "output_analysis_v3", case_name)
        res = final_tuned_analysis_v2(j_path, output_root=case_output)
        res["case_name"] = case_name
        results.append(res)
    
    # Save CSV Summary
    csv_path = os.path.join(base_dir, "output_analysis_v3", "bolt_measurements_summary.csv")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["case_name", "thread_length_mm", "shank_length_mm", "total_length_mm", "points"])
        writer.writeheader()
        for r in results:
            writer.writerow({k: v for k, v in r.items() if k in writer.fieldnames})
    
    print(f"\nBatch analysis complete. Summary saved to: {csv_path}")
