import cv2
import numpy as np
import os
import json
from metrology_engine import MetrologyEngine
from visualizer import MetrologyVisualizer

def shift_image(img, dx, dy):
    h, w = img.shape[:2]
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(128, 128, 128))

def run_tests():
    # Setup
    engine = MetrologyEngine(nominal_l_mm=31.5) # From original engine.py
    # Tools based on original FRAC
    # Shank is around dy=0.4 (midway between P5=0.25 and P2=0.6)
    engine.add_tool({"name": "shank_dia", "dx": 0, "dy": 0.4, "w": 400, "h": 100, "type": "line"})
    # Hole is at dy=0.4032
    engine.add_tool({"name": "pin_hole", "dx": 0, "dy": 0.4032, "w": 250, "h": 250, "type": "circle"})
    
    vis = MetrologyVisualizer()
    
    # Base Image
    base_img_path = "WhatsApp Image 2026-04-18 at 16.20.06.jpeg"
    if not os.path.exists(base_img_path):
        print(f"Error: {base_img_path} not found.")
        return

    print("--- RUNNING BASE INSPECTION ---")
    report_base = engine.run_inspection(base_img_path)
    if report_base["status"] == "FAIL":
        print(f"Base inspection failed: {report_base.get('error')}")
        return

    # Visualization of base
    img_base = cv2.imread(base_img_path)
    res_img_base = vis.render(img_base, report_base["frame"], report_base["results"])
    cv2.imwrite("test_base_report.png", res_img_base)
    
    base_vals = {r["name"]: r["value_mm"] for r in report_base["results"]}
    print(f"Base Values: {base_vals}")

    # 1. TRANSLATION TEST
    print("\n--- RUNNING TRANSLATION TEST (Shift +20, +10) ---")
    img_shifted = shift_image(img_base, 20, 10)
    cv2.imwrite("temp_shifted.png", img_shifted)
    
    report_shifted = engine.run_inspection("temp_shifted.png")
    shifted_vals = {r["name"]: r["value_mm"] for r in report_shifted["results"]}
    print(f"Shifted Values: {shifted_vals}")
    
    res_img_shifted = vis.render(img_shifted, report_shifted["frame"], report_shifted["results"])
    cv2.imwrite("test_shifted_report.png", res_img_shifted)

    # Compare
    for name in base_vals:
        v1 = base_vals[name]
        v2 = shifted_vals.get(name)
        if v1 is not None and v2 is not None:
            diff = abs(v1 - v2)
            print(f"Tool {name}: Diff = {diff:.4f} mm")
            if diff < 0.2: # 200 micron tolerance
                print(f"  Result: PASS")
            else:
                print(f"  Result: FAIL (Too much variation)")
        else:
            print(f"Tool {name}: Detection failed in one of the runs. (Base: {v1}, Shifted: {v2})")

    # 2. STABILITY TEST
    print("\n--- RUNNING STABILITY TEST (5 runs) ---")
    stability_results = []
    for i in range(5):
        rep = engine.run_inspection(base_img_path)
        vals = {r["name"]: r["value_mm"] for r in rep["results"]}
        stability_results.append(vals)
        
    for name in base_vals:
        vals = [r[name] for r in stability_results if r[name] is not None]
        if len(vals) > 0:
            std = np.std(vals)
            print(f"Tool {name}: Std Dev = {std:.6f} mm")
            if std < 1e-6:
                print(f"  Result: PASS (Absolute Stability)")
            else:
                print(f"  Result: OK (Std Dev: {std:.6f})")

if __name__ == "__main__":
    run_tests()
