import os
import cv2
import json
import glob
from pprint import pprint

# Bring in the scripts
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from engine import MetrologyEngine
from scripts.pattern_matching_v5 import match_pattern

def batch_validate():
    # Use absolute paths based on __file__
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    uploads = glob.glob(os.path.join(base_dir, "uploads", "*.bmp"))
    tpl_path = os.path.join(base_dir, "scripts", "output", "upload_cropped.png")
    out_dir = os.path.join(base_dir, "scripts", "output", "batch_validation")
    os.makedirs(out_dir, exist_ok=True)
    
    if not os.path.exists(tpl_path):
        print(f"No template found at {tpl_path}.")
        return

    tpl_img = cv2.imread(tpl_path, cv2.IMREAD_UNCHANGED)
    
    results = []
    
    print("\n--- MASS VALIDATION REPORT ---")
    print(f"{'IMAGE':<40} | {'GATE STATUS':<15} | {'MATCH %':<10} | {'QC VERDICT':<10}")
    print("-" * 80)
    
    for img_path in sorted(uploads):
        bname = os.path.basename(img_path)
        img = cv2.imread(img_path)
        if img is None: continue
        
        # 1. Pattern Audit
        try:
            pattern_res = match_pattern(tpl_img, img_path, out_dir, save_visuals=False)
            match_score = pattern_res.get('match_score', 0)
        except Exception as e:
            pattern_res = None
            match_score = 0
            
        if match_score < 90.0:
            print(f"{bname:<40} | {'BLOCKED':<15} | {match_score:<10.1f} | {'FAIL':<10}")
            results.append({"image": bname, "status": "BLOCKED", "score": match_score})
            continue
            
        # 2. Metrology Engine
        engine = MetrologyEngine(img_path)
        if engine.analyze():
            mapped_dims = pattern_res.get("mapped_dimensions", []) if pattern_res else None
            engine.generate_report(os.path.join(out_dir, bname.replace('.bmp', '_report.jpg')), mapped_dims)
            verdict = "PASS" if engine.passed else "FAIL"
            print(f"{bname:<40} | {'VERIFIED':<15} | {match_score:<10.1f} | {verdict:<10}")
            results.append({"image": bname, "status": "VERIFIED", "score": match_score, "qc": verdict})
        else:
            print(f"{bname:<40} | {'ENGINE_ERR':<15} | {match_score:<10.1f} | {'FAIL':<10}")

if __name__ == '__main__':
    batch_validate()
