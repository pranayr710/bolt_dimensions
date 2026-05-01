import os
import sys
sys.path.append('.')
from engine import MetrologyEngine

image_path = 'uploads/260418_190852_0000001371_HEAD-A_NG.bmp'
e = MetrologyEngine(image_path)
e.analyze()

print("--- CL-LN DIAGNOSTIC ---")
for d in e.qc_details:
    print(f"Metric: {d['metric']:20} | Actual: {d['actual']:8.4f} | Nominal: {d['nominal']:8.4f} | Status: {d['status']}")
        
print(f"\nL-Scale: {e.l_scale:.6f} | W-Scale: {e.w_scale:.6f}")
print(f"FINAL PASSED STATUS: {e.passed}")
