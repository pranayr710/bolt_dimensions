import sys
import os
import cv2
import numpy as np

# Add project path
sys.path.append('/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured_24-04/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main')

from engine import MetrologyEngine
from scripts.measurement_tools import ln_ln

image_path = 'uploads/260418_190852_0000001370_HEAD-A_NG.bmp'
engine = MetrologyEngine(image_path)
engine.analyze()

print("--- LN-LN METROLOGY DIAGNOSTIC (IMAGE 1370) ---")

# 1. Shank Diameter LN-LN
if hasattr(engine, 'shank_lines'):
    ll, lr, y0, y1 = engine.shank_lines
    result = ln_ln(ll, lr)
    print(f"SHANK LN-LN:")
    print(f"  Line Left:  {ll.a:.4f}x + {ll.b:.4f}y + {ll.c:.4f} = 0")
    print(f"  Line Right: {lr.a:.4f}x + {lr.b:.4f}y + {lr.c:.4f} = 0")
    print(f"  Pixel Dist: {result.value:.4f} px")
    print(f"  Calibrated: {result.value * engine.w_scale:.4f} mm")

# 2. Tip Length LN-LN
# We'll manually pull the lines from the engine for this test
print(f"\nTIP LENGTH LN-LN (Tip Line to Flange Line):")
actual_tip = engine.results["TIP (P7-P6)"]
print(f"  Actual Measured Tip: {actual_tip:.4f} mm")
