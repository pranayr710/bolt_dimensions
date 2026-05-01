import sys
import os

# Add project path
sys.path.append('/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured_24-04/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main')

from engine import MetrologyEngine
from scripts.measurement_tools import pt_pt

image_path = 'uploads/260418_190749_0000001306_HEAD-A_NG.bmp'
engine = MetrologyEngine(image_path)
engine.analyze()

print(f"--- PT-PT METROLOGY REPORT (IMAGE 1306) ---")

# Pull constructed points from the engine
p_tip = engine.results.get("_raw_pt_tip_center", (0,0)) # Using raw points if available
p_bot = engine.results.get("_raw_pt_bot_center", (0,0))

# Recalculate using PT-PT tool
result = pt_pt(p_tip, p_bot, mode="y_dist")

print(f"Tip Center (PT):    {p_tip}")
print(f"Bottom Center (PT): {p_bot}")
print(f"-------------------------------------------")
print(f"PT-PT Result (Pixel): {result.value:.4f} px")
print(f"PT-PT Calibrated:     {result.value * engine.l_scale:.4f} mm")
print(f"Nominal:              31.500 mm")
print(f"Difference:           {(result.value * engine.l_scale) - 31.5:.6f} mm")
