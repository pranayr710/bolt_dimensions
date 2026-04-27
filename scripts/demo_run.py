import cv2
import os
import sys
import numpy as np

# Path adjustment
sys.path.append(os.path.join(os.path.dirname(__file__)))
from pattern_matching_v5 import match_pattern

"""
Unified Demonstration Run (v15.0)
=================================
1. Generates a 'Golden Template' from a known valid sample.
2. Performs a high-precision Pattern Audit on another sample.
3. Saves the results for visual verification.
"""

# Input/Output Setup
SAMPLE_IMG = "uploads/260418_190749_0000001306_HEAD-A_NG.bmp"
TEST_IMG = "uploads/260418_190753_0000001307_HEAD-A_NG.bmp"
OUT_DIR = "scripts/output/demonstration_run"
os.makedirs(OUT_DIR, exist_ok=True)

print("🚀 Starting Advanced Metrology Demonstration...")

if not os.path.exists(SAMPLE_IMG):
    print(f"❌ Error: Sample image not found at {SAMPLE_IMG}")
    sys.exit(1)

# 1. PROGRAMMATIC TEMPLATE GENERATION
# Emulating the 'crop_ui' behavior
img = cv2.imread(SAMPLE_IMG)
h, w = img.shape[:2]
# Crop the bolt head region (Central-Left)
# Standard Bolt A coordinates from previous turn context
tpl = img[500:1500, 1800:2300]
tpl_path = os.path.join(OUT_DIR, "demo_template.png")
cv2.imwrite(tpl_path, tpl)
print(f"✅ Template Generated: {tpl_path}")

# 2. PATTERN AUDIT RUN
print(f"📐 Running Precision Audit on: {TEST_IMG}")
result = match_pattern(tpl, TEST_IMG, OUT_DIR)

if result:
    print("\n--- AUDIT RESULTS ---")
    print(f"Precision Score: {result['match_score']}%")
    print(f"SSIM (Structure): {result['detail']['ssim']*100:.2f}%")
    print(f"Fidelity (Noise): {result['detail']['fidelity']*100:.2f}%")
    print(f"Gradient Match: {result['detail']['edges']*100:.2f}%")
    print(f"Output saved to: {OUT_DIR}")
else:
    print("❌ Audit Failed.")
