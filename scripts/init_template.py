import cv2
import os

"""
Setup Initial Metrology Template
================================
Crops the bolt head feature from the master BMP to initialize
the Pattern Matching Engine (v5.0).
"""

MASTER_IMG = "uploads/260418_190749_0000001306_HEAD-A_NG.bmp"
OUT_TPL = "scripts/output/upload_cropped.png"

if os.path.exists(MASTER_IMG):
    img = cv2.imread(MASTER_IMG)
    # Standard crop for bolt head A
    # y: 153 to 1754, x: 1929 to 2400 (approx)
    # Using a safe central crop for initialization
    h, w = img.shape[:2]
    # Bolt Head Area (Left side)
    crop = img[500:1500, 1800:2300]
    
    os.makedirs(os.path.dirname(OUT_TPL), exist_ok=True)
    cv2.imwrite(OUT_TPL, crop)
    print(f"✅ Initial Metrology Template Generated: {OUT_TPL}")
else:
    print(f"❌ Master image not found at {MASTER_IMG}")
