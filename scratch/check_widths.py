import cv2
import numpy as np

img = cv2.imread("scripts/output/upload_cropped.png", cv2.IMREAD_UNCHANGED)
gray = cv2.cvtColor(img[:,:,:3], cv2.COLOR_BGR2GRAY)
h, w = gray.shape

# Threshold to find bolt
_, thresh = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)

widths = []
for y in range(h):
    nz = np.nonzero(thresh[y])[0]
    if len(nz) > 0:
        widths.append(max(nz) - min(nz))
    else:
        widths.append(0)

pts = {"P1": 1929, "P2": 1340, "P3": 1116, "P3/4": 1007, "P4": 898, "P5": 777, "P6": 660, "P7": 384}

print(f"CORE (P2+100): {widths[1340+100]} px")
print(f"PILOT (P3/4): {widths[1007]} px")
print(f"SHANK (P5+50): {widths[777+50]} px")
print(f"DIA (P6-20): {widths[660-20]} px")

