import cv2
import numpy as np

img = cv2.imread("scripts/output/upload_cropped.png", cv2.IMREAD_UNCHANGED)
gray = cv2.cvtColor(img[:,:,:3], cv2.COLOR_BGR2GRAY)
h, w = gray.shape
_, thresh = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)

widths = []
for y in range(h):
    nz = np.nonzero(thresh[y])[0]
    widths.append(max(nz) - min(nz) if len(nz) > 0 else 0)                          

print(f"Max width: {max(widths)} at index {np.argmax(widths)}")
print(f"Width at P6 (660): {widths[660]}")
print(f"Width at P5 (777): {widths[777]}")
print(f"Width at P1 (1929): {widths[1929]}")

