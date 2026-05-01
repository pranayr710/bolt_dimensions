# The issue: Large spiky gradient values (max ~910) dominate. 
# When comparing two DIFFERENT instances of the SAME bolt, most background 
# areas have gradient ≈ 0, but the few thread edges produce HUGE spikes.
# Because these spikes don't perfectly align pixel-for-pixel (even if visually identical),
# the Pearson correlation tanks.
# 
# SOLUTION: Use a binary edge map approach (edges vs non-edges) 
# which is invariant to the exact gradient magnitude.

import cv2
import numpy as np
import json

base_dir = "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main"
tpl_img = cv2.imread(f"{base_dir}/scripts/output/upload_cropped.png", cv2.IMREAD_UNCHANGED)
test_img = cv2.imread(f"{base_dir}/uploads/testcase_required.bmp")

with open(f"{base_dir}/scratch/testcase_required_result.json", "r") as f:
    best_loc = json.load(f)["geometric"]

h_tpl, w_tpl = tpl_img.shape[:2]
tpl_gray = cv2.cvtColor(tpl_img[:,:,:3], cv2.COLOR_BGR2GRAY)
tpl_mask = tpl_img[:,:,3]

M = cv2.getRotationMatrix2D((w_tpl/2, h_tpl/2), best_loc["angle"], 1.0)
M[0,2] += best_loc["tx"]
M[1,2] += best_loc["ty"]
M3 = np.vstack([M, [0, 0, 1]]); Minv = np.linalg.inv(M3)[:2, :]
region_bgr = cv2.warpAffine(test_img, Minv, (w_tpl, h_tpl), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
region_gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)

# Method: Dilated Canny Edge IoU (Intersection Over Union of edge maps)
# Robust to sub-pixel shifts because we dilate slightly
def edge_iou(g1, g2, mask, thresh=50, dil=3):
    e1 = cv2.Canny(g1, thresh, thresh*2)
    e2 = cv2.Canny(g2, thresh, thresh*2)
    kernel = np.ones((dil, dil), np.uint8)
    e1d = cv2.dilate(e1, kernel)
    e2d = cv2.dilate(e2, kernel)
    m = mask > 0
    intersection = np.sum((e1d[m] > 0) & (e2d[m] > 0))
    union = np.sum((e1d[m] > 0) | (e2d[m] > 0))
    iou = intersection / (union + 1e-6)
    return iou

for dil in [1, 2, 3, 5, 7]:
    s = edge_iou(tpl_gray, region_gray, tpl_mask, dil=dil)
    print(f"Canny IoU (dil={dil}px): {s:.4f}")

# Self test
s_self = edge_iou(tpl_gray, tpl_gray, tpl_mask)
print(f"Self-test Canny IoU: {s_self:.4f}")

