import cv2
import numpy as np
base_dir = "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main"
tpl_img = cv2.imread(f"{base_dir}/scripts/output/upload_cropped.png", cv2.IMREAD_UNCHANGED)
test_img = cv2.imread(f"{base_dir}/uploads/testcase_required.bmp")

h_tpl, w_tpl = tpl_img.shape[:2]
tpl_gray = cv2.cvtColor(tpl_img[:,:,:3], cv2.COLOR_BGR2GRAY)
tpl_mask = tpl_img[:,:,3]

scn_bgr = test_img
scn_gray = cv2.cvtColor(scn_bgr, cv2.COLOR_BGR2GRAY)

import sys
sys.path.append(base_dir)
from scripts.pattern_matching_v5 import match_pattern
# We already ran it, just load the JSON
import json
with open(f"{base_dir}/scratch/testcase_required_result.json", "r") as f:
    best_loc = json.load(f)["geometric"]

M = cv2.getRotationMatrix2D((w_tpl/2, h_tpl/2), best_loc["angle"], 1.0)
M[0,2] += best_loc["tx"]
M[1,2] += best_loc["ty"]

M3 = np.vstack([M, [0, 0, 1]]); Minv = np.linalg.inv(M3)[:2, :]
region_bgr = cv2.warpAffine(scn_bgr, Minv, (w_tpl, h_tpl), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
region_gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)

def get_grad_raw(img):
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)

g1 = get_grad_raw(tpl_gray)
g2 = get_grad_raw(region_gray)

g1_n = cv2.normalize(g1, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
g2_n = cv2.normalize(g2, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

g1_n[tpl_mask == 0] = 0
g2_n[tpl_mask == 0] = 0
cv2.imwrite(f"{base_dir}/scratch/g1.jpg", g1_n)
cv2.imwrite(f"{base_dir}/scratch/g2.jpg", g2_n)
cv2.imwrite(f"{base_dir}/scratch/matched_region.jpg", region_gray)
cv2.imwrite(f"{base_dir}/scratch/tpl_diff.jpg", cv2.absdiff(tpl_gray, region_gray))

