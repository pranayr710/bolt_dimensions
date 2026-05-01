import cv2
import numpy as np

base_dir = "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main"
tpl_img = cv2.imread(f"{base_dir}/scripts/output/upload_cropped.png", cv2.IMREAD_UNCHANGED)
test_img = cv2.imread(f"{base_dir}/uploads/testcase_required.bmp")

import sys
sys.path.append(base_dir)
from scripts.pattern_matching_v5 import match_pattern

# We need the warped gray image so we can directly test various correlation strategies.
# Let's extract the actual images used in compute_edge_alignment

h_tpl, w_tpl = tpl_img.shape[:2]
tpl_gray = cv2.cvtColor(tpl_img[:,:,:3], cv2.COLOR_BGR2GRAY)
tpl_mask = tpl_img[:,:,3]

scn_bgr = test_img
scn_gray = cv2.cvtColor(scn_bgr, cv2.COLOR_BGR2GRAY)

res = match_pattern(tpl_img, test_img, f"{base_dir}/scratch", save_visuals=False)
import json
with open(f"{base_dir}/scratch/testcase_required_result.json", "r") as f:
    best_loc = json.load(f)["geometric"]

M = cv2.getRotationMatrix2D((w_tpl/2, h_tpl/2), best_loc["angle"], 1.0)
M[0,2] += best_loc["tx"]
M[1,2] += best_loc["ty"]

M3 = np.vstack([M, [0, 0, 1]]); Minv = np.linalg.inv(M3)[:2, :]
region_bgr = cv2.warpAffine(scn_bgr, Minv, (w_tpl, h_tpl), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
region_gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)

analysis_mask = tpl_mask

def get_grad_raw(img):
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)

g1 = get_grad_raw(tpl_gray)
g2 = get_grad_raw(region_gray)

# Strategy 1: Numpy CorrCoef on Masked (True Pearson)
v1 = g1[analysis_mask > 0]
v2 = g2[analysis_mask > 0]
cc_pearson = np.corrcoef(v1, v2)[0,1]

# Strategy 2: CCORR_NORMED (cv2) with Normalize (Oldest method)
g1_n = cv2.normalize(g1, None, 0, 1, cv2.NORM_MINMAX)
g2_n = cv2.normalize(g2, None, 0, 1, cv2.NORM_MINMAX)
g1_n[analysis_mask == 0] = 0
g2_n[analysis_mask == 0] = 0
res2 = cv2.matchTemplate(g2_n, g1_n, cv2.TM_CCORR_NORMED)
cc_oldest = cv2.minMaxLoc(res2)[1]

# Strategy 3: Numpy Cosine Similarity on Valid Pixels (Equivalent to CCORR_NORMED but properly masked)
norm1 = np.linalg.norm(v1)
norm2 = np.linalg.norm(v2)
cosine_sim = np.dot(v1, v2) / (norm1 * norm2) if norm1 > 0 and norm2 > 0 else 0

# Strategy 4: Edge Error Ratio (How many edge pixels strongly misalign)
diff = np.abs(v1 - v2)
max_val = np.maximum(v1, v2)
diff_ratio = diff / (max_val + 1e-5)
good_edges = np.sum(diff_ratio < 0.3) / len(v1)

import matplotlib.pyplot as plt
print(f"1. Pearson (true CCOEFF): {cc_pearson}")
print(f"2. Oldest (CCORR cv2): {cc_oldest}")
print(f"3. True Cosine Sim: {cosine_sim}")
print(f"4. Edge Tolerant Ratio (<30% error): {good_edges}")

