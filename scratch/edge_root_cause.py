import cv2
import numpy as np
import sys
sys.path.insert(0, "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main")

base_dir = "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main"
tpl_img = cv2.imread(f"{base_dir}/scripts/output/upload_cropped.png", cv2.IMREAD_UNCHANGED)
test_img = cv2.imread(f"{base_dir}/uploads/testcase_required.bmp")
import json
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

# The real issue: cv2.matchTemplate expects TWO images of different sizes (template must be <= scene)
# When template == scene size, it computes one scalar - this is fine
# But the key issue is: it's comparing DIFFERENT ABSOLUTE SCALES of gradients

def get_grad(img):
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)

g1 = get_grad(tpl_gray).flatten()[tpl_mask.flatten() > 0]
g2 = get_grad(region_gray).flatten()[tpl_mask.flatten() > 0]

print("g1 stats - mean:", g1.mean(), "std:", g1.std(), "max:", g1.max())
print("g2 stats - mean:", g2.mean(), "std:", g2.std(), "max:", g2.max())

# The CCOEFF_NORMED/matchTemplate with masked images scores poorly because:
# It normalises the FULL IMAGE including zeros from the mask
# This inflates the zero region's contribution to the norm
# Fix: only use valid pixels

# Correct method: Pearson correlation on ONLY masked pixels
corr = np.corrcoef(g1, g2)[0, 1]
print(f"\nPearson on masked pixels only: {corr:.4f}")

# Even better: rank correlation (insensitive to scale differences)
from scipy.stats import spearmanr
rho, _ = spearmanr(g1, g2)
print(f"Spearman (rank-based, scale-insensitive): {rho:.4f}")

# Perfect match test: correlate template with itself
corr_self = np.corrcoef(g1, g1)[0, 1]
print(f"Self-correlation (should be 1.0): {corr_self:.4f}")

