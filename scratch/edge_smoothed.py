# Insight: All single-pixel edge methods are failing because the template and 
# warped-back scene differ by sub-pixel amounts, causing thread edge LOCATIONS 
# to differ by 1-2 pixels. 
# The thread structure (pitch, angle) is correct but edges don't overlap exactly.
# FIX: Smooth gradient maps BEFORE comparing (Gaussian blur acts as a spatial tolerance)
# This lets us verify the structural pattern without punishing sub-pixel shifts.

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

def smoothed_gradient_score(img_a, img_b, mask, blur_sigma=3):
    """
    Compute gradient maps, then SMOOTH them. This creates a 'gradient density field' 
    that is tolerant of sub-pixel edge positioning while still detecting structural 
    differences (e.g., missing threads, wrong pitch).
    """
    def get_smooth_grad(img, sigma):
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        # Ensure edges are positive floats, then smooth
        smooth = cv2.GaussianBlur(mag, (0, 0), sigma)
        return smooth
    
    g1 = get_smooth_grad(img_a, blur_sigma)
    g2 = get_smooth_grad(img_b, blur_sigma)
    
    m = mask > 0
    v1 = g1[m].astype(np.float64)
    v2 = g2[m].astype(np.float64)
    
    # Pearson on smoothed grads - now robust to sub-pixel shifts
    if v1.std() < 1e-5 or v2.std() < 1e-5:
        return 1.0 if np.allclose(v1, v2) else 0.0
    
    corr = np.corrcoef(v1, v2)[0, 1]
    return float(np.clip(corr, 0.0, 1.0))

for sigma in [1, 2, 3, 5, 7]:
    s = smoothed_gradient_score(tpl_gray, region_gray, tpl_mask, sigma)
    print(f"Smoothed Gradient Pearson (sigma={sigma}): {s:.4f}")

print()
# Self-test
s_self5 = smoothed_gradient_score(tpl_gray, tpl_gray, tpl_mask, 3)
print(f"Self-test sigma=3: {s_self5:.4f}")

# Bad image test
bad = cv2.GaussianBlur(np.random.randint(0, 255, tpl_gray.shape, dtype=np.uint8), (5,5), 2)
s_bad = smoothed_gradient_score(tpl_gray, bad, tpl_mask, 3)
print(f"Random noise sigma=3: {s_bad:.4f}")

# Slightly wrong test - blur the template to simulate blurry/defective bolt
blurry = cv2.GaussianBlur(region_gray, (9,9), 5)
s_blurry = smoothed_gradient_score(tpl_gray, blurry, tpl_mask, 3)
print(f"Blurry/defective bolt sigma=3: {s_blurry:.4f}")

