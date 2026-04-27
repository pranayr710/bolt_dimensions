# The real problem is now crystal clear:
# The template is a CROP from a DIFFERENT bolt (or the very same image).
# We are comparing the template CROP at its native scale to the WARPED-BACK version
# of the test image. Even if both are "visually identical", a sub-pixel alignment
# difference causes gradient spikes at thread edges to appear at slightly different pixels.
# Pearson correlation is very sensitive to this.
# 
# The CORRECT metric: Normalized Mutual Information or Gradient Orientation Agreement
# because orientation is less sensitive to exact pixel position than magnitude.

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

def gradient_orientation_score(img_a, img_b, mask):
    """Compare gradient DIRECTION (orientation), not magnitude.
    Two structurally identical bolts MUST have the same thread angles,
    regardless of absolute brightness or positioning."""
    def get_angle(img):
        gx = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        angle = cv2.phase(gx, gy, angleInDegrees=True) 
        return angle, mag
    
    a1, m1 = get_angle(img_a)
    a2, m2 = get_angle(img_b)
    
    # Only consider strong edge pixels (above median gradient magnitude)
    m_combined = np.maximum(m1, m2)
    thresh = np.percentile(m_combined[mask > 0], 75)  # top-25% edges only
    strong_mask = (m_combined > thresh) & (mask > 0)
    
    if strong_mask.sum() == 0:
        return 0.0
    
    # Angular difference (accounting for 180-degree symmetry)
    diff = np.abs(a1 - a2)
    diff = np.minimum(diff, 360 - diff)  # wrap around
    diff = np.minimum(diff, 180 - np.abs(diff - 180))  # handle symmetry
    
    # Score: proportion of strong edges with <15 degrees angular error
    score = np.sum(diff[strong_mask] < 15) / strong_mask.sum()
    return float(score)

# test on real data
score_real = gradient_orientation_score(tpl_gray, region_gray, tpl_mask)
print(f"Orientation Score (real vs warped): {score_real:.4f}")

score_self = gradient_orientation_score(tpl_gray, tpl_gray, tpl_mask)
print(f"Orientation Score (self test): {score_self:.4f}")

# test on a bad image
bad = np.random.randint(0, 255, tpl_gray.shape, dtype=np.uint8)
score_bad = gradient_orientation_score(tpl_gray, bad, tpl_mask)
print(f"Orientation Score (random noise): {score_bad:.4f}")

