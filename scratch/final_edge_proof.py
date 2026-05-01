# sigma=5: 84.1% on a perfect image -- but a blurry/defective bolt gets 74.7%
# That's a 10% separation which is meaningful but not huge.
# sigma=7: 88.7% on perfect, but we need to check what a truly "wrong" part gets
# 
# Let me test sigma=5 against our gated images (the ones that are visually different)

import cv2
import numpy as np
import json

base_dir = "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main"
tpl_img = cv2.imread(f"{base_dir}/scripts/output/upload_cropped.png", cv2.IMREAD_UNCHANGED)

def smoothed_gradient_score(img_a, img_b_path, mask, blur_sigma=5):
    def get_smooth_grad(img, sigma):
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        smooth = cv2.GaussianBlur(mag, (0, 0), sigma)
        return smooth
    
    result_path = img_b_path.replace(".bmp", "_result.json").replace("/uploads/", "/scratch/batch_results/")
    import os
    os.makedirs(f"{base_dir}/scratch/batch_results", exist_ok=True)
    
    img_b = cv2.imread(img_b_path)
    if img_b is None: return -1
    
    # quick alignment
    import sys
    sys.path.insert(0, base_dir)
    from scripts.pattern_matching_v5 import match_pattern
    res = match_pattern(tpl_img, img_b_path, f"{base_dir}/scratch/batch_results", save_visuals=False)
    best_loc = res['geometric']
    
    h_t, w_t = img_a.shape[:2]
    M = cv2.getRotationMatrix2D((w_t/2, h_t/2), best_loc["angle"], 1.0)
    M[0,2] += best_loc["tx"]
    M[1,2] += best_loc["ty"]
    M3 = np.vstack([M, [0, 0, 1]]); Minv = np.linalg.inv(M3)[:2, :]
    region_gray = cv2.cvtColor(cv2.warpAffine(img_b, Minv, (w_t, h_t), flags=cv2.INTER_CUBIC), cv2.COLOR_BGR2GRAY)
    
    g1 = get_smooth_grad(cv2.cvtColor(img_a[:,:,:3], cv2.COLOR_BGR2GRAY), blur_sigma)
    g2 = get_smooth_grad(region_gray, blur_sigma)
    
    m = mask > 0
    v1 = g1[m].astype(np.float64); v2 = g2[m].astype(np.float64)
    c = np.corrcoef(v1, v2)[0, 1]
    return float(np.clip(c, 0, 1)), res['match_score']

tpl_mask = tpl_img[:,:,3]
import glob
for f in sorted(glob.glob(f"{base_dir}/uploads/*.bmp")):
    bname = f.split("/")[-1]
    s, old_s = smoothed_gradient_score(tpl_img, f, tpl_mask, 5)
    print(f"{bname:<45}: old={old_s:5.1f}%  new_edge={s:.4f} ({s*100:5.1f}%)")

