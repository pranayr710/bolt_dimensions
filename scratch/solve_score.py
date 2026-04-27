import cv2
import numpy as np
import math

base_dir = "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main"
tpl_img = cv2.imread(f"{base_dir}/scripts/output/upload_cropped.png", cv2.IMREAD_UNCHANGED)
test_img = cv2.imread(f"{base_dir}/uploads/testcase_required.bmp")

import sys
sys.path.append(base_dir)
from scripts.pattern_matching_v5 import compute_edge_alignment, compute_ssim, compute_fidelity_metrics, match_pattern

res = match_pattern(tpl_img, f"{base_dir}/uploads/testcase_required.bmp", f"{base_dir}/scratch", save_visuals=False)
print("Result:")
print("SSIM:", res['detail']['ssim']*100)
print("Fidelity:", res['detail']['fidelity']*100)
print("Edges:", res['detail']['edges']*100)
print("Match Score:", res['match_score'])

