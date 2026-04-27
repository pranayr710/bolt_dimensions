import sys
sys.path.insert(0, "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main")
from scripts.pattern_matching_v5 import match_pattern
import cv2, os

base_dir = "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main"
tpl = cv2.imread(f"{base_dir}/scripts/output/upload_cropped.png", cv2.IMREAD_UNCHANGED)
out = f"{base_dir}/scratch/verify_out"
os.makedirs(out, exist_ok=True)

for f in [f"{base_dir}/uploads/testcase_required.bmp", f"{base_dir}/uploads/260418_190754_0000001308_HEAD-A_NG.bmp"]:
    r = match_pattern(tpl, f, out, save_visuals=False)
    print(f"{f.split('/')[-1]:<45}: SSIM={r['detail']['ssim']*100:.1f}%  Fidelity={r['detail']['fidelity']*100:.1f}%  Edges={r['detail']['edges']*100:.1f}%  COMPOSITE={r['match_score']:.1f}%")

