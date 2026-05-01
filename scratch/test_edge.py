import cv2
import numpy as np

def get_grad(img):
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    return mag

base_dir = "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main"
img1 = cv2.imread(f"{base_dir}/scripts/output/upload_cropped.png", cv2.IMREAD_UNCHANGED)

if img1 is not None and img1.shape[2] == 4:
    mask = img1[:,:,3]
    gray = cv2.cvtColor(img1[:,:,:3], cv2.COLOR_BGR2GRAY)
    
    g1 = get_grad(gray)
    
    # simulate some warp blur
    gray2 = cv2.GaussianBlur(gray, (3,3), 0.5)
    g2 = get_grad(gray2)
    
    # Old way
    g1_c = g1.copy()
    g2_c = g2.copy()
    g1_c[mask == 0] = 0
    g2_c[mask == 0] = 0
    res = cv2.matchTemplate(g2_c.astype(np.float32), g1_c.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    _, score_old, _, _ = cv2.minMaxLoc(res)
    
    # New way
    valid_g1 = g1[mask > 0]
    valid_g2 = g2[mask > 0]
    score_new = np.corrcoef(valid_g1, valid_g2)[0,1]
    
    print(f"Old score: {score_old}")
    print(f"New score: {score_new}")

