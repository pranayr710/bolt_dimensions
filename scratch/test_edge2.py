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
    
    # Template gradient
    g1 = get_grad(gray)
    
    # Warped image (simulating half-pixel shift interpolation)
    M = np.float32([[1, 0, 0.5], [0, 1, 0.5]])
    gray_warped = cv2.warpAffine(gray, M, (gray.shape[1], gray.shape[0]))
    
    # Test 1: Raw gradients
    g2_raw = get_grad(gray_warped)
    cc_raw = np.corrcoef(g1[mask>0], g2_raw[mask>0])[0,1]
    
    # Test 2: Blur both BEFORE gradient
    gray_b = cv2.GaussianBlur(gray, (3,3), 1.0)
    gray_w_b = cv2.GaussianBlur(gray_warped, (3,3), 1.0)
    cc_blur = np.corrcoef(get_grad(gray_b)[mask>0], get_grad(gray_w_b)[mask>0])[0,1]
    
    # Test 3: Standard matchTemplate CCOEFF_NORMED with blur
    g1_b = get_grad(gray_b)
    g2_b = get_grad(gray_w_b)
    g1_b[mask == 0] = 0
    g2_b[mask == 0] = 0
    res = cv2.matchTemplate(g2_b.astype(np.float32), g1_b.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    _, score_mt, _, _ = cv2.minMaxLoc(res)

    print(f"Raw CC (Sub-pixel warp): {cc_raw}")
    print(f"Blur CC (Sub-pixel warp): {cc_blur}")
    print(f"MT Blur (Sub-pixel warp): {score_mt}")

