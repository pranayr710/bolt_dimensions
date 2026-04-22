import cv2
import numpy as np

def check_contours(img_path):
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
    
    high_thresh, _ = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    low_thresh = 0.5 * high_thresh
    edges = cv2.Canny(denoised, low_thresh, high_thresh)
    
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)
    edges = cv2.erode(edges, kernel, iterations=1)
    
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    print(f"Total contours found: {len(contours)}")
    
    areas = [cv2.contourArea(c) for c in contours]
    if areas:
        max_area = max(areas)
        max_idx = np.argmax(areas)
        print(f"Max area: {max_area} at index {max_idx}")
        print(f"Points in max area contour: {len(contours[max_idx])}")
        
    # Sort and show top 5
    sorted_indices = np.argsort(areas)[::-1]
    for i in sorted_indices[:5]:
        print(f"Contour {i}: Area {areas[i]}, Points {len(contours[i])}")

if __name__ == "__main__":
    img_path = "/Users/pradhumnarahatkar/aqc/latest/bolt_dimensions_bkp/Trial-18April/3 REVOLUTION/HEAD-A/260418_190756_0000001309_HEAD-A_NG.bmp"
    check_contours(img_path)
