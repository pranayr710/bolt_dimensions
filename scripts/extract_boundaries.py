import cv2
import numpy as np
import json
import os
import glob

def extract_bolt_boundary(img_path, output_json_dir, output_viz_dir):
    # 1. Load Image
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error loading {img_path}")
        return
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 2. Thresholding
    # Assuming standard industrial light background / dark bolt
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # 3. Clean up noise
    kernel = np.ones((5, 5), np.uint8)
    clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    
    # 4. Find Contours
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        print(f"No contours found for {img_path}")
        return
        
    # Pick the largest contour (the bolt)
    bolt_cnt = max(contours, key=cv2.contourArea)
    
    # 5. Extract Points
    # Contour points are in [N, 1, 2] format (x, y)
    points = []
    for pt in bolt_cnt:
        points.append({"x": int(pt[0][0]), "y": int(pt[0][1])})
        
    # 6. Save JSON
    # Get base name without any extension
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    json_path = os.path.join(output_json_dir, f"{base_name}_boundary.json")
    with open(json_path, 'w') as f:
        json.dump(points, f)
        
    # 7. Visualization
    viz = img.copy()
    cv2.drawContours(viz, [bolt_cnt], -1, (0, 255, 0), 5)
    
    # Add some text info
    cv2.putText(viz, f"Points: {len(points)}", (100, 200), cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 255, 0), 10)
    
    out_viz_path = os.path.join(output_viz_dir, f"{base_name}_boundary_viz.jpg")
    # Resize for storage efficiency (full res is huge)
    small_viz = cv2.resize(viz, (0,0), fx=0.2, fy=0.2)
    cv2.imwrite(out_viz_path, small_viz)
    
    print(f"Processed {base_name}: {len(points)} points. Saved to {json_path}")

if __name__ == "__main__":
    # Target the new outputs folder
    img_dir = "/Users/pradhumnarahatkar/aqc/latest/bolt_dimensions_bkp/20_April_2026/outputs"
    json_dir = os.path.join(img_dir, "json_boundaries")
    viz_dir = os.path.join(img_dir, "viz_boundaries")
    
    if not os.path.exists(json_dir): os.makedirs(json_dir)
    if not os.path.exists(viz_dir): os.makedirs(viz_dir)
    
    # Search for both BMP and PNG (cropped images are often PNG)
    img_files = []
    for ext in ['*.bmp', '*.png']:
        img_files.extend(glob.glob(os.path.join(img_dir, ext)))
        
    print(f"🚀 Found {len(img_files)} images in {img_dir}")
    
    for img_p in sorted(img_files):
        # Handle extension stripping dynamically
        base_name = os.path.basename(img_p)
        for ext in ['.bmp', '.png', '.jpg']:
            base_name = base_name.replace(ext, "")
            
        print(f"Processing: {base_name}...")
        extract_bolt_boundary(img_p, json_dir, viz_dir)
    
    print(f"\n✨ Extraction complete. Results in {img_dir}")
