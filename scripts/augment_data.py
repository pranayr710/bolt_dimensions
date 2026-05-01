import cv2
import numpy as np
import os
import random
import glob

"""
Synthetic Dataset Generator V2.0
================================
Purpose:
  Industrial bolt images are often fixed in perspective. 
  This tool augments the dataset by applying small rotations and translations 
  to existing BMP samples, creating a larger test suite for validation 
  robustness testing.
"""

INPUT_DIR = "uploads"
OUTPUT_DIR = "uploads/augmented"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def augment_image(img, index):
    h, w = img.shape[:2]
    
    # 1. Subtle Rotation (-2 to +2 degrees)
    angle = random.uniform(-2, 2)
    M_rot = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    
    # 2. Translation (-20 to +20 pixels)
    tx = random.uniform(-20, 20)
    ty = random.uniform(-10, 10)
    M_trans = np.float32([[1, 0, tx], [0, 1, ty]])
    
    # Combine (approximate)
    aug_img = cv2.warpAffine(img, M_rot, (w, h), borderValue=(220, 220, 220))
    aug_img = cv2.warpAffine(aug_img, M_trans, (w, h), borderValue=(220, 220, 220))
    
    # 3. Intensity Shifting (simulate lighting variation)
    shift = random.randint(-15, 15)
    aug_img = np.clip(aug_img.astype(np.int16) + shift, 0, 255).astype(np.uint8)
    
    return aug_img

def main():
    images = glob.glob(os.path.join(INPUT_DIR, "*.bmp")) + glob.glob(os.path.join(INPUT_DIR, "*.png"))
    
    if not images:
        print("⚠️ No images found in uploads/ to augment.")
        return

    count_per_image = 5
    print(f"🚀 Generating {len(images) * count_per_image} synthetic variations...")

    for img_p in images:
        name = os.path.basename(img_p).split('.')[0]
        img = cv2.imread(img_p)
        if img is None: continue
        
        for i in range(count_per_image):
            aug = augment_image(img, i)
            out_name = f"{name}_aug_{i}.bmp"
            cv2.imwrite(os.path.join(OUTPUT_DIR, out_name), aug)
            
    print(f"✅ Augmentation complete. Files saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()