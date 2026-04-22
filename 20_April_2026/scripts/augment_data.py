"""
Synthesized Data Generator (Rotation + Translation only)
=========================================================
Uses the SAME source image as the template (cropped bolt),
applies only rotation and translation — no lighting changes.
White background to simulate real industrial imaging.
"""
import cv2
import numpy as np
import os
import json
import random

def augment_rotate_translate(img, angle, tx, ty):
    """Apply pure rotation + translation. White background, no lighting changes."""
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    
    # Rotation matrix (no scale change)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    
    # Expand canvas so nothing clips
    cos = np.abs(rot_mat[0, 0])
    sin = np.abs(rot_mat[0, 1])
    nW = int(h * sin + w * cos)
    nH = int(h * cos + w * sin)
    rot_mat[0, 2] += (nW / 2) - center[0]
    rot_mat[1, 2] += (nH / 2) - center[1]
    
    # White background (220,220,220 — industrial light gray)
    rotated = cv2.warpAffine(img, rot_mat, (nW, nH),
                              borderMode=cv2.BORDER_CONSTANT,
                              borderValue=(220, 220, 220))
    
    # Translation
    trans_mat = np.float32([[1, 0, tx], [0, 1, ty]])
    result = cv2.warpAffine(rotated, trans_mat, (nW, nH),
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(220, 220, 220))
    return result

def generate(src_dir, out_dir, count=15):
    """Generate test cases from source images — rotation + translation only."""
    import glob
    img_files = sorted(glob.glob(os.path.join(src_dir, "*.bmp")))
    if not img_files:
        print("No BMP images found.")
        return
    
    os.makedirs(out_dir, exist_ok=True)
    manifest = []
    
    print(f"🎨 Generating {count} synthesized images (rotation + translation only)")
    print(f"   Source: {src_dir} ({len(img_files)} images)\n")
    
    for i in range(count):
        src_path = random.choice(img_files)
        img = cv2.imread(src_path)
        
        # Random rotation and translation
        angle = random.uniform(-180, 180)
        tx = random.uniform(-100, 100)
        ty = random.uniform(-100, 100)
        
        augmented = augment_rotate_translate(img, angle, tx, ty)
        
        label = os.path.basename(src_path).replace(".bmp", "")
        out_name = f"{label}_R{int(angle)}_TX{int(tx)}_TY{int(ty)}.png"
        cv2.imwrite(os.path.join(out_dir, out_name), augmented)
        
        manifest.append({
            "filename": out_name,
            "source": os.path.basename(src_path),
            "ground_truth": {
                "rotation_deg": round(angle, 2),
                "translation_x": round(tx, 2),
                "translation_y": round(ty, 2)
            }
        })
        print(f"  [{i+1}/{count}] {out_name}  (R={angle:.1f}°, Tx={tx:.0f}, Ty={ty:.0f})")
    
    with open(os.path.join(out_dir, "ground_truth.json"), 'w') as f:
        json.dump(manifest, f, indent=2)
    
    print(f"\n✅ Done. {len(manifest)} images in: {out_dir}")

if __name__ == "__main__":
    SRC = "/Users/pradhumnarahatkar/aqc/latest/bolt_dimensions_bkp/Trial-18April/3 REVOLUTION/HEAD-A/"
    OUT = "/Users/pradhumnarahatkar/aqc/latest/bolt_dimensions_bkp/20_April_2026/outputs/synthesized_data/test_images"
    generate(SRC, OUT, count=15)
