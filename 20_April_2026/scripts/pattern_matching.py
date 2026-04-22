"""
Industrial-Grade Robust Pattern Matching Engine
================================================
Multi-layered pipeline for rotation, translation, and scale invariant matching.

Pipeline:
  1. Pre-processing: CLAHE contrast normalization
  2. Multi-Detector Fusion: AKAZE + ORB features combined
  3. Cross-Check Matching: Bidirectional Lowe's ratio test
  4. Coarse-to-Fine RANSAC: Progressive refinement
  5. NCC Verification: Final pixel-level alignment score
  6. Multi-Resolution Fallback: Pyramid matching if primary fails
"""

import cv2
import numpy as np
import os
import glob
import json
import math
from datetime import datetime


# ============================================================
#  CORE: Transformation Decomposition
# ============================================================

def decompose_affine(M):
    """Decompose 2x3 affine into rotation, translation, scale."""
    a, b, tx = M[0]
    c, d, ty = M[1]
    sx = math.sqrt(a**2 + c**2)
    sy = math.sqrt(b**2 + d**2)
    angle_deg = math.degrees(math.atan2(c, a))
    return {
        "rotation_deg": round(angle_deg, 4),
        "translation_x": round(tx, 4),
        "translation_y": round(ty, 4),
        "scale": round((sx + sy) / 2.0, 6)
    }


# ============================================================
#  LAYER 1: Pre-processing
# ============================================================

def preprocess(gray):
    """CLAHE + bilateral denoise for robust feature detection under varying illumination."""
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    denoised = cv2.bilateralFilter(enhanced, d=5, sigmaColor=50, sigmaSpace=50)
    return denoised


# ============================================================
#  LAYER 2: Multi-Detector Feature Extraction
# ============================================================

def extract_features_multi(gray):
    """Fuse AKAZE + ORB detections for maximum coverage."""
    all_kp = []
    all_des = []
    
    # AKAZE: Best for textured regions and edges
    akaze = cv2.AKAZE_create(
        descriptor_type=cv2.AKAZE_DESCRIPTOR_MLDB,
        threshold=0.0005  # Lower threshold = more features
    )
    kp_a, des_a = akaze.detectAndCompute(gray, None)
    if des_a is not None and len(kp_a) > 0:
        all_kp.extend(kp_a)
        all_des.append(des_a)

    # ORB: Fast, good for corners
    orb = cv2.ORB_create(nfeatures=3000, scaleFactor=1.2, nlevels=12)
    kp_o, des_o = orb.detectAndCompute(gray, None)
    if des_o is not None and len(kp_o) > 0:
        all_kp.extend(kp_o)
        all_des.append(des_o)

    if not all_des:
        return [], None
    
    # Merge: Pad ORB descriptors to match AKAZE length if needed
    # Since AKAZE_MLDB and ORB both produce binary descriptors,
    # we unify to the larger descriptor size
    max_len = max(d.shape[1] for d in all_des)
    unified = []
    for d in all_des:
        if d.shape[1] < max_len:
            padded = np.zeros((d.shape[0], max_len), dtype=d.dtype)
            padded[:, :d.shape[1]] = d
            unified.append(padded)
        else:
            unified.append(d)
    
    merged_des = np.vstack(unified)
    return all_kp, merged_des


# ============================================================
#  LAYER 3: Cross-Check Matching with Lowe's Ratio
# ============================================================

def match_features_robust(des1, des2):
    """Bidirectional matching with ratio test for maximum precision."""
    if des1 is None or des2 is None:
        return []
    
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    
    # Forward: des1 -> des2
    fwd = bf.knnMatch(des1, des2, k=2)
    fwd_good = set()
    for pair in fwd:
        if len(pair) == 2:
            m, n = pair
            if m.distance < 0.7 * n.distance:
                fwd_good.add((m.queryIdx, m.trainIdx, m.distance))
    
    # Backward: des2 -> des1 (cross-check)
    bwd = bf.knnMatch(des2, des1, k=2)
    bwd_good = set()
    for pair in bwd:
        if len(pair) == 2:
            m, n = pair
            if m.distance < 0.7 * n.distance:
                bwd_good.add((m.trainIdx, m.queryIdx, m.distance))  # Note: swapped
    
    # Keep only mutual matches
    mutual = []
    for (q, t, d) in fwd_good:
        if (q, t, d) in bwd_good or any(q2 == q and t2 == t for (q2, t2, _) in bwd_good):
            dm = cv2.DMatch(q, t, d)
            mutual.append(dm)
    
    # If mutual is too few, fall back to forward-only
    if len(mutual) < 15 and len(fwd_good) > len(mutual) * 2:
        return [cv2.DMatch(q, t, d) for (q, t, d) in fwd_good]
    
    return mutual


# ============================================================
#  LAYER 4: Coarse-to-Fine RANSAC Estimation
# ============================================================

def estimate_transform_robust(kp1, kp2, matches):
    """
    Two-pass RANSAC:
      Pass 1: Coarse (loose threshold) to get approximate transform
      Pass 2: Fine (tight threshold) on inliers for sub-pixel precision
    """
    if len(matches) < 8:
        return None, None, 0
    
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    
    # Pass 1: Coarse
    M_coarse, inliers_coarse = cv2.estimateAffinePartial2D(
        pts2, pts1, method=cv2.RANSAC, ransacReprojThreshold=8.0, maxIters=5000
    )
    if M_coarse is None:
        return None, None, 0
    
    # Pass 2: Refine with inliers only, tighter threshold
    inlier_mask = inliers_coarse.flatten().astype(bool)
    pts1_inlier = pts1[inlier_mask]
    pts2_inlier = pts2[inlier_mask]
    
    if len(pts1_inlier) < 6:
        return M_coarse, inliers_coarse, int(np.sum(inliers_coarse))
    
    M_fine, inliers_fine = cv2.estimateAffinePartial2D(
        pts2_inlier, pts1_inlier, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=2000
    )
    
    if M_fine is not None:
        num_inliers = int(np.sum(inliers_fine))
        return M_fine, inliers_fine, num_inliers
    
    return M_coarse, inliers_coarse, int(np.sum(inliers_coarse))


# ============================================================
#  LAYER 5: NCC Verification Score
# ============================================================

def verify_alignment_ncc(tpl_gray, src_gray, M):
    """Warp source and compute Normalized Cross-Correlation as final verification."""
    h, w = tpl_gray.shape[:2]
    warped = cv2.warpAffine(src_gray, M, (w, h))
    
    # Compute NCC
    tpl_f = tpl_gray.astype(np.float64)
    warp_f = warped.astype(np.float64)
    
    tpl_mean = np.mean(tpl_f)
    warp_mean = np.mean(warp_f)
    
    num = np.sum((tpl_f - tpl_mean) * (warp_f - warp_mean))
    den = np.sqrt(np.sum((tpl_f - tpl_mean)**2) * np.sum((warp_f - warp_mean)**2))
    
    ncc = num / max(den, 1e-10)
    return round(float(ncc * 100), 2)


# ============================================================
#  LAYER 6: Multi-Resolution Fallback
# ============================================================

def match_multi_resolution(src_gray, tpl_gray, scales=[1.0, 0.5, 0.25]):
    """Try matching at multiple resolutions if full-res fails."""
    for s in scales:
        sg = cv2.resize(src_gray, (0,0), fx=s, fy=s) if s != 1.0 else src_gray
        tg = cv2.resize(tpl_gray, (0,0), fx=s, fy=s) if s != 1.0 else tpl_gray
        
        sp = preprocess(sg)
        tp = preprocess(tg)
        
        kp1, des1 = extract_features_multi(tp)
        kp2, des2 = extract_features_multi(sp)
        
        if des1 is None or des2 is None:
            continue
        
        matches = match_features_robust(des1, des2)
        
        if len(matches) >= 8:
            M, inliers, num_inliers = estimate_transform_robust(kp1, kp2, matches)
            if M is not None:
                # Scale the translation back to original resolution
                if s != 1.0:
                    M[0, 2] /= s
                    M[1, 2] /= s
                return kp1, kp2, des1, des2, matches, M, inliers, num_inliers, s
    
    return None, None, None, None, [], None, None, 0, 1.0


# ============================================================
#  MAIN: Full Pipeline
# ============================================================

def match_with_transform(source_path, template_path, output_dir, source_label=None):
    """
    Full industrial-grade matching pipeline.
    Handles rotation, translation, scale, and illumination changes.
    """
    src_img = cv2.imread(source_path)
    tpl_img = cv2.imread(template_path)
    
    if src_img is None:
        print(f"  ❌ Cannot load source: {source_path}")
        return None
    if tpl_img is None:
        print(f"  ❌ Cannot load template: {template_path}")
        return None

    src_gray = cv2.cvtColor(src_img, cv2.COLOR_BGR2GRAY)
    tpl_gray = cv2.cvtColor(tpl_img, cv2.COLOR_BGR2GRAY)

    # --- Layer 1: Pre-process ---
    src_pp = preprocess(src_gray)
    tpl_pp = preprocess(tpl_gray)

    # --- Layer 2: Extract Features ---
    kp1, des1 = extract_features_multi(tpl_pp)
    kp2, des2 = extract_features_multi(src_pp)
    
    print(f"  Features: Template={len(kp1)}, Source={len(kp2)}")

    # --- Layer 3: Match ---
    matches = match_features_robust(des1, des2)
    print(f"  Robust Matches: {len(matches)}")

    # --- Layer 4: Estimate Transform ---
    M, inliers, num_inliers = estimate_transform_robust(kp1, kp2, matches)
    
    # --- Layer 6: Fallback if primary fails ---
    matched_scale = 1.0
    if M is None or num_inliers < 8:
        print(f"  ⚠️  Primary match insufficient. Trying multi-resolution fallback...")
        kp1, kp2, des1, des2, matches, M, inliers, num_inliers, matched_scale = \
            match_multi_resolution(src_gray, tpl_gray)
        if M is None:
            print(f"  ❌ All matching strategies failed.")
            return None

    # --- Layer 5: NCC Verification ---
    ncc_score = verify_alignment_ncc(tpl_gray, src_gray, M)
    
    # --- Decompose ---
    transform = decompose_affine(M)
    transform["inlier_count"] = num_inliers
    transform["inlier_ratio"] = round(num_inliers / max(len(matches), 1) * 100, 2)
    transform["ncc_verification"] = ncc_score
    transform["match_score"] = round((transform["inlier_ratio"] + ncc_score) / 2, 2)  # Combined score
    transform["matched_at_scale"] = matched_scale
    
    print(f"  ✅ Rotation: {transform['rotation_deg']:.2f}°  |  "
          f"Tx: {transform['translation_x']:.1f}  |  Ty: {transform['translation_y']:.1f}  |  "
          f"Scale: {transform['scale']:.4f}")
    print(f"  📊 Inlier Score: {transform['inlier_ratio']:.1f}%  |  "
          f"NCC Verification: {ncc_score:.1f}%  |  "
          f"Combined Score: {transform['match_score']:.1f}%")

    # --- Visualization ---
    os.makedirs(output_dir, exist_ok=True)
    
    h_tpl, w_tpl = tpl_img.shape[:2]
    warped = cv2.warpAffine(src_img, M, (w_tpl, h_tpl))
    
    # Difference image (highlights misalignment)
    diff = cv2.absdiff(tpl_gray, cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY))
    diff_color = cv2.applyColorMap(diff, cv2.COLORMAP_JET)
    
    scale = 0.35
    tpl_s = cv2.resize(tpl_img, (0,0), fx=scale, fy=scale)
    warp_s = cv2.resize(warped, (0,0), fx=scale, fy=scale)
    diff_s = cv2.resize(diff_color, (0,0), fx=scale, fy=scale)
    
    # Inlier match visualization
    if inliers is not None:
        inlier_matches = [matches[i] for i in range(min(len(matches), len(inliers))) if inliers[i % len(inliers)]]
    else:
        inlier_matches = matches[:50]
    
    match_viz = cv2.drawMatches(tpl_img, kp1, src_img, kp2, inlier_matches[:80],
                                 None, matchColor=(0, 255, 0),
                                 flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    match_s = cv2.resize(match_viz, (0,0), fx=scale*0.6, fy=scale*0.6)
    
    # Canvas
    row1_h = max(tpl_s.shape[0], warp_s.shape[0], diff_s.shape[0])
    row2_h = match_s.shape[0]
    total_h = row1_h + row2_h + 160
    total_w = max(tpl_s.shape[1] + warp_s.shape[1] + diff_s.shape[1] + 80, match_s.shape[1] + 40)
    canvas = np.ones((total_h, total_w, 3), dtype=np.uint8) * 25

    # Row 1
    y = 50
    x = 20
    canvas[y:y+tpl_s.shape[0], x:x+tpl_s.shape[1]] = tpl_s
    cv2.putText(canvas, "TARGET", (x, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    
    x += tpl_s.shape[1] + 20
    canvas[y:y+warp_s.shape[0], x:x+warp_s.shape[1]] = warp_s
    cv2.putText(canvas, "ALIGNED SOURCE", (x, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    
    x += warp_s.shape[1] + 20
    canvas[y:y+diff_s.shape[0], x:x+diff_s.shape[1]] = diff_s
    cv2.putText(canvas, "DIFF MAP", (x, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,200,255), 2)

    # Row 2
    y2 = row1_h + 100
    canvas[y2:y2+match_s.shape[0], 20:20+match_s.shape[1]] = match_s
    cv2.putText(canvas, "INLIER CORRESPONDENCES", (20, y2-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,180), 2)

    # Stats
    sx = total_w - 380
    sy = row1_h + 80
    cv2.putText(canvas, f"SCORE: {transform['match_score']:.1f}%", (sx, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 3)
    cv2.putText(canvas, f"Rot: {transform['rotation_deg']:.2f} deg", (sx, sy+35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
    cv2.putText(canvas, f"Tx: {transform['translation_x']:.1f} px", (sx, sy+60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
    cv2.putText(canvas, f"Ty: {transform['translation_y']:.1f} px", (sx, sy+85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
    cv2.putText(canvas, f"Scale: {transform['scale']:.4f}", (sx, sy+110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
    cv2.putText(canvas, f"NCC: {ncc_score:.1f}%", (sx, sy+135), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)

    label = source_label or os.path.basename(source_path).replace(".bmp","").replace(".png","")
    cv2.imwrite(os.path.join(output_dir, f"{label}_matched.jpg"), canvas)

    with open(os.path.join(output_dir, f"{label}_transform.json"), 'w') as f:
        json.dump({"source": source_path, "template": template_path, "transform": transform}, f, indent=2)

    return transform


def batch_match(source_dir, template_path, output_dir):
    """Batch process all images in a directory."""
    img_files = sorted(glob.glob(os.path.join(source_dir, "*.bmp")))
    img_files += sorted(glob.glob(os.path.join(source_dir, "*.png")))
    
    print(f"{'='*60}")
    print(f" INDUSTRIAL PATTERN MATCHING ENGINE")
    print(f" Template: {os.path.basename(template_path)}")
    print(f" Source Dir: {source_dir}")
    print(f" Pipeline: CLAHE → AKAZE+ORB → CrossCheck → RANSAC → NCC")
    print(f"{'='*60}\n")
    print(f"🚀 Found {len(img_files)} images.\n")
    
    os.makedirs(output_dir, exist_ok=True)
    results = []

    for i, img_path in enumerate(img_files):
        label = os.path.basename(img_path).replace(".bmp","").replace(".png","")
        print(f"[{i+1}/{len(img_files)}] {label}")
        transform = match_with_transform(img_path, template_path, output_dir, source_label=label)
        if transform:
            results.append({"image": label, **transform})
        print()

    print(f"{'='*60}")
    print(f"✨ DONE! {len(results)}/{len(img_files)} matched successfully.")
    print(f"📍 Results: {output_dir}")
    print(f"{'='*60}")
    
    with open(os.path.join(output_dir, "batch_summary.json"), 'w') as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    src_dir = "/Users/pradhumnarahatkar/aqc/latest/bolt_dimensions_bkp/20_April_2026/outputs/synthesized_data/test_images"
    tmpl_path = "/Users/pradhumnarahatkar/aqc/latest/bolt_dimensions_bkp/20_April_2026/outputs/upload_cropped.png"
    out_dir = "/Users/pradhumnarahatkar/aqc/latest/bolt_dimensions_bkp/20_April_2026/outputs/synthesized_data/pm_results"
    
    batch_match(src_dir, tmpl_path, out_dir)
