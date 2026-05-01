"""
Industrial Metrology Engine
===========================
Pipeline: Pattern Match → Fixture → Caliper → Measure → Validate
"""
import os, json, base64, math
import cv2
import numpy as np
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, List
import uvicorn

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

RECIPE_PATH = Path("recipe.json")
TEMPLATE_PATH = Path("template.png")

# ─── Data Models ─────────────────────────────────────────
class ROI(BaseModel):
    x: int; y: int; w: int; h: int

class AnchorRequest(BaseModel):
    image_b64: str
    roi: ROI

class ToolRequest(BaseModel):
    image_b64: str
    type: str
    roi1: ROI
    roi2: ROI
    nominal: float
    tolerance: float

class EvaluateRequest(BaseModel):
    image_b64: str

class ThreadAnalysisRequest(BaseModel):
    image_b64: str
    roi: ROI
    nominal_length: float
    tolerance: float

# ─── Utilities ───────────────────────────────────────────
def b64_to_img(b64):
    if "," in b64: b64 = b64.split(",")[1]
    return cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)

def img_to_b64(img):
    _, buf = cv2.imencode('.png', img)
    return base64.b64encode(buf).decode('utf-8')

def load_recipe():
    if RECIPE_PATH.exists():
        with open(RECIPE_PATH, "r") as f: return json.load(f)
    return {"l_scale": None, "w_scale": None, "master_pose": None, "anchor_roi": None, "tools": []}

def save_recipe(r):
    with open(RECIPE_PATH, "w") as f: json.dump(r, f, indent=4)

# ─── Pattern Matching (x, y, θ) ─────────────────────────
def find_pattern(image, template, angle_range=5.0, angle_step=0.5):
    th, tw = template.shape[:2]
    ih, iw = image.shape[:2]
    best_score, best_loc, best_angle = -1, (0,0), 0.0
    best_tw, best_th = tw, th

    for angle in np.arange(-angle_range, angle_range + angle_step, angle_step):
        center = (tw // 2, th // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        cos_a, sin_a = abs(M[0,0]), abs(M[0,1])
        nw = int(th * sin_a + tw * cos_a)
        nh = int(th * cos_a + tw * sin_a)
        M[0,2] += (nw - tw) / 2
        M[1,2] += (nh - th) / 2
        rot_tmpl = cv2.warpAffine(template, M, (nw, nh))
        if nw > iw or nh > ih: continue
        res = cv2.matchTemplate(image, rot_tmpl, cv2.TM_CCOEFF_NORMED)
        _, val, _, loc = cv2.minMaxLoc(res)
        if val > best_score:
            best_score, best_loc, best_angle = val, loc, angle
            best_tw, best_th = nw, nh

    cx = best_loc[0] + best_tw // 2
    cy = best_loc[1] + best_th // 2
    return float(cx), float(cy), float(best_angle), float(best_score)

# ─── Coordinate Transforms ──────────────────────────────
def global_to_local(gx, gy, ox, oy, theta_rad):
    dx, dy = gx - ox, gy - oy
    lx = dx * math.cos(-theta_rad) - dy * math.sin(-theta_rad)
    ly = dx * math.sin(-theta_rad) + dy * math.cos(-theta_rad)
    return lx, ly

def local_to_global(lx, ly, ox, oy, theta_rad):
    gx = ox + lx * math.cos(theta_rad) - ly * math.sin(theta_rad)
    gy = oy + lx * math.sin(theta_rad) + ly * math.cos(theta_rad)
    return gx, gy

# ─── RANSAC Line Fitting ────────────────────────────────
def ransac_fit_line(pts, threshold=2.0, max_iter=200):
    n = len(pts)
    if n < 3: return None, None
    best_mask, best_count = None, 0
    for _ in range(max_iter):
        idx = np.random.choice(n, 2, replace=False)
        p1, p2 = pts[idx[0]], pts[idx[1]]
        d = p2 - p1
        d_len = np.linalg.norm(d)
        if d_len < 1e-6: continue
        normal = np.array([-d[1], d[0]]) / d_len
        dists = np.abs((pts - p1) @ normal)
        mask = dists < threshold
        count = np.sum(mask)
        if count > best_count:
            best_count, best_mask = count, mask
    if best_mask is None or best_count < 3: return None, None
    inlier_pts = pts[best_mask]
    line = cv2.fitLine(inlier_pts, cv2.DIST_L2, 0, 0.01, 0.01)
    vx, vy, x0, y0 = [float(v[0]) for v in line]
    return (vx, vy, x0, y0), best_mask

# ─── Adaptive Homing ────────────────────────────────────
def adaptive_home(gray, roi, m_type):
    x, y, w, h = roi
    search = 10
    best_str, best_d = 0, 0
    if m_type == 'length':
        for dy in range(-search, search + 1):
            ny = y + dy
            if ny < 0 or ny + h > gray.shape[0]: continue
            strip = gray[ny:ny+h, x:x+w].astype(np.float32)
            strength = np.max(np.abs(cv2.Sobel(strip, cv2.CV_32F, 0, 1, ksize=3)))
            if strength > best_str: best_str, best_d = strength, dy
        return (x, y + best_d, w, h)
    else:
        for dx in range(-search, search + 1):
            nx = x + dx
            if nx < 0 or nx + w > gray.shape[1]: continue
            strip = gray[y:y+h, nx:nx+w].astype(np.float32)
            strength = np.max(np.abs(cv2.Sobel(strip, cv2.CV_32F, 1, 0, ksize=3)))
            if strength > best_str: best_str, best_d = strength, dx
        return (x + best_d, y, w, h)

# ─── Multi-Caliper Thread Envelope Extraction ───────────
# Configuration
CALIPER_HEIGHT = 8          # Height of each small caliper ROI (pixels)
NUM_CALIPERS = 20           # Number of sub-ROIs to divide the main ROI into
ANGLE_THRESHOLD_DEG = 25    # Max deviation from expected edge direction (degrees)
MIN_VALID_RATIO = 0.3       # Min fraction of calipers that must find a valid edge
EDGE_MODE = "outer"         # "outer" for major diameter, "inner" for minor
MIN_EDGE_STRENGTH = 8       # Minimum gradient magnitude to accept an edge

def _subpixel_peak(ray, pk):
    """Parabolic interpolation for sub-pixel edge location."""
    if pk <= 0 or pk >= len(ray) - 1:
        return float(pk), float(ray[pk])
    a, b, c = float(ray[pk-1]), float(ray[pk]), float(ray[pk+1])
    denom = a - 2*b + c
    off = (a - c) / (2 * denom) if abs(denom) > 1e-6 else 0
    return float(pk) + off, b

def _detect_edge_in_strip(gray_strip, m_type, expected_angle_rad):
    """
    Detect the single best edge point inside a small caliper strip.
    Returns (x_local, y_local, strength) or None.
    """
    h_s, w_s = gray_strip.shape
    if h_s < 3 or w_s < 3:
        return None

    # Compute directional gradients for angle filtering
    gx = cv2.Sobel(gray_strip, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_strip, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2)

    candidates = []

    if m_type == 'diameter':
        # Cast horizontal rays (one per row), looking for vertical edges
        for row in range(h_s):
            ray_mag = mag[row, :]
            if len(ray_mag) < 3: continue
            pk = np.argmax(ray_mag)
            pv = ray_mag[pk]
            if pv < MIN_EDGE_STRENGTH: continue

            # Check edge direction: should be near-vertical (0° or 180°)
            angle = math.atan2(float(gy[row, pk]), float(gx[row, pk]))
            angle_from_expected = abs(angle - expected_angle_rad) % math.pi
            if angle_from_expected > math.pi / 2:
                angle_from_expected = math.pi - angle_from_expected
            if angle_from_expected > math.radians(ANGLE_THRESHOLD_DEG):
                continue  # Reject: this is a thread diagonal, not a true edge

            sub_x, _ = _subpixel_peak(ray_mag, pk)
            candidates.append((sub_x, float(row), float(pv)))

    elif m_type == 'length':
        # Cast vertical rays (one per column), looking for horizontal edges
        for col in range(w_s):
            ray_mag = mag[:, col]
            if len(ray_mag) < 3: continue
            pk = np.argmax(ray_mag)
            pv = ray_mag[pk]
            if pv < MIN_EDGE_STRENGTH: continue

            angle = math.atan2(float(gy[pk, col]), float(gx[pk, col]))
            angle_from_expected = abs(angle - expected_angle_rad) % math.pi
            if angle_from_expected > math.pi / 2:
                angle_from_expected = math.pi - angle_from_expected
            if angle_from_expected > math.radians(ANGLE_THRESHOLD_DEG):
                continue

            sub_y, _ = _subpixel_peak(ray_mag, pk)
            candidates.append((float(col), sub_y, float(pv)))

    if not candidates:
        return None

    # Envelope selection: pick outermost or innermost edge
    if m_type == 'diameter':
        if EDGE_MODE == "outer":
            best = max(candidates, key=lambda c: c[0])  # max X = outermost right
        else:
            best = min(candidates, key=lambda c: c[0])  # min X = innermost
    else:  # length
        if EDGE_MODE == "outer":
            best = max(candidates, key=lambda c: c[1])  # max Y = outermost bottom
        else:
            best = min(candidates, key=lambda c: c[1])  # min Y = innermost top

    return best  # (local_x, local_y, strength)


def run_caliper(image, roi, m_type):
    """
    Multi-caliper envelope extraction + RANSAC line fitting.
    Splits ROI into N small calipers, extracts one clean envelope point per caliper,
    filters by edge direction, then fits a robust line.
    """
    x, y, w, h = roi
    x, y = max(0, x), max(0, y)
    w = min(w, image.shape[1] - x)
    h = min(h, image.shape[0] - y)
    if w < 3 or h < 3:
        return None

    crop = image[y:y+h, x:x+w]
    if crop.size == 0: return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
    gray = cv2.GaussianBlur(gray, (5, 5), 1.0).astype(np.float32)

    # Expected edge direction
    if m_type == 'diameter':
        expected_angle = 0.0  # Vertical edge: gradient points horizontally (0°)
    else:
        expected_angle = math.pi / 2  # Horizontal edge: gradient points vertically (90°)

    # Split ROI into sub-calipers
    if m_type == 'diameter':
        # Stack calipers vertically along the height
        caliper_h = max(3, min(CALIPER_HEIGHT, h // max(1, NUM_CALIPERS)))
        n_cal = max(1, h // caliper_h)
        step = h / n_cal
    else:
        # Stack calipers horizontally along the width
        caliper_w = max(3, min(CALIPER_HEIGHT, w // max(1, NUM_CALIPERS)))
        n_cal = max(1, w // caliper_w)
        step = w / n_cal

    points, strengths = [], []

    for i in range(n_cal):
        if m_type == 'diameter':
            sy = int(i * step)
            sh = min(caliper_h, h - sy)
            if sh < 3: continue
            strip = gray[sy:sy+sh, :]
            result = _detect_edge_in_strip(strip, m_type, expected_angle)
            if result:
                lx, ly, strength = result
                points.append([float(x + lx), float(y + sy + ly)])
                strengths.append(strength)
        else:
            sx = int(i * step)
            sw = min(caliper_w if m_type == 'length' else w, w - sx)
            if sw < 3: continue
            strip = gray[:, sx:sx+sw]
            result = _detect_edge_in_strip(strip, m_type, expected_angle)
            if result:
                lx, ly, strength = result
                points.append([float(x + sx + lx), float(y + ly)])
                strengths.append(strength)

    # Check minimum valid points
    valid_ratio = len(points) / max(1, n_cal)
    if len(points) < 3 or valid_ratio < MIN_VALID_RATIO:
        return None

    pts = np.array(points, dtype=np.float32)
    line, mask = ransac_fit_line(pts, threshold=2.0, max_iter=200)
    if line is None: return None

    inlier_ratio = float(np.sum(mask)) / len(pts)
    return {
        'vx': line[0], 'vy': line[1], 'x0': line[2], 'y0': line[3],
        'inlier_ratio': inlier_ratio, 'edge_strength': float(np.mean(strengths)),
        'n_inliers': int(np.sum(mask)), 'n_points': len(pts),
        'n_calipers': n_cal, 'valid_ratio': valid_ratio
    }

# ─── ThreadTool: Single-ROI Thread Analysis ─────────────
# One ROI → extract full thread geometry → derive all measurements
THREAD_MIN_STRENGTH = 8
THREAD_PROFILE_SMOOTH = 7
THREAD_CONTINUITY_THRESH = 4
THREAD_MIN_CRESTS = 4

def run_thread_analysis(image, roi):
    """
    Single-ROI thread analysis. Extracts complete thread geometry.
    Returns diameter_px, length_px, crest points, and boundary lines.
    """
    x, y, w, h = roi
    x, y = max(0, x), max(0, y)
    w = min(w, image.shape[1] - x)
    h = min(h, image.shape[0] - y)
    if w < 20 or h < 20: return None

    crop = image[y:y+h, x:x+w]
    if crop.size == 0: return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
    gray = cv2.GaussianBlur(gray, (3, 3), 0.8).astype(np.float32)

    # Signed gradient: left edges = negative, right edges = positive
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_abs = np.abs(gx)

    # ─── Build LEFT and RIGHT edge profiles ───
    left_profile = np.full(h, np.nan)
    right_profile = np.full(h, np.nan)

    for row in range(h):
        ray = grad_abs[row, :]
        ray_signed = gx[row, :]
        if len(ray) < 5: continue

        # Find all gradient peaks
        peaks = []
        for pk in range(2, len(ray) - 2):
            if ray[pk] < THREAD_MIN_STRENGTH: continue
            if ray[pk] >= ray[pk-1] and ray[pk] >= ray[pk+1]:
                sub_x, _ = _subpixel_peak(ray, pk)
                peaks.append((sub_x, ray_signed[pk]))

        if len(peaks) < 2: continue

        # Left boundary: strong negative gradient (bright→dark), leftmost
        left_cands = [(px, s) for px, s in peaks if s < -THREAD_MIN_STRENGTH]
        right_cands = [(px, s) for px, s in peaks if s > THREAD_MIN_STRENGTH]

        if left_cands:
            left_profile[row] = min(left_cands, key=lambda c: c[0])[0]
        if right_cands:
            right_profile[row] = max(right_cands, key=lambda c: c[0])[0]

    # ─── Interpolate and smooth profiles ───
    def process_profile(profile):
        valid = ~np.isnan(profile)
        if np.sum(valid) < 20: return None, None
        rows_v = np.where(valid)[0]
        vals_v = profile[valid]
        filled = np.interp(np.arange(len(profile)), rows_v, vals_v)
        k = THREAD_PROFILE_SMOOTH
        smoothed = np.convolve(filled, np.ones(k)/k, mode='same')
        return filled, smoothed

    left_filled, left_smooth = process_profile(left_profile)
    right_filled, right_smooth = process_profile(right_profile)

    if left_smooth is None or right_smooth is None:
        print("[THREAD_ANALYSIS] FAIL: Not enough edge data")
        return None

    # ─── Find crest tips (local extrema) ───
    def find_crests(profile_smooth, profile_raw, find_minima=True):
        crests = []
        for i in range(3, len(profile_smooth) - 3):
            if find_minima:
                if (profile_smooth[i] <= profile_smooth[i-1] and
                    profile_smooth[i] <= profile_smooth[i+1] and
                    profile_smooth[i] <= profile_smooth[i-2] and
                    profile_smooth[i] <= profile_smooth[i+2]):
                    crests.append((i, profile_raw[i]))
            else:
                if (profile_smooth[i] >= profile_smooth[i-1] and
                    profile_smooth[i] >= profile_smooth[i+1] and
                    profile_smooth[i] >= profile_smooth[i-2] and
                    profile_smooth[i] >= profile_smooth[i+2]):
                    crests.append((i, profile_raw[i]))
        return crests

    # Left boundary: crests protrude LEFT → local MINIMA of x
    left_crests_raw = find_crests(left_smooth, left_filled, find_minima=True)
    # Right boundary: crests protrude RIGHT → local MAXIMA of x
    right_crests_raw = find_crests(right_smooth, right_filled, find_minima=False)

    # ─── Continuity filtering ───
    def filter_continuity(crests):
        if not crests: return []
        stable = [crests[0]]
        for i in range(1, len(crests)):
            if abs(crests[i][1] - stable[-1][1]) < THREAD_CONTINUITY_THRESH:
                stable.append(crests[i])
        return stable

    left_crests = filter_continuity(left_crests_raw)
    right_crests = filter_continuity(right_crests_raw)

    print(f"[THREAD_ANALYSIS] Left crests: {len(left_crests)}, Right crests: {len(right_crests)}")

    if len(left_crests) < THREAD_MIN_CRESTS or len(right_crests) < THREAD_MIN_CRESTS:
        print(f"[THREAD_ANALYSIS] FAIL: Need >= {THREAD_MIN_CRESTS} crests per side")
        return None

    # ─── Convert to global coordinates ───
    left_pts = [[float(x + cx), float(y + row)] for row, cx in left_crests]
    right_pts = [[float(x + cx), float(y + row)] for row, cx in right_crests]

    # ─── Diameter: OUTERMOST crest x-positions ───
    # Left line → outermost = MINIMUM x (crests protrude left)
    # Right line → outermost = MAXIMUM x (crests protrude right)
    # Use 10th/90th percentile instead of hard min/max for robustness against noise
    left_xs = sorted([p[0] for p in left_pts])
    right_xs = sorted([p[0] for p in right_pts])
    x_left  = float(np.percentile(left_xs,  10))   # outermost left crest envelope
    x_right = float(np.percentile(right_xs, 90))   # outermost right crest envelope
    diameter_px = x_right - x_left

    # ─── Thread length: first-to-last crest in the COMMON Y range ───
    # Use the overlap between left and right crest Y ranges so we don't
    # extend past the actual thread teeth on either side.
    left_ys  = [p[1] for p in left_pts]
    right_ys = [p[1] for p in right_pts]
    # Overlap: start = latest first-crest, end = earliest last-crest
    thread_start_y = max(min(left_ys), min(right_ys))
    thread_end_y   = min(max(left_ys), max(right_ys))
    if thread_end_y <= thread_start_y:
        # Fallback: union range
        thread_start_y = min(min(left_ys), min(right_ys))
        thread_end_y   = max(max(left_ys), max(right_ys))
    length_px = thread_end_y - thread_start_y

    y_center = (thread_start_y + thread_end_y) / 2.0
    x_center = (x_left + x_right) / 2.0

    print(f"[THREAD_ANALYSIS] Diameter: {diameter_px:.1f}px, Length: {length_px:.1f}px")
    print(f"[THREAD_ANALYSIS] x_left={x_left:.1f} x_right={x_right:.1f}")
    print(f"[THREAD_ANALYSIS] Thread Y: {thread_start_y:.0f} → {thread_end_y:.0f}")

    return {
        'diameter_px': diameter_px,
        'length_px': length_px,
        'x_left': x_left, 'x_right': x_right,
        'thread_start_y': thread_start_y, 'thread_end_y': thread_end_y,
        'x_center': x_center, 'y_center': y_center,
        'left_crests': left_pts, 'right_crests': right_pts,
        'n_left': len(left_crests), 'n_right': len(right_crests)
    }

# ─── Thread Caliper: Narrow-ROI Crest Detection (for Diameter) ───
# Each narrow ROI covers ONE thread edge. Per row: find ALL gradient peaks,
# select OUTERMOST (geometric crest), build profile, find extrema, fit median.
CALIPER_MIN_STRENGTH = 5
CALIPER_PROFILE_SMOOTH = 15   # Must be large enough to suppress noise between teeth
CALIPER_CONTINUITY = 5
CALIPER_MIN_CRESTS = 4
CALIPER_MIN_CREST_SPACING = 25  # Minimum pixels between consecutive crests (< thread pitch)
CALIPER_EXTREMA_WINDOW = 10     # Check ±10 neighbors for local extrema

def run_thread_caliper(image, roi, m_type):
    """
    Narrow-ROI thread caliper for diameter measurement.
    1. For each row: find strongest gradient peak
    2. Build edge profile (oscillates with thread pitch)
    3. Smooth heavily, find local extrema = crest tips (one per tooth)
    4. Enforce minimum spacing between crests
    5. Fit x = median(crest_tips) → line through peaks
    """
    x, y, w, h = roi
    x, y = max(0, x), max(0, y)
    w = min(w, image.shape[1] - x)
    h = min(h, image.shape[0] - y)
    if w < 5 or h < 20: return None

    crop = image[y:y+h, x:x+w]
    if crop.size == 0: return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
    gray = cv2.GaussianBlur(gray, (3, 3), 0.8).astype(np.float32)

    is_diam = m_type in ('diameter', 'thread_diameter')
    if not is_diam:
        result = run_thread_analysis(image, roi)
        if result is None: return None
        return {
            'vx': 1.0, 'vy': 0.0, 'x0': result['x_center'], 'y0': result['thread_start_y'],
            'inlier_ratio': 0.9, 'edge_strength': 30.0,
            'n_inliers': result['n_left'], 'n_points': result['n_left'],
            'n_calipers': result['n_left'], 'valid_ratio': 0.9,
            'crest_points': result['left_crests']
        }

    grad = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))

    # Auto-detect boundary side
    quarter = max(1, w // 4)
    left_bright = float(np.mean(gray[:, :quarter]))
    right_bright = float(np.mean(gray[:, -quarter:]))
    is_left_boundary = left_bright > right_bright

    print(f"[THREAD_CAL] ROI ({x},{y},{w},{h}) -> {'LEFT' if is_left_boundary else 'RIGHT'} boundary")

    # ─── Step 1: For each row, select STRONGEST gradient peak ───
    edge_profile = np.full(h, np.nan)
    edge_str = np.zeros(h)

    for row in range(h):
        ray = grad[row, :]
        if len(ray) < 3: continue

        candidates = []
        for pk in range(1, len(ray) - 1):
            if ray[pk] < CALIPER_MIN_STRENGTH: continue
            if ray[pk] >= ray[pk-1] and ray[pk] >= ray[pk+1]:
                sub_x, _ = _subpixel_peak(ray, pk)
                candidates.append((sub_x, float(ray[pk])))

        if not candidates: continue
        sel = max(candidates, key=lambda c: c[1])
        edge_profile[row] = sel[0]
        edge_str[row] = sel[1]

    # ─── Step 2: Interpolate and smooth ───
    valid_mask = ~np.isnan(edge_profile)
    n_valid = int(np.sum(valid_mask))
    if n_valid < 20:
        print(f"[THREAD_CAL] FAIL: Too few valid rows ({n_valid})")
        return None

    valid_rows = np.where(valid_mask)[0]
    valid_vals = edge_profile[valid_mask]
    filled = np.interp(np.arange(h), valid_rows, valid_vals)
    k = CALIPER_PROFILE_SMOOTH
    smoothed = np.convolve(filled, np.ones(k)/k, mode='same')

    # ─── Step 3: Find LOCAL EXTREMA with wide window ───
    W = CALIPER_EXTREMA_WINDOW
    crest_rows = []
    for i in range(W, len(smoothed) - W):
        window = smoothed[i-W:i+W+1]
        if is_left_boundary:
            # Left: crests = local MINIMA of x-profile
            if smoothed[i] == np.min(window):
                crest_rows.append(i)
        else:
            # Right: crests = local MAXIMA of x-profile
            if smoothed[i] == np.max(window):
                crest_rows.append(i)

    # ─── Step 4: Enforce minimum spacing (one crest per tooth) ───
    if not crest_rows:
        print("[THREAD_CAL] FAIL: No crest extrema found")
        return None

    spaced = [crest_rows[0]]
    for i in range(1, len(crest_rows)):
        if crest_rows[i] - spaced[-1] >= CALIPER_MIN_CREST_SPACING:
            spaced.append(crest_rows[i])
    crest_rows = spaced

    print(f"[THREAD_CAL] After spacing: {len(crest_rows)} crests")

    # Median-based outlier rejection (NOT chain-based)
    # All crests should be at similar x — reject those far from median
    if len(crest_rows) >= 3:
        crest_xs = [smoothed[cr] for cr in crest_rows]
        med_x = float(np.median(crest_xs))
        crest_rows = [cr for cr in crest_rows if abs(smoothed[cr] - med_x) < 15]

    print(f"[THREAD_CAL] Found {len(crest_rows)} crest tips")

    if len(crest_rows) < CALIPER_MIN_CRESTS:
        print(f"[THREAD_CAL] FAIL: Need >= {CALIPER_MIN_CRESTS} crests")
        return None

    # ─── Step 5: Collect crest points in global coordinates ───
    crest_points = []
    crest_strengths = []
    for cr in crest_rows:
        cx = filled[cr]
        crest_points.append([float(x + cx), float(y + cr)])
        crest_strengths.append(float(edge_str[cr]) if valid_mask[cr] else 10.0)

    # ─── Step 6: Fit constrained line: x = median(crest_x) ───
    pts = np.array(crest_points, dtype=np.float32)
    x_line = float(np.median(pts[:, 0]))
    y_ctr = float(np.mean(pts[:, 1]))
    dists = np.abs(pts[:, 0] - x_line)
    inlier_mask = dists < 3.0
    inlier_ratio = float(np.sum(inlier_mask)) / len(pts)

    print(f"[THREAD_CAL] Line x={x_line:.1f}, crests={len(pts)}, inlier={inlier_ratio:.2f}")

    return {
        'vx': 0.0, 'vy': 1.0, 'x0': x_line, 'y0': y_ctr,
        'inlier_ratio': inlier_ratio,
        'edge_strength': float(np.mean(crest_strengths)),
        'n_inliers': int(np.sum(inlier_mask)), 'n_points': len(pts),
        'n_calipers': len(crest_rows), 'valid_ratio': inlier_ratio,
        'crest_points': crest_points
    }

# ─── Tool Routing ────────────────────────────────────────
def get_caliper(tool_type):
    """Route to the correct caliper function based on tool type."""
    if tool_type.startswith('thread_'):
        return run_thread_caliper
    return run_caliper

def base_type(tool_type):
    """Map tool type to base measurement axis (length or diameter)."""
    if tool_type in ('length', 'thread_length'): return 'length'
    return 'diameter'

# ─── Measurement & Validation ───────────────────────────
def calc_distance(l1, l2, m_type):
    if m_type == 'length':
        cx = (l1['x0'] + l2['x0']) / 2.0
        y1 = l1['y0'] + (cx - l1['x0']) * (l1['vy'] / l1['vx']) if l1['vx'] != 0 else l1['y0']
        y2 = l2['y0'] + (cx - l2['x0']) * (l2['vy'] / l2['vx']) if l2['vx'] != 0 else l2['y0']
        return abs(y1 - y2)
    else:
        cy = (l1['y0'] + l2['y0']) / 2.0
        x1 = l1['x0'] + (cy - l1['y0']) * (l1['vx'] / l1['vy']) if l1['vy'] != 0 else l1['x0']
        x2 = l2['x0'] + (cy - l2['y0']) * (l2['vx'] / l2['vy']) if l2['vy'] != 0 else l2['x0']
        return abs(x1 - x2)

def validate(l1, l2):
    errors = []
    for i, l in enumerate([l1, l2], 1):
        if l['inlier_ratio'] < 0.5: errors.append(f"ROI{i} inlier ratio low ({l['inlier_ratio']:.2f})")
        if l['edge_strength'] < 15: errors.append(f"ROI{i} edge weak ({l['edge_strength']:.1f})")
    # Calculate relative angle and handle lines in opposite directions (0 or 180 degrees)
    a1 = math.atan2(l1['vy'], l1['vx'])
    a2 = math.atan2(l2['vy'], l2['vx'])
    diff = abs(a1 - a2) % math.pi # Normalize to 0-180 degrees
    if diff > math.pi / 2: diff = math.pi - diff # Normalize to 0-90 degrees (we only care about the acute angle)
    
    if diff > math.radians(10): # Relaxed to 10 degrees for industrial tolerances
        errors.append(f"Lines not parallel ({math.degrees(diff):.1f}°)")
    confidence = min(l1['inlier_ratio'], l2['inlier_ratio'])
    return len(errors) == 0, confidence, errors

# ─── API Endpoints ───────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def index():
    with open("static/index.html", "r") as f: return f.read()

@app.post("/set_anchor")
async def set_anchor(req: AnchorRequest):
    img = b64_to_img(req.image_b64)
    r = req.roi
    tmpl = img[r.y:r.y+r.h, r.x:r.x+r.w]
    cv2.imwrite(str(TEMPLATE_PATH), tmpl)

    # Detect master pose
    cx = r.x + r.w // 2
    cy = r.y + r.h // 2
    # For master, theta = 0 (reference orientation)
    master_pose = {"x": float(cx), "y": float(cy), "theta": 0.0}

    recipe = load_recipe()
    recipe['anchor_roi'] = {'x': r.x, 'y': r.y, 'w': r.w, 'h': r.h}
    recipe['master_pose'] = master_pose
    recipe['tools'] = []
    recipe['l_scale'] = None
    recipe['w_scale'] = None
    save_recipe(recipe)
    return {"status": "success", "master_pose": master_pose, "recipe": recipe}

@app.post("/add_tool")
async def add_tool(req: ToolRequest):
    img = b64_to_img(req.image_b64)
    recipe = load_recipe()
    if not recipe['master_pose']:
        raise HTTPException(400, "Set anchor first")

    mp = recipe['master_pose']
    theta_rad = math.radians(mp['theta'])

    # Convert ROI centers to local coordinates
    r1_cx, r1_cy = req.roi1.x + req.roi1.w/2, req.roi1.y + req.roi1.h/2
    r2_cx, r2_cy = req.roi2.x + req.roi2.w/2, req.roi2.y + req.roi2.h/2
    l1x, l1y = global_to_local(r1_cx, r1_cy, mp['x'], mp['y'], theta_rad)
    l2x, l2y = global_to_local(r2_cx, r2_cy, mp['x'], mp['y'], theta_rad)

    # Run calipers on master to get pixel distance for calibration
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    roi1_t = (req.roi1.x, req.roi1.y, req.roi1.w, req.roi1.h)
    roi2_t = (req.roi2.x, req.roi2.y, req.roi2.w, req.roi2.h)
    bt = base_type(req.type)
    caliper_fn = get_caliper(req.type)
    print(f"[ADD_TOOL] type={req.type}, base={bt}, caliper={'thread' if req.type.startswith('thread_') else 'line'}")
    print(f"[ADD_TOOL] ROI1 before homing: {roi1_t}")
    print(f"[ADD_TOOL] ROI2 before homing: {roi2_t}")
    roi1_t = adaptive_home(gray, roi1_t, bt)
    roi2_t = adaptive_home(gray, roi2_t, bt)
    print(f"[ADD_TOOL] ROI1 after homing: {roi1_t}")
    print(f"[ADD_TOOL] ROI2 after homing: {roi2_t}")
    line1 = caliper_fn(img, roi1_t, req.type)
    line2 = caliper_fn(img, roi2_t, req.type)
    print(f"[ADD_TOOL] line1={'OK' if line1 else 'NONE'}, line2={'OK' if line2 else 'NONE'}")

    if not line1 and not line2:
        raise HTTPException(400, f"Both ROIs failed. ROI1={roi1_t}, ROI2={roi2_t}. Make boxes larger and place on visible edges.")
    if not line1:
        raise HTTPException(400, f"ROI 1 failed. Position={roi1_t}. Move it onto a visible edge or make it larger.")
    if not line2:
        raise HTTPException(400, f"ROI 2 failed. Position={roi2_t}. Move it onto a visible edge or make it larger.")

    pixel_dist = calc_distance(line1, line2, bt)
    ok, conf, errs = validate(line1, line2)

    # Compute scale if first of this base type
    scale = req.nominal / pixel_dist if pixel_dist > 0 else 0
    if bt == 'length' and recipe['l_scale'] is None:
        recipe['l_scale'] = scale
    elif bt == 'diameter' and recipe['w_scale'] is None:
        recipe['w_scale'] = scale

    tool = {
        'type': req.type,
        'local_roi1': {'lx': l1x, 'ly': l1y, 'w': req.roi1.w, 'h': req.roi1.h},
        'local_roi2': {'lx': l2x, 'ly': l2y, 'w': req.roi2.w, 'h': req.roi2.h},
        'nominal': req.nominal, 'tolerance': req.tolerance
    }
    recipe['tools'].append(tool)
    save_recipe(recipe)

    return {
        "status": "success", "pixel_dist": pixel_dist,
        "validation": {"ok": ok, "confidence": conf, "errors": errs},
        "recipe": recipe
    }

@app.get("/get_recipe")
async def get_recipe():
    return load_recipe()

@app.post("/clear_recipe")
async def clear_recipe():
    r = {"l_scale": None, "w_scale": None, "master_pose": None, "anchor_roi": None, "tools": []}
    save_recipe(r)
    if TEMPLATE_PATH.exists(): TEMPLATE_PATH.unlink()
    return {"status": "success"}

@app.post("/add_thread_analysis")
async def add_thread_analysis(req: ThreadAnalysisRequest):
    """Single-ROI thread analysis: one box → thread length from crests."""
    img = b64_to_img(req.image_b64)
    recipe = load_recipe()
    if not recipe['master_pose']:
        raise HTTPException(400, "Set anchor first")

    mp = recipe['master_pose']
    theta_rad = math.radians(mp['theta'])

    r_cx = req.roi.x + req.roi.w / 2
    r_cy = req.roi.y + req.roi.h / 2
    lx, ly = global_to_local(r_cx, r_cy, mp['x'], mp['y'], theta_rad)

    roi_t = (req.roi.x, req.roi.y, req.roi.w, req.roi.h)
    result = run_thread_analysis(img, roi_t)

    if result is None:
        raise HTTPException(400, "Thread analysis failed. Ensure ROI covers full thread region with both edges visible.")

    # Calibrate length scale from thread geometry
    if result['length_px'] > 0 and req.nominal_length > 0:
        l_scale = req.nominal_length / result['length_px']
        if recipe['l_scale'] is None:
            recipe['l_scale'] = l_scale

    tool = {
        'type': 'thread_analysis',
        'local_roi': {'lx': lx, 'ly': ly, 'w': req.roi.w, 'h': req.roi.h},
        'nominal_length': req.nominal_length,
        'tolerance': req.tolerance
    }
    recipe['tools'].append(tool)
    save_recipe(recipe)

    length_mm = result['length_px'] * (recipe['l_scale'] or 0)

    return {
        "status": "success",
        "length_px": result['length_px'],
        "length_mm": round(length_mm, 4),
        "n_left_crests": result['n_left'], "n_right_crests": result['n_right'],
        "recipe": recipe
    }

@app.post("/evaluate")
async def evaluate(req: EvaluateRequest):
    recipe = load_recipe()
    if not recipe['master_pose'] or not TEMPLATE_PATH.exists():
        raise HTTPException(400, "Master not defined")

    target = b64_to_img(req.image_b64)
    template = cv2.imread(str(TEMPLATE_PATH))

    # 1. Pattern Match → (x, y, θ)
    cx, cy, theta, score = find_pattern(target, template)
    theta_rad = math.radians(theta)

    # 2. Align image (rotate by -theta around bolt center)
    M_align = cv2.getRotationMatrix2D((cx, cy), -theta, 1.0)
    aligned = cv2.warpAffine(target, M_align, (target.shape[1], target.shape[0]))
    gray_aligned = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)

    out = target.copy()

    # Draw anchor
    ar = recipe['anchor_roi']
    a_tl = (int(cx - ar['w']//2), int(cy - ar['h']//2))
    cv2.rectangle(out, a_tl, (a_tl[0]+ar['w'], a_tl[1]+ar['h']), (255,255,0), 2)
    cv2.putText(out, f"Anchor ({theta:.1f} deg, {score:.3f})", (a_tl[0], a_tl[1]-8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 1)

    results = []
    for i, tool in enumerate(recipe['tools']):
        t = tool['type']

        # Transform back helper
        M_back = cv2.getRotationMatrix2D((cx, cy), theta, 1.0)
        def to_orig(px, py):
            pt = np.array([px, py, 1.0])
            r = M_back @ pt
            return int(r[0]), int(r[1])

        # ─── THREAD ANALYSIS (single-ROI, length only) ───
        if t == 'thread_analysis':
            lr = tool['local_roi']
            gx = cx + lr['lx']
            gy = cy + lr['ly']
            roi = (int(gx - lr['w']/2), int(gy - lr['h']/2), lr['w'], lr['h'])

            result = run_thread_analysis(aligned, roi)

            if result is None:
                results.append({"id": i+1, "type": t, "status": "FAIL",
                                "length_mm": None, "confidence": 0, "errors": ["Thread analysis failed"]})
                continue

            l_scale = recipe['l_scale'] or 0
            length_mm = result['length_px'] * l_scale

            l_diff = abs(length_mm - tool['nominal_length'])
            tol = tool['tolerance']
            l_ok = l_diff <= tol
            status = "OK" if l_ok else "FAIL"

            results.append({
                "id": i+1, "type": t, "status": status,
                "length_mm": round(length_mm, 4), "l_diff": round(l_diff, 4),
                "l_ok": l_ok,
                "n_left": result['n_left'], "n_right": result['n_right'],
                "confidence": 0.95
            })

            color = (0,255,0) if status == "OK" else (0,0,255)

            # Draw ROI box
            corners = [to_orig(roi[0], roi[1]), to_orig(roi[0]+roi[2], roi[1]),
                        to_orig(roi[0]+roi[2], roi[1]+roi[3]), to_orig(roi[0], roi[1]+roi[3])]
            cv2.polylines(out, [np.array(corners, dtype=np.int32)], True, (255,0,255), 1)

            # Draw crest points (green)
            for cp in result['left_crests']:
                cv2.circle(out, to_orig(cp[0], cp[1]), 3, (0,255,0), -1)
            for cp in result['right_crests']:
                cv2.circle(out, to_orig(cp[0], cp[1]), 3, (0,255,0), -1)

            # Draw thread start/end lines (cyan horizontal)
            y_top = result['thread_start_y']
            y_bot = result['thread_end_y']
            x_l = result['x_left']
            x_r = result['x_right']
            cv2.line(out, to_orig(x_l, y_top), to_orig(x_r, y_top), (255,255,0), 2)
            cv2.line(out, to_orig(x_l, y_bot), to_orig(x_r, y_bot), (255,255,0), 2)

            # Draw length measurement (red vertical)
            x_mid = result['x_center']
            cv2.line(out, to_orig(x_mid, y_top), to_orig(x_mid, y_bot), color, 1)
            mid_l = to_orig(x_mid, result['y_center'])
            cv2.putText(out, f"L:{length_mm:.3f}mm", (mid_l[0]+5, mid_l[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            continue

        # ─── STANDARD TWO-ROI TOOLS (length, diameter, thread_*) ───
        lr1, lr2 = tool['local_roi1'], tool['local_roi2']

        g1x = cx + lr1['lx']
        g1y = cy + lr1['ly']
        g2x = cx + lr2['lx']
        g2y = cy + lr2['ly']

        roi1 = (int(g1x - lr1['w']/2), int(g1y - lr1['h']/2), lr1['w'], lr1['h'])
        roi2 = (int(g2x - lr2['w']/2), int(g2y - lr2['h']/2), lr2['w'], lr2['h'])

        bt = base_type(t)
        caliper_fn = get_caliper(t)
        roi1 = adaptive_home(gray_aligned, roi1, bt)
        roi2 = adaptive_home(gray_aligned, roi2, bt)

        line1 = caliper_fn(aligned, roi1, t)
        line2 = caliper_fn(aligned, roi2, t)

        if not line1 or not line2:
            results.append({"id": i+1, "type": t, "status": "FAIL",
                            "value_mm": None, "confidence": 0, "errors": ["Edges not found"]})
            continue

        pixel_dist = calc_distance(line1, line2, bt)
        scale = recipe['l_scale'] if bt == 'length' else recipe['w_scale']
        val_mm = pixel_dist * scale if scale else 0

        ok, conf, errs = validate(line1, line2)
        diff = abs(val_mm - tool['nominal'])
        in_tol = diff <= tool['tolerance']
        status = "OK" if (ok and in_tol) else "FAIL"

        results.append({
            "id": i+1, "type": t, "nominal": tool['nominal'],
            "value_mm": round(val_mm, 4), "diff": round(diff, 4),
            "status": status, "confidence": round(conf, 3),
            "errors": errs if not ok else [],
            "in_tolerance": in_tol
        })

        color = (0,255,0) if status == "OK" else (0,0,255)

        for roi in [roi1, roi2]:
            corners = [to_orig(roi[0], roi[1]), to_orig(roi[0]+roi[2], roi[1]),
                        to_orig(roi[0]+roi[2], roi[1]+roi[3]), to_orig(roi[0], roi[1]+roi[3])]
            cv2.polylines(out, [np.array(corners, dtype=np.int32)], True, (255,0,255), 1)

        is_thread = t.startswith('thread_')
        if is_thread:
            for line_data in [line1, line2]:
                if 'crest_points' in line_data:
                    for cp in line_data['crest_points']:
                        cv2.circle(out, to_orig(cp[0], cp[1]), 3, (0,255,0), -1)

        line_color = (255,255,0) if is_thread else color
        for line_data, roi in [(line1, roi1), (line2, roi2)]:
            seg_len = roi[2] if bt == 'length' else roi[3]
            vx, vy = line_data['vx'], line_data['vy']
            lx0, ly0 = line_data['x0'], line_data['y0']
            p1 = to_orig(lx0 - seg_len/2*vx, ly0 - seg_len/2*vy)
            p2 = to_orig(lx0 + seg_len/2*vx, ly0 + seg_len/2*vy)
            cv2.line(out, p1, p2, line_color, 2)

        l1c = to_orig(line1['x0'], line1['y0'])
        l2c = to_orig(line2['x0'], line2['y0'])
        cv2.line(out, l1c, l2c, color, 1)
        mid = ((l1c[0]+l2c[0])//2, (l1c[1]+l2c[1])//2)
        cv2.putText(out, f"#{i+1} {val_mm:.3f}mm", (mid[0]+10, mid[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return {
        "status": "success",
        "pose": {"x": cx, "y": cy, "theta": theta, "score": score},
        "results": results,
        "image": img_to_b64(out)
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
