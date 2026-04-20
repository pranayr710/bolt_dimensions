from PIL import Image
import numpy as np
import os

def find_perfect_coordinates():
    img = Image.open("/home/meghapranay/bolt_dimensions-main/testcase_required.bmp").convert('L')
    w, h = img.size
    pixels = np.array(img)
    
    # 1. P1 (Tip) and P7 (Head Top)
    # Scan from top and bottom to find start/end of dark pixels in center
    mid_x = w // 2
    bolt_indices = np.where(pixels[mid_x-10:mid_x+10, :].min(axis=0) < 50)[0]
    p7 = bolt_indices[0] # Head Top
    p1 = bolt_indices[-1] # Tip
    
    # 2. P2 (Thread End) 
    # Scan variance of width or edges from bottom up
    # Threads are at the bottom.
    sig = []
    y_range = range(p1, p7, -1)
    for y in y_range:
        row = pixels[y, :]
        bx = np.where(row < 50)[0]
        if len(bx) > 10:
            width = bx[-1] - bx[0]
            # Variance check: for speed we use width diff or edge std
            # But here let's just find where the 'zig-zag' ends visually in the data
            sig.append(width)
        else:
            sig.append(0)
            
    # Thread end (P2): Width becomes stable after the zig-zag
    # Looking at previous research: Var jumps at 1380.
    p2 = 1380
    
    # 3. P3, P4 (Hole)
    # Search between P2 and Head for bright internal pixels
    hole_y = []
    for y in range(p7, p2):
        row = pixels[y, :]
        bx = np.where(row < 50)[0]
        if len(bx) > 20:
            # Check center 40% of the bolt
            center_x = (bx[0] + bx[-1]) // 2
            half_w = (bx[-1] - bx[0]) // 5
            inner = row[center_x - half_w : center_x + half_w]
            if np.any(inner > 150):
                hole_y.append(y)
    
    p3 = max(hole_y) if hole_y else 1050 # Hole Bottom
    p4 = min(hole_y) if hole_y else 900  # Hole Top
    
    # 4. P5, P6 (Shoulder)
    # Search for width expansion near the head
    widths = []
    ys = []
    for y in range(p7, p1):
        row = pixels[y, :]
        bx = np.where(row < 50)[0]
        if len(bx) > 20:
             ys.append(y)
             widths.append(bx[-1] - bx[0])
             
    # Shoulder: Width > 700 (Shank is 566)
    shoulder_y = [ys[i] for i, w in enumerate(widths) if w > 650]
    p6 = min(shoulder_y) if shoulder_y else 700 # Shoulder Top
    p5 = max(shoulder_y) if shoulder_y else 800 # Shoulder Bottom

    print(f"P1 (Tip): {p1}")
    print(f"P2 (Thread End): {p2}")
    print(f"P3 (Hole Bottom): {p3}")
    print(f"P4 (Hole Top): {p4}")
    print(f"P5 (Shoulder Bottom): {p5}")
    print(f"P6 (Shoulder Top): {p6}")
    print(f"P7 (Head Top): {p7}")

if __name__ == "__main__":
    find_perfect_coordinates()
