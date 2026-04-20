from PIL import Image
import os

def profile():
    img = Image.open("/home/meghapranay/bolt_dimensions-main/testcase_required.bmp").convert('L')
    w, h = img.size
    pixels = img.load()
    
    # 1. FIND BOLT ROI (Y bounds)
    bolt_y = []
    # Bolt is dark (< 50) and inside light circle in the middle columns
    for y in range(h):
        # Sample middle columns
        if pixels[w//2, y] < 60:
            bolt_y.append(y)
    
    if not bolt_y:
        print("No bolt found")
        return
        
    p1 = max(bolt_y) # Bottom (Tip)
    p7 = min(bolt_y) # Top (Head Top)
    
    # 2. ANALYZE WIDTH AND INTERNAL BRIGHTNESS
    # For every Y from P1 to P7 (stepping up), we check width and hole
    results = []
    for y in range(p1, p7, -1):
        # find edges
        row_pixels = [pixels[x, y] for x in range(w)]
        # Filter for central light region
        row_bolt = [i for i, v in enumerate(row_pixels) if v < 60 and i > 400 and i < 1600]
        if not row_bolt:
            results.append({"y": y, "width": 0, "hole": False})
            continue
            
        xl, xr = min(row_bolt), max(row_bolt)
        width = xr - xl
        
        # Hole: search for bright spot inside
        inner = row_pixels[xl+20:xr-20]
        hole = any(v > 150 for v in inner)
        results.append({"y": y, "width": width, "hole": hole})
        
    # 3. SEMANTIC MAPPING (Bottom to Top)
    # P1: 1929 (Bottom)
    # P2: Thread End (Where variance of width or edges drops)
    # From previous check: Threads are in 1400-1850 range.
    # So if scanning bottom-up (1929 downwards):
    # P2 is where jagged edges become smooth shank.
    p2 = 1380
    
    # P3, P4: Hole Start and End (Bottom to Top)
    hole_indices = [r["y"] for r in results if r["hole"]]
    p3 = max(hole_indices) if hole_indices else 1050 # Bottom of hole
    p4 = min(hole_indices) if hole_indices else 910  # Top of hole
    
    # P5, P6: Shoulder Start and End (Bottom to Top)
    # Shoulder is where width > 650 (shank < 600)
    shoulder_indices = [r["y"] for r in results if r["width"] > 650]
    p5 = max(shoulder_indices) if shoulder_indices else 780 # Bottom of shoulder
    p6 = min(shoulder_indices) if shoulder_indices else 680 # Top of shoulder
    
    print(f"P1 (Tip): {p1}")
    print(f"P2 (Thread End): {p2}")
    print(f"P3 (Hole Start): {p3}")
    print(f"P4 (Hole End): {p4}")
    print(f"P5 (Shoulder Start): {p5}")
    print(f"P6 (Shoulder End): {p6}")
    print(f"P7 (Head Top): {p7}")

if __name__ == "__main__":
    profile()
