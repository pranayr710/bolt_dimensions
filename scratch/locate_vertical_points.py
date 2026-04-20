import json
import math
import os

PROJECT_ROOT = "/home/meghapranay/bolt_dimensions-main"
json_path = os.path.join(PROJECT_ROOT, "output_boundaries", "testcase_required_vertical_boundary.json")

def get_std(data):
    if not data: return 0
    mu = sum(data) / len(data)
    var = sum((x - mu)**2 for x in data) / len(data)
    return math.sqrt(var)

def locate():
    with open(json_path, 'r') as f:
        pts = json.load(f)
    
    # Organize by Y
    y_map = {}
    for p in pts:
        y = p['y']
        if y not in y_map: y_map[y] = []
        y_map[y].append(p['x'])
        
    y_range = sorted(y_map.keys())
    x_lefts = [min(y_map[y]) for y in y_range]
    x_rights = [max(y_map[y]) for y in y_range]
    
    # Signal: Average width and Variance
    window = 10 
    sig = []
    widths = []
    for i in range(len(y_range) - window):
        v = (get_std(x_lefts[i:i+window]) + get_std(x_rights[i:i+window])) / 2.0
        sig.append(v)
        widths.append(x_rights[i] - x_lefts[i])
        
    # We scan from Tip to Head (Bottom to Top)
    # y_range is sorted top-to-bottom. We reverse it for P-mapping.
    y_rev = y_range[::-1]
    sig_rev = sig[::-1]
    
    p1 = y_rev[0] # Tip
    
    # Thread End (P2): Signal drops < 1.0 (approaching shank)
    p2 = -1
    for i, v in enumerate(sig_rev):
        if i > 100 and v < 1.0:
            p2 = y_rev[i]
            break
            
    # Shank Start (P3): Signal stable < 0.3
    p3 = -1
    if p2 != -1:
        idx2 = y_rev.index(p2)
        for i in range(idx2, len(sig_rev)):
            if sig_rev[i] < 0.3:
                p3 = y_rev[i]
                break
                
    # Shank End (P4): Width increases or variance jumps (Head transition)
    p4 = -1
    p5 = -1
    if p3 != -1:
        idx3 = y_rev.index(p3)
        base_width = widths[len(widths) - idx3 - 1]
        for i in range(idx3 + 100, len(sig_rev)):
            curr_width = x_rights[len(y_rev)-i-1] - x_lefts[len(y_rev)-i-1]
            if curr_width > base_width + 100:
                p4 = y_rev[i]
                p5 = y_rev[i+50] if i+50 < len(y_rev) else p4
                break
                
    p7 = y_range[0] # Head Top
    
    print(f"P1: Start (Tip) = {p1}")
    print(f"P2: Thread End = {p2}")
    print(f"P3: Shank Start = {p3}")
    print(f"P4: Shank End = {p4}")
    print(f"P5: Pilot Start = {p5}")
    print(f"P7: End (Head) = {p7}")

if __name__ == "__main__":
    locate()
