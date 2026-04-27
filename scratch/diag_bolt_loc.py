from PIL import Image
import collections

def diag(img_path):
    img = Image.open(img_path).convert('L')
    w, h = img.size
    pix = img.load()
    
    print(f"Image: {img_path} ({w}x{h})")
    
    # 1. Scan a middle row for dark objects
    mid_y = h // 2
    row = [pix[x, mid_y] for x in range(w)]
    
    # Find all dark clusters (potential bolts)
    clusters = []
    in_cluster = False
    start_x = 0
    for x in range(w):
        if row[x] < 100: # Typical bolt threshold
            if not in_cluster:
                start_x = x
                in_cluster = True
        else:
            if in_cluster:
                clusters.append((start_x, x))
                in_cluster = False
    
    print(f"Dark clusters at Y={mid_y}: {clusters}")
    
    # 2. Check the variation of each cluster vertically
    for cx_start, cx_end in clusters:
        cx = (cx_start + cx_end) // 2
        col = [pix[cx, y] for y in range(h)]
        bolt_indices = [i for i, v in enumerate(col) if v < 100]
        if bolt_indices:
            print(f"Cluster at X={cx} spans Y: {min(bolt_indices)} to {max(bolt_indices)} (Length: {max(bolt_indices)-min(bolt_indices)})")

if __name__ == "__main__":
    diag("/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main/validtestcases/testcase_required.bmp")
