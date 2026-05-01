from PIL import Image
import os

def analyze_widths(img_path):
    img = Image.open(img_path).convert('L')
    w, h = img.size
    pix = img.load()
    cx = w // 2
    
    # 1. Detect CX more accurately
    vertical_sums = [sum(pix[x, y] for y in range(h//4, 3*h//4)) for x in range(w)]
    cx = vertical_sums.index(min(vertical_sums))
    
    widths = []
    for y in range(h):
        l, r = cx, cx
        while l > 0 and pix[l, y] < 150: l -= 1
        while r < w-1 and pix[r, y] < 150: r += 1
        widths.append(r - l)
    
    # Print only near the flange region (roughly 1/4 into the image)
    for y in range(200, 1000, 10):
        print(f"Y={y} W={widths[y]}")

if __name__ == "__main__":
    img = "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main/HEAD-A/260418_190756_0000001309_HEAD-A_NG.bmp"
    analyze_widths(img)
