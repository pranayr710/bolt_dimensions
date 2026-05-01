from PIL import Image
import glob
import os

B_THRESH = 110

def check_centers():
    vdir = "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main/validtestcases"
    for p in sorted(glob.glob(os.path.join(vdir, "*.bmp"))):
        img = Image.open(p).convert('L')
        w, h = img.size
        pix = img.load()
        
        centers = []
        for y in [1929, 1316, 1108, 850, 752, 629, 384]: # P1-P7 approx
            dark_xs = [x for x in range(w) if pix[x, y] < B_THRESH]
            if dark_xs:
                cx = (min(dark_xs) + max(dark_xs)) // 2
                centers.append((y, cx))
        
        print(f"Image: {os.path.basename(p)}")
        print(f"Centers: {centers}")
        if centers:
            avg_cx = sum(c[1] for c in centers) / len(centers)
            print(f"Avg CX: {avg_cx}")
        print("-" * 20)

if __name__ == "__main__":
    check_centers()
