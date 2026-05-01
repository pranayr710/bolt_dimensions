from PIL import Image

def find_bolt_in_workspace(img_path):
    img = Image.open(img_path).convert('L')
    w, h = img.size
    pix = img.load()
    
    # Scan at 3 different levels to find the "floating" object
    levels = [500, 1000, 1500]
    all_hits = []
    
    for y in levels:
        row = [pix[x, y] for x in range(w)]
        hits = []
        in_obj = False
        start_x = 0
        for x in range(w):
            if row[x] < 120:
                if not in_obj:
                    start_x = x
                    in_obj = True
            else:
                if in_obj:
                    hits.append((start_x, x))
                    in_obj = False
        all_hits.append(hits)
        print(f"Y={y} Clusters: {hits}")

    # The bolt is the hit that is NOT present in the extreme top/bottom if they are fixtures
    # Actually, fixtures are constant. The bolt width CHANGES.
    
if __name__ == "__main__":
    find_bolt_in_workspace("/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main/validtestcases/testcase_required.bmp")
