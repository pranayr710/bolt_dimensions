from PIL import Image
import os

def profile():
    img = Image.open("/home/meghapranay/bolt_dimensions-main/testcase_required.bmp").convert('L')
    w, h = img.size
    pixels = img.load()
    
    # 1. DIAMETER ZONES
    y_thread = (1929 + 1340) // 2
    y_shank = (898 + 777) // 2
    y_hole = 1007
    y_shoulder = (777 + 660) // 2
    
    def get_width(y):
        row_bolt = [x for x in range(w) if pixels[x, y] < 60]
        if not row_bolt: return 0
        return max(row_bolt) - min(row_bolt)
        
    def get_hole_width(y):
        row = [pixels[x, y] for x in range(w)]
        bolt_x = [i for i, v in enumerate(row) if v < 60]
        if not bolt_x: return 0
        xl, xr = min(bolt_x), max(bolt_x)
        # Search for bright hole inside
        hole_x = [i for i in range(xl+20, xr-20) if row[i] > 150]
        return len(hole_x)
    
    print(f"Y= {y_thread}: Thread Major Width = {get_width(y_thread)} px")
    print(f"Y= {y_shank}: Shank Width        = {get_width(y_shank)} px")
    print(f"Y= {y_hole}: Internal Hole Width = {get_hole_width(y_hole)} px")
    print(f"Y= {y_shoulder}: Shoulder Width      = {get_width(y_shoulder)} px")

if __name__ == "__main__":
    profile()
