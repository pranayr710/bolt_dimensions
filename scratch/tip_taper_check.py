from PIL import Image
import os

def tip_check():
    img = Image.open("/home/meghapranay/bolt_dimensions-main/testcase_required.bmp").convert('L')
    pixels = img.load()
    
    # Established Scale: 0.033? or 0.0207?
    # Target: 7.15 mm
    
    print("--- Tip Width Analysis (Y=1850 to 1929) ---")
    for y in range(1850, 1930, 5):
        row_bolt = [x for x in range(500, 1600) if pixels[x, y] < 60]
        if row_bolt:
            width = max(row_bolt) - min(row_bolt)
            print(f"Y={y}: Width={width} px ({width * 0.02076:.2f} mm @ 0.02076)")

if __name__ == "__main__":
    tip_check()
