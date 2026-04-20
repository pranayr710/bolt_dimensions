from PIL import Image
import os

def find_axis():
    img = Image.open("/home/meghapranay/bolt_dimensions-main/testcase_required.bmp").convert('L')
    w, h = img.size
    pixels = img.load()
    
    centers = []
    # Sample center at various Y levels
    for y in range(400, 1900, 50):
        row_bolt = [x for x in range(500, 1600) if pixels[x, y] < 60]
        if row_bolt:
            center = (min(row_bolt) + max(row_bolt)) / 2.0
            centers.append(center)
            
    if centers:
        avg_center = sum(centers) / len(centers)
        print(f"True Bolt Center Axis: X = {avg_center:.2f}")
    else:
        print("Could not find bolt axis.")

if __name__ == "__main__":
    find_axis()
