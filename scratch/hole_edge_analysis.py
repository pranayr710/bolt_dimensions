from PIL import Image
import os

def hole_edges():
    img = Image.open("/home/meghapranay/bolt_dimensions-main/testcase_required.bmp").convert('L')
    pixels = img.load()
    
    # Hole Center Y = 1007
    y = 1007
    row = [pixels[x, y] for x in range(500, 1600)]
    
    print(f"--- Hole Intensity Profile at Y={y} ---")
    # Finding transitions: 
    # Dark Bolt -> Grey Shadow -> Bright Hole -> Grey Shadow -> Dark Bolt
    # or something similar.
    for i in range(1, len(row) - 1):
        grad = abs(row[i+1] - row[i-1])
        if grad > 20:
            print(f"X={i+500}: Intensity={row[i]} Grad={grad}")

if __name__ == "__main__":
    hole_edges()
