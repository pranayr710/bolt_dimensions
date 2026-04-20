from PIL import Image
import json
import os

PROJECT_ROOT = "/home/meghapranay/bolt_dimensions-main"
img_path = os.path.join(PROJECT_ROOT, "testcase_required.bmp")

def analyze():
    img = Image.open(img_path).convert('L')
    width, height = img.size
    pixels = img.load()
    
    # Get a histogram-like overview
    stats = []
    for y in range(0, height, height // 10):
        row = [pixels[x, y] for x in range(0, width, width // 10)]
        stats.append(f"Row {y}: {row}")
        
    print("\n".join(stats))
    print(f"Image Size: {width}x{height}")
    
    # Check center of the image (likely where the bolt is)
    center_val = pixels[width//2, height//2]
    corner_val = pixels[0, 0]
    print(f"Center value: {center_val}, Corner value: {corner_val}")

if __name__ == "__main__":
    analyze()
