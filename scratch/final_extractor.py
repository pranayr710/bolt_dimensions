from PIL import Image
import json
import os

def extract():
    img_path = "/home/meghapranay/bolt_dimensions-main/testcase_required.bmp"
    output_path = "/home/meghapranay/bolt_dimensions-main/output_boundaries/testcase_required_boundary.json"
    
    if not os.path.exists("/home/meghapranay/bolt_dimensions-main/output_boundaries"):
        os.makedirs("/home/meghapranay/bolt_dimensions-main/output_boundaries")
        
    img = Image.open(img_path).convert('L')
    width, height = img.size
    pixels = img.load()
    
    # Threshold for Bright bolt on Dark background (Bolt > 100)
    points = []
    for y in range(height):
        for x in range(width):
            if pixels[x, y] > 100:
                points.append({"x": x, "y": y})
        
    with open(output_path, 'w') as f:
        json.dump(points, f)
        
    print(f"Extracted {len(points)} points to {output_path}")

if __name__ == "__main__":
    extract()
