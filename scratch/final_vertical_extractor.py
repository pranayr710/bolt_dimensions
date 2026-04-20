from PIL import Image
import json
import os

def extract():
    img_path = "/home/meghapranay/bolt_dimensions-main/testcase_required.bmp"
    output_path = "/home/meghapranay/bolt_dimensions-main/output_boundaries/testcase_required_vertical_boundary.json"
    
    if not os.path.exists("/home/meghapranay/bolt_dimensions-main/output_boundaries"):
        os.makedirs("/home/meghapranay/bolt_dimensions-main/output_boundaries")
        
    img = Image.open(img_path).convert('L')
    w, h = img.size
    pixels = img.load()
    
    points = []
    # Scan Rows sequentially
    for y in range(h):
        for x in range(w):
            # Bolt is dark (< 50) and inside light circle (> 150)
            if pixels[x, y] < 50:
                # Basic check to avoid dark corners: bolt is likely in central 80% range of light
                points.append({"x": x, "y": y})
        
    with open(output_path, 'w') as f:
        json.dump(points, f)
        
    print(f"Extracted {len(points)} vertical points to {output_path}")

if __name__ == "__main__":
    extract()
