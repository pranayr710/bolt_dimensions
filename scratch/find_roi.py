from PIL import Image
import numpy as np

def find_roi():
    img = Image.open("/home/meghapranay/bolt_dimensions-main/testcase_required.bmp").convert('L')
    arr = np.array(img)
    # Bolt is dark (~3) on bright (~200) inside a circle.
    # We look for rows/cols with a significant dark region surrounded by light.
    
    rows = np.mean(arr, axis=1)
    cols = np.mean(arr, axis=0)
    
    # Simple threshold: anything significantly darker than the average light level is bolt
    # Average light level is ~200.
    thresh = 100
    bolt_rows = np.where(rows < 150)[0] # Background and Bolt
    
    # To distinguish bolt from dark background corners:
    # Bolt is usually in the middle of the circular light source.
    # Let's find the circle first.
    light_rows = np.where(rows > 150)[0]
    if len(light_rows) == 0:
        print("No light source found")
        return
        
    y_min, y_max = np.min(light_rows), np.max(light_rows)
    
    # Now scan rows between y_min and y_max to find the bolt
    bolt_y = []
    for y in range(y_min, y_max + 1):
        row = arr[y, :]
        # Check if there is a dark peak inside the light region
        if np.any(row < 50):
            bolt_y.append(y)
            
    if not bolt_y:
        print("No bolt found between Y light bounds")
    else:
        print(f"Bolt Y Bounds: {min(bolt_y)} to {max(bolt_y)}")
        
    # Check width at center
    mid_y = (min(bolt_y) + max(bolt_y)) // 2 if bolt_y else h // 2
    row_mid = arr[mid_y, :]
    bolt_x = np.where(row_mid < 50)[0]
    if len(bolt_x) > 0:
         print(f"Bolt X at mid-Y: {min(bolt_x)} to {max(bolt_x)} (Width: {max(bolt_x) - min(bolt_x)})")

if __name__ == "__main__":
    find_roi()
