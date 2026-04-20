from PIL import Image
import numpy as np
import os

def profile_diameters():
    img = Image.open("/home/meghapranay/bolt_dimensions-main/testcase_required.bmp").convert('L')
    pixels = np.array(img)
    w, h = img.size
    
    # 1. DIAMETER ZONES (Y-Coordinates from established P1-P7)
    # Thread (Major): midway between P1 and P2
    y_thread = (1929 + 1340) // 2
    # Shank: between P4 and P5
    y_shank = (898 + 777) // 2
    # Hole (Internal): at P3/4 Center
    y_hole = 1007
    # Shoulder (Max): between P5 and P6
    y_shoulder = (777 + 660) // 2
    
    print("--- 100% Accuracy Diameter Scan (Pixels) ---")
    
    def get_width(y):
        row = pixels[y, 600:1500]
        bolt_x = np.where(row < 60)[0]
        return len(bolt_x) if len(bolt_x) > 0 else 0
        
    def get_hole_width(y):
        row = pixels[y, : ]
        # Hole is bright (>150) inside the bolt
        bolt_x = np.where(row < 60)[0]
        if len(bolt_x) < 10: return 0
        xl, xr = min(bolt_x), max(bolt_x)
        inner = row[xl+20:xr-20]
        hole_x = np.where(inner > 150)[0]
        return len(hole_x)
    
    print(f"Y= {y_thread}: Thread Major Width = {get_width(y_thread)} px")
    print(f"Y= {y_shank}: Shank Width        = {get_width(y_shank)} px")
    print(f"Y= {y_hole}: Internal Hole Width = {get_hole_width(y_hole)} px")
    print(f"Y= {y_shoulder}: Shoulder Width      = {get_width(y_shoulder)} px")

if __name__ == "__main__":
    profile_diameters()
