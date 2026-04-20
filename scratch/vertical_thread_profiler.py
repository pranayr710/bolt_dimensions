from PIL import Image
import math
import os

def get_std(data):
    if not data: return 0
    mu = sum(data) / len(data)
    var = sum((x - mu)**2 for x in data) / len(data)
    return math.sqrt(var)

def analyze():
    img = Image.open("/home/meghapranay/bolt_dimensions-main/testcase_required.bmp").convert('L')
    w, h = img.size
    pixels = img.load()
    
    # We know the bolt is VERTICAL.
    # It covers a range of Y (384-1929 approx).
    # For each Y, we find the X-edges.
    xl = []
    xr = []
    ys = []
    
    # We focus on the central band where the light is (X=500 to 1600)
    for y in range(400, 1930):
        row_bolt = []
        for x in range(500, 1600): # Only central light region
            if pixels[x, y] < 60:
                row_bolt.append(x)
        if row_bolt:
            xl.append(min(row_bolt))
            xr.append(max(row_bolt))
            ys.append(y)
            
    if not ys:
        print("No bolt found in vertical scan")
        return
        
    # Calculate VARIATION (Std Dev) inside window of 5
    window = 5
    sig = []
    widths = []
    for i in range(len(ys) - window):
        v = (get_std(xl[i:i+window]) + get_std(xr[i:i+window])) / 2.0
        sig.append(v)
        widths.append(xr[i] - xl[i])
        
    print(f"Vertical bolt range: {ys[0]} to {ys[-1]}")
    print("Variance Signal Samples (look for Peaks > 1.5):")
    # Sample every 10px to find the threads
    for i in range(0, len(sig), 50):
        print(f"Y={ys[i]:4}: Width={widths[i]:4}, Var={sig[i]:.3f}")

if __name__ == "__main__":
    analyze()
