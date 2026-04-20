from PIL import Image
import os

def profile():
    img = Image.open("/home/meghapranay/bolt_dimensions-main/testcase_required.bmp").convert('L')
    w, h = img.size
    pixels = img.load()
    
    # Analyze the whole height to find the real bolt bounds
    y_stats = []
    
    for y in range(h):
        bolt_x = []
        for x in range(w):
            if pixels[x, y] < 50:
                bolt_x.append(x)
        
        if bolt_x:
            width = max(bolt_x) - min(bolt_x)
            center = (max(bolt_x) + min(bolt_x)) / 2.0
            y_stats.append((y, width, center))
            
    # Print width profile to see where the bolt is
    print(f"Y-Start: {y_stats[0][0]}, Y-End: {y_stats[-1][0]}")
    
    # A bolt has a consistent width (shank/thread) and then jumps (head).
    # Background noise usually has chaotic width.
    for i in range(0, len(y_stats), 50):
        y, width, center = y_stats[i]
        print(f"Y={y:4}: Width={width:4}, Center={center:6.1f}")

if __name__ == "__main__":
    profile()
