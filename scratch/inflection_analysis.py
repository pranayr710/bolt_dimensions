from PIL import Image
import os

def inflection_analysis():
    img = Image.open("/home/meghapranay/bolt_dimensions-main/testcase_required.bmp").convert('L')
    pixels = img.load()
    cx = 1052
    
    # Analyze the central hole (Y=1007)
    row = [pixels[x, 1007] for x in range(cx-300, cx+300)]
    
    print("--- Hole Interior Profile Analysis ---")
    # Transitions: Dark -> Shade1 -> Shade2 -> Bright -> Shade2 -> Shade1 -> Dark
    for i in range(2, len(row)-2):
        grad = row[i+1] - row[i-1]
        laplacian = row[i+2] - 2*row[i] + row[i-2]
        if abs(grad) > 15:
            print(f"X={i+cx-300}: Intensity={row[i]} Grad={grad} Lap={laplacian}")

    # Analyze the Threaded Core (Y=1634)
    print("\n--- Threaded Core Profile Analysis ---")
    row_t = [pixels[x, 1634] for x in range(cx-300, cx+300)]
    for i in range(2, len(row_t)-2):
        grad = row_t[i+1] - row_t[i-1]
        if abs(grad) > 15:
             print(f"X={i+cx-300}: Intensity={row_t[i]} Grad={grad}")

if __name__ == "__main__":
    inflection_analysis()
