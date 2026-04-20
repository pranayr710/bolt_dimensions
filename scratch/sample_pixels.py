from PIL import Image
import os

def sample():
    img = Image.open("/home/meghapranay/bolt_dimensions-main/testcase_required.bmp").convert('L')
    w, h = img.size
    pixels = img.load()
    
    # Sample a grid
    for y in range(0, h, 256):
        line = ""
        for x in range(0, w, 256):
            line += f"{pixels[x, y]:3} "
        print(line)

if __name__ == "__main__":
    sample()
