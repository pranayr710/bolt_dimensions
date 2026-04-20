from PIL import Image
import os

def check_raw():
    img = Image.open("/home/meghapranay/bolt_dimensions-main/testcase_required.bmp").convert('L')
    pixels = img.load()
    
    # Check raw edge coordinates at X=800-900 (likely threaded or shank)
    for x in range(800, 900, 5):
        bolt_y = [y for y in range(800, 1250) if pixels[x, y] < 60]
        if bolt_y:
             print(f"X={x:4}: TopY={min(bolt_y):4}, BotY={max(bolt_y):4}, Width={max(bolt_y)-min(bolt_y):4}")
        else:
             print(f"X={x:4}: No bolt")

if __name__ == "__main__":
    check_raw()
