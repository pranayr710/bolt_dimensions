from PIL import Image
import os

def thread_profile():
    img = Image.open("/home/meghapranay/bolt_dimensions-main/testcase_required.bmp").convert('L')
    w, h = img.size
    pixels = img.load()
    
    print("--- Detailed Thread Profile (Y=1400 to 1900) ---")
    
    results = []
    for y in range(1400, 1900):
        row_bolt = [x for x in range(500, 1600) if pixels[x, y] < 60]
        if row_bolt:
            width = max(row_bolt) - min(row_bolt)
            results.append((y, width))
            
    # Find peaks and troughs
    widths = [r[1] for r in results]
    peaks = []
    troughs = []
    
    for i in range(1, len(widths) - 1):
        if widths[i] > widths[i-1] and widths[i] >= widths[i+1]:
            peaks.append(widths[i])
        if widths[i] < widths[i-1] and widths[i] <= widths[i+1]:
            troughs.append(widths[i])
            
    if peaks:
        print(f"Average Peak Width (Major): {sum(peaks)/len(peaks):.2f} px")
    if troughs:
        print(f"Average Trough Width (Minor): {sum(troughs)/len(troughs):.2f} px")
        print(f"Minimum Trough Width: {min(troughs)} px")

if __name__ == "__main__":
    thread_profile()
