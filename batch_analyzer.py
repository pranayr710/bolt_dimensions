import os
import subprocess
import re
import statistics

TEST_DIR = "/home/meghapranay/bolt_dimensions-main/testcases"
BINARY = "/home/meghapranay/bolt_dimensions-main/build/caliper"

# Ground Truth (Targets)
GT = {
    "Length": 47.0,
    "Diameter": 16.0,
    "Shoulder": 1.0,
    "Hex": 22.0
}

def run_analysis(image_path):
    try:
        result = subprocess.run([BINARY, image_path], capture_output=True, text=True, timeout=30)
        output = result.stdout
        
        data = {}
        # Parse output with [DEBUG] format
        match_len = re.search(r"\[DEBUG\] Length:\s*([\d\.]+) mm", output)
        match_diam = re.search(r"\[DEBUG\] Diameter:\s*([\d\.]+) mm", output)
        match_shld = re.search(r"\[DEBUG\] Shoulder Len:\s*([\d\.]+) mm", output)
        match_hex = re.search(r"\[DEBUG\] Hex A/F:\s*([\d\.]+) mm", output)
        
        if match_len: data["Length"] = float(match_len.group(1))
        if match_diam: data["Diameter"] = float(match_diam.group(1))
        if match_shld: data["Shoulder"] = float(match_shld.group(1))
        if match_hex: data["Hex"] = float(match_hex.group(1))
        
        return data
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None

def main():
    images = [f for f in os.listdir(TEST_DIR) if f.endswith(('.bmp', '.png'))]
    images.sort()
    
    results = []
    print(f"Analyzing {len(images)} test cases...")
    print("-" * 80)
    print(f"{'Image':<30} | {'Len err (um)':<12} | {'Diam err (um)':<12} | {'Shld err (um)':<12}")
    print("-" * 80)
    
    deviations = {"Length": [], "Diameter": [], "Shoulder": []}
    
    for img in images:
        path = os.path.join(TEST_DIR, img)
        data = run_analysis(path)
        if data:
            results.append(data)
            
            err_len = abs(data["Length"] - GT["Length"]) * 1000
            err_diam = abs(data["Diameter"] - GT["Diameter"]) * 1000
            err_shld = abs(data.get("Shoulder", 0) - GT["Shoulder"]) * 1000
            
            deviations["Length"].append(err_len)
            deviations["Diameter"].append(err_diam)
            deviations["Shoulder"].append(err_shld)
            
            print(f"{img[:30]:<30} | {err_len:12.4f} | {err_diam:12.4f} | {err_shld:12.4f}")
        else:
            print(f"{img[:30]:<30} | {'FAILED':<12} | {'FAILED':<12} | {'FAILED':<12}")

    print("-" * 80)
    if results:
        for k in deviations:
            if deviations[k]:
                print(f"Max {k} Deviation: {max(deviations[k]):.4f} microns")
                print(f"Mean {k} Deviation: {statistics.mean(deviations[k]):.4f} microns")
    print("-" * 80)

if __name__ == "__main__":
    main()
