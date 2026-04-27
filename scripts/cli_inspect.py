import sys
import os
import json
from datetime import datetime

# Path Hack
sys.path.append(os.getcwd())

def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/cli_inspect.py <image_path>")
        return

    img_path = sys.argv[1]
    if not os.path.exists(img_path):
        print(f"Error: File {img_path} not found.")
        return

    try:
        from engine import run_inspection
        
        # Generate unique report name
        base_name = os.path.basename(img_path).split('.')[0]
        report_path = f"scripts/output/report_{base_name}.jpg"
        os.makedirs("scripts/output", exist_ok=True)
        
        results = run_inspection(img_path, report_path)
        
        if results:
            # Print the exact JSON format the user requested
            print(json.dumps(results, indent=4))
        else:
            print(json.dumps({"status": "error", "message": "Inspection failed"}, indent=4))

    except Exception as e:
        print(json.dumps({"status": "error", "message": str(e)}, indent=4))

if __name__ == "__main__":
    main()
