import sys
import os
import json
from datetime import datetime

# Path Hack
sys.path.append(os.getcwd())

try:
    from engine import run_inspection
    
    img_path = "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured_24-04/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main/uploads/260418_190852_0000001370_HEAD-A_NG.bmp"
    output_dir = "scripts/output"
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, "test_run_1370_report.jpg")
    
    print(f"🚀 Running inspection on: {os.path.basename(img_path)}")
    
    results = run_inspection(img_path, report_path)
    
    if results:
        print("\n✅ INSPECTION COMPLETE")
        print(f"VERDICT: {'PASSED' if results['passed'] else 'FAILED'}")
        print("\nMETROLOGY DETAILS:")
        print("-" * 60)
        print(f"{'Metric':<25} | {'Actual':<10} | {'Nominal':<10} | {'Status'}")
        print("-" * 60)
        for detail in results['qc_details']:
            print(f"{detail['metric']:<25} | {detail['actual']:<10.3f} | {detail['nominal']:<10.3f} | {detail['status']}")
        
        print("\nReport saved to:", report_path)
    else:
        print("❌ Inspection failed.")

except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
