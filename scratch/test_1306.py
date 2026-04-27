import sys
import os

# Add project path to sys.path
sys.path.append('/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured_24-04/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main')

from engine import run_inspection

image_path = '/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured_24-04/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main/uploads/260418_190749_0000001306_HEAD-A_NG.bmp'
report_path = '/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured_24-04/bolt_dimensions-main_alldimensinosmeasured/bolt_dimensions-main/scratch/test_1306_ln_ln_report.png'

print(f"Running inspection on {image_path}...")
result = run_inspection(image_path, report_path)

if result:
    print("Success!")
    print(f"Passed: {result['passed']}")
    for detail in result['qc_details']:
        print(f"{detail['metric']}: {detail['actual']:.4f} (Nominal: {detail['nominal']}) - {detail['status']}")
else:
    print("Inspection failed.")
