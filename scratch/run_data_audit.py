
import cv2
import numpy as np
import os
import glob
import json
from engine import MetrologyEngine

def run_total_data_audit():
    extensions = ['*.bmp', '*.png', '*.jpg', '*.jpeg']
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join("uploads", ext)))
    
    image_paths.sort()
    
    for img_path in image_paths:
        try:
            base_name = os.path.basename(img_path)
            inspector = MetrologyEngine(img_path)
            inspector.analyze()
            
            res = inspector.results
            qc = {d['metric']: d for d in inspector.qc_details}
            
            # Map into requested categories
            output = {
                "image": base_name,
                "tool_analysis": {
                    "LN-LN_AXIAL": [
                        qc.get("TOTAL (P7-P1)", {}),
                        qc.get("TIP (P7-P6)", {}),
                        qc.get("SHOULDER (P6-P5)", {}),
                        qc.get("SHANK (P5-P2)", {})
                    ],
                    "LN-LN_DIAMETER": [
                        qc.get("DIA (Flange 17mm)", {}),
                        qc.get("DIA (Shank 11.95)", {}),
                        qc.get("DIA (Thread Major)", {})
                    ],
                    "CL-LN": [
                        qc.get("CL-LN (Height)", {})
                    ],
                    "CL-CL": [
                        qc.get("CL-CL (Pin-Core)", {})
                    ],
                    "HOLE": [
                        qc.get("DIA (Pin Hole)", {})
                    ]
                }
            }
            
            print(f"--- JSON START for {base_name} ---")
            print(json.dumps(output, indent=4))
            print(f"--- JSON END for {base_name} ---")
            
        except Exception as e:
            # Skip non-part files silently or with brief note
            pass

if __name__ == "__main__":
    run_total_data_audit()
