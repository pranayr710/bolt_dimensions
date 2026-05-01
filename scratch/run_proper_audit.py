
import cv2
import numpy as np
import os
import glob
import json
import math
from engine import MetrologyEngine

def run_proper_audit():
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
            pts = inspector.points
            
            # Map into the specific tool categories requested
            output = {
                "image": base_name,
                "tool_analysis": {
                    "LN-LN_AXIAL": [
                        qc.get("TOTAL (P7-P1)", {}),
                        qc.get("TIP (P7-P6)", {}),
                        qc.get("SHOULDER (P6-P5)", {}),
                        qc.get("SHANK (P5-P2)", {})
                    ],
                    "LN-PT_GEOMETRY": [
                        {
                            "tool": "LN-PT (Pin Height)",
                            "description": "Pin Center to Bottom Datum (P1)",
                            "actual": res.get("CL-LN (Height)", 0)
                        }
                    ],
                    "PT-PT_AXIAL": [
                        {
                            "tool": "PT-PT (Threads)",
                            "description": "P2 to P1 Axial Distance",
                            "actual": res.get("THREADS (P2-P1)", 0)
                        }
                    ],
                    "CL-LN_PERPENDICULAR": [
                        {
                            "tool": "CL-LN (Concentricity Offset)",
                            "description": "Pin Center to Bolt Centerline",
                            "actual": abs(inspector.cl_pin.cx - inspector.bolt_cx) * inspector.w_scale if inspector.cl_pin else 0.0
                        }
                    ],
                    "CL-CL_CONCENTRICITY": [
                        {
                            "tool": "CL-CL (Pin to Core)",
                            "description": "Distance between Pin Hole and Core Bore centers",
                            "actual": res.get("CL-CL (Pin-Core)", 0)
                        }
                    ],
                    "CL-PT_DISTANCE": [
                        {
                            "tool": "CL-PT (Pin to Tip)",
                            "description": "Distance from Pin Center to Bolt Tip (P7)",
                            "actual": math.sqrt(((inspector.cl_pin.cx - inspector.bolt_cx) * inspector.w_scale)**2 + 
                                               ((inspector.cl_pin.cy - pts["P7"]) * inspector.l_scale)**2) if inspector.cl_pin else 0.0
                        }
                    ],
                    "CIRCLE_ARC_ANALYSIS": {
                        "PIN_HOLE": {
                            "diameter": res.get("DIA (Pin Hole)", 0),
                            "roundness": res.get("ROUNDNESS (Pin)", 0),
                            "status": qc.get("DIA (Pin Hole)", {}).get("status", "??")
                        },
                        "CORE_ARC": {
                            "radius": res.get("ARC RADIUS (Core)", 0),
                            "center_x": inspector.cl_core.cx if inspector.cl_core else 0,
                            "center_y": inspector.cl_core.cy if inspector.cl_core else 0
                        }
                    }
                }
            }
            
            print(f"--- DATA AUDIT for {base_name} ---")
            print(json.dumps(output, indent=4))
            
        except Exception as e:
            pass

if __name__ == "__main__":
    run_proper_audit()
