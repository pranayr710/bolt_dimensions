
import os
import glob
import json
from engine import MetrologyEngine

def debug_audit():
    img_path = "uploads/260418_190754_0000001308_HEAD-A_NG.bmp"
    inspector = MetrologyEngine(img_path)
    inspector.analyze()
    
    res = inspector.results
    
    output = {
        "image": os.path.basename(img_path),
        "CIRCLE_ANALYSIS": {
            "hole_diameter": res.get("DIA (Pin Hole)"),
            "hole_roundness": res.get("ROUNDNESS (Pin)"),
            "cl_cl_concentricity": res.get("CL-CL (Pin-Core)")
        },
        "ARC_ANALYSIS": {
            "core_arc_radius": res.get("ARC RADIUS (Core)")
        }
    }
    print(json.dumps(output, indent=4))

if __name__ == "__main__":
    debug_audit()
