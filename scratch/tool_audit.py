
import json
import os
import sys
from engine import MetrologyEngine

def run_tool_audit():
    images = [
        "uploads/260418_190749_0000001306_HEAD-A_NG.bmp",
        "uploads/260418_190753_0000001307_HEAD-A_NG.bmp",
        "uploads/260418_190800_0000001312_HEAD-A_NG.bmp",
        "uploads/260418_190852_0000001371_HEAD-A_NG.bmp"
    ]
    
    tools_map = {
        "LN-LN": ["TOTAL (P7-P1)", "TIP (P7-P6)", "SHOULDER (P6-P5)", "SHANK (P5-P2)", "THREADS (P2-P1)", "DIA (Flange 17mm)", "DIA (Shank 11.95)", "DIA (Thread Major)"],
        "CL-LN": ["CL-LN (Height)"],
        "CL-CL": ["CL-CL (Pin-Core)"],
        "HOLE":  ["DIA (Pin Hole)"]
    }
    
    for img_path in images:
        print(f"\n{'='*60}\nIMAGE: {os.path.basename(img_path)}\n{'='*60}")
        inspector = MetrologyEngine(img_path)
        inspector.analyze()
        
        qc_map = {item['metric']: item for item in inspector.qc_details}
        
        for tool, metrics in tools_map.items():
            tool_results = []
            for m in metrics:
                if m in qc_map:
                    tool_results.append(qc_map[m])
            
            if tool_results:
                print(f"\n--- {tool} METROLOGY RESULTS ---")
                print(json.dumps({
                    "tool": tool,
                    "image": os.path.basename(img_path),
                    "results": tool_results
                }, indent=4))

if __name__ == "__main__":
    run_tool_audit()
