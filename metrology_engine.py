import cv2
import numpy as np
import json
import traceback
from typing import List, Dict, Any
from localizer import Localizer
from metrology_tools import DiameterTool, HoleTool, LengthTool, MeasurementTool
from utils import BoltFrame, ToolResult

class MetrologyEngine:
    def __init__(self, nominal_l_mm: float):
        self.nominal_l_mm = nominal_l_mm
        self.tools: List[MeasurementTool] = []
        
    def add_tool(self, config: Dict[str, Any]):
        try:
            t_type = config.get("type", "line")
            name = config["name"]
            dx = float(config["dx"])
            dy = float(config["dy"])
            w = int(config["w"])
            h = int(config["h"])
            
            if "DIA" in name.upper():
                self.tools.append(DiameterTool(name, dx, dy, w, h, "line"))
            else:
                self.tools.append(LengthTool(name, dx, dy, w, h, "line"))
        except Exception as e:
            print(f"ERROR_ADD_TOOL: {e}")

    def run_inspection(self, image_path: str) -> Dict[str, Any]:
        try:
            img = cv2.imread(image_path)
            if img is None:
                return {"status": "FAIL", "error": "Image not found"}
                
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Step 1: Minimal Alignment
            loc = Localizer(gray)
            frame = loc.find_bolt_frame(self.nominal_l_mm)
            
            if frame is None:
                return {"status": "FAIL", "error": "Alignment failed"}
                
            results = []
            for tool in self.tools:
                try:
                    res = tool.execute(gray, frame)
                    results.append({
                        "name": res.name,
                        "value_mm": res.value_mm if res.status == "OK" else None,
                        "status": res.status,
                        "confidence": res.confidence,
                        "draw_info": res.draw_info
                    })
                except Exception as e:
                    print(f"TOOL_EXECUTION_ERROR [{tool.name}]: {e}")
                    traceback.print_exc()
                    results.append({
                        "name": tool.name,
                        "value_mm": None,
                        "status": "FAIL",
                        "error": str(e)
                    })
                    
            return {
                "status": "OK",
                "frame": frame,
                "results": results
            }
        except Exception as e:
            print(f"ENGINE_CRITICAL_ERROR: {e}")
            traceback.print_exc()
            return {"status": "FAIL", "error": str(e)}
