
import cv2
import numpy as np
from localizer import Localizer
from metrology_tools import DiameterTool, CircleTool
from utils import BoltFrame, ToolResult
import time

class MetrologyEngineV2:
    def __init__(self, img_path):
        self.img_bgr = cv2.imread(img_path)
        self.gray = cv2.cvtColor(self.img_bgr, cv2.COLOR_BGR2GRAY)
        self.h, self.w = self.gray.shape
        
        self.frame = None
        self.results = []
        self.tools = []
        
        # Define Tools (Blueprint / Contract)
        self._init_tools()

    def _init_tools(self):
        # Tools are defined RELATIVE to the bolt frame
        # dx: horizontal offset (px), dy: vertical fraction (0.0=tip, 1.0=bot)
        self.tools = [
            # Diameter Tools
            DiameterTool("DIA_FLANGE", dx=0, dy=0.25, rw=600, rh=40, nominal=17.14),
            DiameterTool("DIA_SHANK",  dx=0, dy=0.60, rw=400, rh=100, nominal=11.95),
            DiameterTool("DIA_THREAD", dx=0, dy=0.85, rw=400, rh=100, nominal=11.68),
            
            # Hole Tool
            CircleTool("PIN_HOLE", dx=0, dy=0.42, rw=150, rh=150, nominal=4.29)
        ]

    def run(self):
        """Phase 0 — The Contract Execution"""
        start = time.time()
        
        # 1. Localize Bolt
        loc = Localizer(self.gray)
        self.frame = loc.find_bolt_frame(nominal_l_mm=31.50)
        
        if not self.frame:
            return {"status": "FAIL", "error": "Localization failed"}
            
        # 2. Execute Tools
        self.results = []
        for tool in self.tools:
            res = tool.execute(self.gray, self.frame)
            self.results.append(res)
            
        return {
            "status": "OK",
            "frame": self.frame,
            "results": self.results,
            "time_ms": (time.time() - start) * 1000
        }

    def generate_audit_image(self, out_path):
        """Phase 9 — Rendering from current frame"""
        if not self.frame: return
        
        canvas = self.img_bgr.copy()
        f = self.frame
        
        # Draw Bolt Axis
        p_top = f.to_global(0, 0)
        p_bot = f.to_global(0, f.total_px)
        cv2.line(canvas, (int(p_top[0]), int(p_top[1])), (int(p_bot[0]), int(p_bot[1])), (0, 255, 255), 2)
        
        # Draw Tool Overlays
        for res in self.results:
            tool = next(t for t in self.tools if t.name == res.name)
            cx, cy = tool.get_roi_pos(f)
            
            # Draw ROI Box (rotated)
            color = (0, 255, 0) if res.status == "OK" else (0, 0, 255)
            # TBD: Proper rotated rectangle drawing
            cv2.circle(canvas, (int(cx), int(cy)), 5, color, -1)
            cv2.putText(canvas, f"{res.name}: {res.value_mm:.3f}mm", (int(cx+20), int(cy)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
        cv2.imwrite(out_path, canvas)

if __name__ == "__main__":
    import os
    img_path = "uploads/testcase_required.bmp"
    engine = MetrologyEngineV2(img_path)
    report = engine.run()
    
    if report["status"] == "OK":
        print(f"Analysis Complete in {report['time_ms']:.1f}ms")
        for res in report["results"]:
            print(f"[{res.status}] {res.name}: {res.value_mm:.3f}mm (Conf: {res.confidence:.2f})")
        engine.generate_audit_image("v2_audit.png")
