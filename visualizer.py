import cv2
import numpy as np
import math
from typing import List, Dict, Any
from utils import ToolResult, BoltFrame

class MetrologyVisualizer:
    COLORS = {
        "OK": (0, 255, 100),    # Emerald Green
        "FAIL": (0, 50, 255),   # Red
        "ROI": (255, 0, 255),   # Magenta
        "DATUM": (200, 200, 200),
        "TEXT": (255, 255, 255),
        "ACCENT": (255, 200, 0) # Cyan
    }

    def render(self, img: np.ndarray, frame: BoltFrame, results: List[Dict[str, Any]]) -> np.ndarray:
        out = img.copy()
        if len(out.shape) == 2:
            out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
            
        # 1. Draw Alignment Datum
        cv2.drawMarker(out, (int(frame.cx), int(frame.cy)), self.COLORS["DATUM"], cv2.MARKER_CROSS, 20, 2)
        cv2.putText(out, "P7 Origin", (int(frame.cx)+10, int(frame.cy)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLORS["DATUM"], 1)
        
        # 2. Draw Tools
        for res in results:
            status = res["status"]
            color = self.COLORS["OK"] if status == "OK" else self.COLORS["FAIL"]
            info = res.get("draw_info", {})
            
            if not info: continue
            
            t_type = info.get("type")
            if t_type == "diameter":
                self._draw_diameter(out, res, color)
            elif t_type == "circle":
                self._draw_circle(out, res, color)
            elif t_type == "length":
                self._draw_length(out, res, color)
                
        # 3. Summary Dashboard
        self._draw_dashboard(out, results)
        
        return out

    def _draw_diameter(self, img, res, color):
        info = res["draw_info"]
        l_pts = info.get("l_pts", [])
        r_pts = info.get("r_pts", [])
        
        # Draw points
        for p in l_pts: cv2.circle(img, (int(p[0]), int(p[1])), 1, color, -1)
        for p in r_pts: cv2.circle(img, (int(p[0]), int(p[1])), 1, color, -1)
        
        # Draw dimension line
        if l_pts and r_pts:
            lp = np.mean(l_pts, axis=0)
            rp = np.mean(r_pts, axis=0)
            cv2.line(img, (int(lp[0]), int(lp[1])), (int(rp[0]), int(rp[1])), color, 1)
            
            txt = f"{res['value_mm']:.3f} mm"
            cv2.putText(img, txt, (int((lp[0]+rp[0])/2 + 10), int((lp[1]+rp[1])/2)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    def _draw_circle(self, img, res, color):
        info = res["draw_info"]
        cx, cy = info["center"]
        r = info["radius"]
        pts = info.get("pts", [])
        
        for p in pts: cv2.circle(img, (int(p[0]), int(p[1])), 1, color, -1)
        cv2.circle(img, (int(cx), int(cy)), int(r), color, 2)
        cv2.drawMarker(img, (int(cx), int(cy)), color, cv2.MARKER_CROSS, 10, 1)
        
        txt = f"{res['value_mm']:.3f} mm"
        cv2.putText(img, txt, (int(cx + r + 5), int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    def _draw_length(self, img, res, color):
        info = res["draw_info"]
        t_pts = info.get("t_pts", [])
        b_pts = info.get("b_pts", [])
        
        for p in t_pts: cv2.circle(img, (int(p[0]), int(p[1])), 1, color, -1)
        for p in b_pts: cv2.circle(img, (int(p[0]), int(p[1])), 1, color, -1)
        
        if t_pts and b_pts:
            tp = np.mean(t_pts, axis=0)
            bp = np.mean(b_pts, axis=0)
            cv2.line(img, (int(tp[0]), int(tp[1])), (int(bp[0]), int(bp[1])), color, 1)
            
            txt = f"{res['value_mm']:.3f} mm"
            cv2.putText(img, txt, (int(tp[0] + 10), int((tp[1]+bp[1])/2)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    def _draw_dashboard(self, img, results):
        h, w = img.shape[:2]
        cv2.rectangle(img, (10, 10), (450, 60 + len(results)*35), (30, 30, 30), -1)
        cv2.rectangle(img, (10, 10), (450, 60 + len(results)*35), self.COLORS["ACCENT"], 2)
        
        cv2.putText(img, "INDUSTRIAL METROLOGY SYSTEM", (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.COLORS["ACCENT"], 2)
        
        for i, res in enumerate(results):
            y = 85 + i * 35
            status = res["status"]
            color = self.COLORS["OK"] if status == "OK" else self.COLORS["FAIL"]
            
            cv2.circle(img, (35, y-7), 8, color, -1)
            name = res["name"]
            val = f"{res['value_mm']:.3f} mm" if res['value_mm'] is not None else "FAIL"
            
            cv2.putText(img, f"{name[:20]:<20}", (60, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.COLORS["TEXT"], 1)
            cv2.putText(img, val, (300, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
