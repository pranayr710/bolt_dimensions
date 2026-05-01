
import cv2
import time
import numpy as np
from engine_v2 import MetrologyEngineV2
from localizer import Localizer
from metrology_tools import DiameterTool, CircleTool, LengthTool
from visualizer import MetrologyVisualizer

def process_video(input_path, output_path, limit_frames=100):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    # Metadata
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Output video
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Initialize Engine
    # Define ALL dimensions
    tools = [
        DiameterTool("DIA_FLANGE", dx=0, dy=0.25, rw=400, rh=100, nominal=17.14),
        DiameterTool("DIA_SHANK",  dx=0, dy=0.60, rw=300, rh=150, nominal=11.95),
        DiameterTool("DIA_THREAD", dx=0, dy=0.85, rw=300, rh=150, nominal=11.68),
        CircleTool("PIN_HOLE",     dx=0, dy=0.42, rw=150, rh=150, nominal=4.29),
        LengthTool("TOTAL_LENGTH", dy_start=0, dy_end=1.0, nominal=31.50)
    ]
    
    visualizer = MetrologyVisualizer()
    
    frame_count = 0
    start_time = time.time()

    cap.set(cv2.CAP_PROP_POS_FRAMES, 800)
    
    # Crop to inspection viewport
    # Sidebar is ~360px, Top bar is ~200px
    view_x1, view_x2 = 360, 2100
    view_y1, view_y2 = 220, 1650

    while cap.isOpened():
        success, frame = cap.read()
        if not success or frame_count >= limit_frames:
            break
            
        # 1. Prepare frame (Crop to avoid UI noise)
        viewport = frame[view_y1:view_y2, view_x1:view_x2]
        gray = cv2.cvtColor(viewport, cv2.COLOR_BGR2GRAY)
        
        # 2. Localize Bolt
        loc = Localizer(gray)
        bolt_frame = loc.find_bolt_frame(nominal_l_mm=31.50)
        
        if bolt_frame:
            print(f"Frame {frame_count}: Bolt Found! (Scale: {bolt_frame.w_scale:.5f})")
            # 3. Execute Metrology
            results = []
            for tool in tools:
                try:
                    res = tool.execute(gray, bolt_frame)
                    results.append(res)
                except Exception as e:
                    print(f"Tool {tool.name} failed: {e}")
            
            # 4. Render on viewport
            viewport = visualizer.render(viewport, bolt_frame, results)
            # Put back in frame
            frame[view_y1:view_y2, view_x1:view_x2] = viewport
        else:
            # Overlay "SEARCHING FOR BOLT..."
            cv2.putText(frame, "SEARCHING FOR BOLT...", (width//2 - 200, height//2), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 165, 255), 3, cv2.LINE_AA)
            
        # Save frame
        out.write(frame)
        frame_count += 1
        
        if frame_count % 10 == 0:
            elapsed = time.time() - start_time
            print(f"Processed {frame_count} frames... ({elapsed/frame_count:.1f}s per frame)")

    cap.release()
    out.release()
    print(f"Analysis complete. Saved to {output_path}")

if __name__ == "__main__":
    VIDEO_PATH = "/home/meghapranay/bolt_dimensions-main_alldimensinosmeasured_24-04/WhatsApp Video 2026-04-23 at 15.36.15.mp4"
    OUTPUT_PATH = "scratch/bolt_inspection_audit.mp4"
    process_video(VIDEO_PATH, OUTPUT_PATH, limit_frames=50) # Small batch for testing
