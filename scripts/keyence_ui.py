"""
Keyence TM-X Navigator — Full UI Replication
=============================================
Reverse-engineered from 6 WhatsApp reference screenshots of the actual
Keyence TM-X5000 Navigator software.

Features:
- Dark-mode Navigator UI (#1a1a2e base)
- Top toolbar: Head Settings | Register Image | Position Correction | Measurement Settings | Output Settings
- Setup ↔ Run toggle with Total Status dial
- Right panel: 5-tab Measurement Settings (Basics/Element/Auxiliary/Application/GD&T)
- Interactive canvas viewport with edge-scan zone overlays
- Dimension labels: [N] XX.XXXmm with cyan bounding boxes
- 16-program slot management (JSON)
"""

import os
import sys
import json
import base64
import http.server
import socketserver
import urllib.parse
import re
import cv2
import numpy as np
from datetime import datetime

# Path setup
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__))))
from engine_v2 import MetrologyEngineV2
from localizer import Localizer
from metrology_tools import DiameterTool, CircleTool, LengthTool, SingleEdgeLineTool

PROGRAMS_FILE = os.path.join(os.path.dirname(__file__), "output", "programs.json")
MEASUREMENTS_FILE = os.path.join(os.path.dirname(__file__), "output", "measurement_config.json")

def load_programs():
    if os.path.exists(PROGRAMS_FILE):
        with open(PROGRAMS_FILE) as f:
            try: return json.load(f)
            except: pass
    return {f"{i+1:03d}_Program": {"measurements": [], "name": f"Program {i+1}"} for i in range(16)}

def save_programs(programs):
    os.makedirs(os.path.dirname(PROGRAMS_FILE), exist_ok=True)
    with open(PROGRAMS_FILE, "w") as f:
        json.dump(programs, f, indent=2)

# State Persistence
USER_TOOLS = []
LAST_BOLT_FRAME = None

def process_analysis(img_path, original_filename, output_root):
    global LAST_BOLT_FRAME
    safe_name = re.sub(r'[^a-zA-Z0-9._-]', '_', os.path.splitext(original_filename)[0])
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    case_dir = f"{timestamp}_{safe_name}"
    output_folder = os.path.join(output_root, case_dir)
    os.makedirs(output_folder, exist_ok=True)

    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 1. LOCALIZATION
    loc = Localizer(gray)
    bolt_frame = loc.find_bolt_frame(nominal_l_mm=31.50)
    
    if not bolt_frame:
        return {"status": "error", "message": "Bolt not found"}
    
    LAST_BOLT_FRAME = bolt_frame

    # 2. DEFINE TOOLS (Default + User Defined)
    tools = []
    if not USER_TOOLS:
        # Default suite
        tools = [
            DiameterTool("DIA_FLANGE", dx=0, dy=0.25, rw=400, rh=100, nominal=17.14),
            DiameterTool("DIA_SHANK",  dx=0, dy=0.60, rw=300, rh=150, nominal=11.95),
            DiameterTool("DIA_THREAD", dx=0, dy=0.85, rw=300, rh=150, nominal=11.68),
            CircleTool("PIN_HOLE",     dx=0, dy=0.42, rw=150, rh=150, nominal=4.29)
        ]
    else:
        for ut in USER_TOOLS:
            t_type = ut.get('type', 'diameter')
            if t_type == 'single_line':
                tools.append(SingleEdgeLineTool(ut['name'], dx=ut['dx'], dy=ut['dy'], rw=ut['rw'], rh=ut['rh'], nominal=0.0))
            elif t_type == 'circle':
                tools.append(CircleTool(ut['name'], dx=ut['dx'], dy=ut['dy'], rw=ut['rw'], rh=ut['rh'], nominal=0.0))
            else:
                tools.append(DiameterTool(ut['name'], dx=ut['dx'], dy=ut['dy'], rw=ut['rw'], rh=ut['rh'], nominal=0.0))

    # 3. EXECUTE METROLOGY
    results = []
    for tool in tools:
        try:
            res = tool.execute(gray, bolt_frame)
            results.append(res)
        except Exception as e:
            print(f"Tool {tool.name} failed: {e}")

    # 4. GENERATE REPORT IMAGE
    from visualizer import MetrologyVisualizer
    viz = MetrologyVisualizer()
    report_img = viz.render(img, bolt_frame, results)
    report_path = os.path.join(output_folder, "scientific_report.jpg")
    cv2.imwrite(report_path, report_img)

    # 5. FORMAT FOR UI
    measurements = []
    passed = True
    for i, res in enumerate(results):
        if res.status != "OK": passed = False
        measurements.append({
            "index": i + 1,
            "name": res.name,
            "value": round(res.value_mm, 3),
            "nominal": res.nominal,
            "diff": round(abs(res.value_mm - res.nominal), 4),
            "status": res.status,
            "unit": "mm"
        })

    return {
        "status": "success", 
        "case_name": case_dir, 
        "passed": passed, 
        "gated": False,
        "confidence": 100.0 if passed else 50.0,
        "measurements": measurements
    }


class NavigatorHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            self.send_response(200); self.send_header('Content-type','text/html'); self.end_headers()
            self.wfile.write(NAVIGATOR_HTML.encode())
        elif '/output/' in self.path:
            url_path = self.path.split('?')[0].partition('/output/')[-1]
            filepath = os.path.abspath(os.path.join(os.path.dirname(__file__), 'output', urllib.parse.unquote(url_path)))
            if os.path.exists(filepath):
                ct = 'image/jpeg'
                if filepath.endswith('.png'): ct = 'image/png'
                self.send_response(200); self.send_header('Content-type', ct); self.end_headers()
                with open(filepath, 'rb') as f: self.wfile.write(f.read())
            else: self.send_error(404)
        else: super().do_GET()

    def do_POST(self):
        content_length = int(self.headers.get('Content-Length', 0))
        data = json.loads(self.rfile.read(content_length).decode('utf-8'))

        if self.path == '/add_tool':
            global LAST_BOLT_FRAME
            if not LAST_BOLT_FRAME:
                self.send_response(400); self.end_headers(); return
            
            roi = data['roi']
            t_type = data.get('type', 'diameter')
            # Convert ROI to local coordinates
            cx_glob, cy_glob = roi['x'] + roi['w']/2, roi['y'] + roi['h']/2
            local_pt = LAST_BOLT_FRAME.to_local((cx_glob, cy_glob))
            
            USER_TOOLS.append({
                "name": data['name'],
                "type": t_type,
                "dx": local_pt[0],
                "dy": local_pt[1] / LAST_BOLT_FRAME.total_px,
                "rw": roi['w'], "rh": roi['h']
            })
            self.send_response(200); self.send_header('Content-type','application/json'); self.end_headers()
            self.wfile.write(json.dumps({"status": "success"}).encode())
            return

        if self.path == '/analyze':
            img_data = base64.b64decode(data['image'].split(',')[1])
            temp_path = os.path.join(os.path.dirname(__file__), 'temp_upload.png')
            with open(temp_path, 'wb') as f: f.write(img_data)
            result = process_analysis(temp_path, data.get('filename','bolt.png'), os.path.join(os.path.dirname(__file__), 'output'))
            self.send_response(200); self.send_header('Content-type','application/json'); self.end_headers()
            self.wfile.write(json.dumps(result).encode())

        elif self.path == '/save_program':
            programs = load_programs()
            slot = data.get('slot', '001_Program')
            programs[slot] = data.get('program', {})
            save_programs(programs)
            self.send_response(200)
            self.send_header('Content-type','application/json')
            self.end_headers()
            self.wfile.write(json.dumps({"status": "saved"}).encode())

        elif self.path == '/save_measurements':
            os.makedirs(os.path.dirname(MEASUREMENTS_FILE), exist_ok=True)
            with open(MEASUREMENTS_FILE, 'w') as f:
                json.dump(data.get('measurements', []), f, indent=2)
            self.send_response(200)
            self.send_header('Content-type','application/json')
            self.end_headers()
            self.wfile.write(json.dumps({"status": "saved"}).encode())

    def log_message(self, format, *args):
        print(f"[Navigator] {args[0]}")


# ════════════════════════════════════════════════════════════════════════════
#                    KEYENCE TM-X NAVIGATOR HTML/CSS/JS
# ════════════════════════════════════════════════════════════════════════════

NAVIGATOR_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>TM-X Navigator</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;600;700&display=swap" rel="stylesheet">
<style>
*{margin:0;padding:0;box-sizing:border-box}
:root{
  --bg-primary:#0d0f1a;--bg-secondary:#141626;--bg-panel:#1a1d30;--bg-card:#1e2139;
  --border:#2a2d45;--border-active:#00e5ff;--text-primary:#e8eaf6;--text-secondary:#7880a0;
  --accent-cyan:#00e5ff;--accent-green:#00e676;--accent-yellow:#ffd740;
  --accent-red:#ff5252;--accent-magenta:#e040fb;--tool-icon:#4caf50;
}
body{font-family:'Inter',sans-serif;background:var(--bg-primary);color:var(--text-primary);height:100vh;overflow:hidden}

/* TOP BAR */
.topbar{display:flex;align-items:center;background:var(--bg-secondary);border-bottom:1px solid var(--border);height:36px;padding:0 12px;font-size:12px}
.topbar .brand{font-weight:700;color:var(--text-primary);margin-right:20px;font-size:13px}
.topbar .menu-item{padding:4px 14px;color:var(--text-secondary);cursor:pointer;border-right:1px solid var(--border)}
.topbar .menu-item:hover{color:var(--text-primary)}
.topbar .program-name{margin-left:auto;color:var(--accent-cyan);font-family:'JetBrains Mono';font-weight:600}
.topbar .disconnect{color:var(--accent-red);margin-left:16px;font-size:11px}

/* TOOLBAR */
.toolbar{display:flex;align-items:center;background:var(--bg-secondary);border-bottom:2px solid var(--border);height:68px;padding:0 12px;gap:4px}
.tool-section{display:flex;flex-direction:column;align-items:center;padding:6px 16px;cursor:pointer;border-radius:8px;transition:all .15s}
.tool-section:hover{background:rgba(0,229,255,.08)}
.tool-section.active{background:rgba(0,229,255,.15);border:1px solid var(--accent-cyan)}
.tool-section svg{width:28px;height:28px;stroke:var(--text-secondary);fill:none}
.tool-section.active svg{stroke:var(--accent-cyan)}
.tool-section span{font-size:9px;color:var(--text-secondary);margin-top:2px;text-transform:uppercase;letter-spacing:.5px;font-weight:600}
.tool-section.active span{color:var(--accent-cyan)}

.setup-toggle{margin-left:auto;display:flex;align-items:center;gap:12px}
.setup-toggle label{font-size:12px;font-weight:700;color:var(--text-secondary)}
.setup-toggle label.active{color:var(--accent-green)}
.toggle-switch{width:56px;height:28px;background:var(--accent-green);border-radius:14px;position:relative;cursor:pointer;transition:background .3s}
.toggle-switch.run-mode{background:var(--accent-cyan)}
.toggle-knob{width:24px;height:24px;background:white;border-radius:50%;position:absolute;top:2px;left:2px;transition:left .3s;box-shadow:0 2px 6px rgba(0,0,0,.3)}
.toggle-switch.run-mode .toggle-knob{left:30px}

.total-status{width:64px;height:64px;border-radius:50%;border:4px solid var(--border);display:flex;flex-direction:column;align-items:center;justify-content:center;margin-left:16px;font-size:8px;font-weight:800;text-transform:uppercase;letter-spacing:1px}
.total-status.pass{border-color:var(--accent-green);color:var(--accent-green)}
.total-status.fail{border-color:var(--accent-red);color:var(--accent-red)}
.total-status .status-text{font-size:11px}

/* MAIN LAYOUT */
.main-area{display:flex;height:calc(100vh - 104px)}

/* VIEWPORT */
.viewport{flex:1;position:relative;background:#000;overflow:hidden;display:flex;align-items:center;justify-content:center}
.viewport canvas{max-width:100%;max-height:100%;cursor:crosshair}
.viewport .zoom-info{position:absolute;top:8px;left:8px;background:rgba(0,0,0,.7);padding:4px 10px;border-radius:6px;font-size:11px;font-family:'JetBrains Mono';color:var(--text-secondary)}
.viewport .zoom-tools{position:absolute;top:8px;left:120px;display:flex;gap:4px}
.viewport .zoom-tools button{background:rgba(0,0,0,.7);border:1px solid var(--border);color:var(--text-secondary);padding:4px 8px;border-radius:4px;cursor:pointer;font-size:13px}
.viewport .image-mode{position:absolute;top:8px;right:8px;background:rgba(0,0,0,.7);padding:4px 10px;border-radius:6px;font-size:11px;color:var(--accent-cyan);font-family:'JetBrains Mono'}

/* RIGHT PANEL */
.right-panel{width:340px;background:var(--bg-panel);border-left:1px solid var(--border);display:flex;flex-direction:column;overflow-y:auto}
.panel-header{display:flex;align-items:center;justify-content:space-between;padding:12px 16px;border-bottom:1px solid var(--border)}
.panel-header h2{font-size:16px;font-weight:700}
.panel-header .close-btn{display:flex;align-items:center;gap:6px;color:var(--accent-cyan);cursor:pointer;font-size:13px;font-weight:600}
.panel-header .delete-btns{display:flex;gap:12px;font-size:12px;color:var(--accent-red)}
.panel-header .delete-btns span{cursor:pointer}

/* TABS */
.panel-tabs{display:flex;border-bottom:1px solid var(--border);background:var(--bg-secondary)}
.panel-tabs .tab{flex:1;padding:10px 6px;font-size:10px;text-align:center;cursor:pointer;color:var(--text-secondary);font-weight:600;border-bottom:2px solid transparent;transition:all .15s;text-transform:capitalize}
.panel-tabs .tab:hover{color:var(--text-primary);background:rgba(255,255,255,.03)}
.panel-tabs .tab.active{color:var(--text-primary);border-bottom-color:var(--accent-cyan);background:rgba(0,229,255,.05)}

/* TOOL GRID */
.tool-grid{padding:12px;display:grid;grid-template-columns:repeat(4,1fr);gap:8px}
.tool-grid.wide{grid-template-columns:repeat(3,1fr)}
.tool-card{display:flex;flex-direction:column;align-items:center;padding:12px 6px;border:1px solid var(--border);border-radius:10px;cursor:pointer;transition:all .15s;background:var(--bg-card)}
.tool-card:hover{border-color:var(--tool-icon);background:rgba(76,175,80,.08)}
.tool-card.active{border-color:var(--accent-cyan);background:rgba(0,229,255,.1)}
.tool-card svg{width:36px;height:36px;stroke:var(--tool-icon);fill:none;margin-bottom:6px}
.tool-card span{font-size:9px;color:var(--text-secondary);text-align:center;font-weight:600;line-height:1.2}

.section-label{padding:8px 12px;font-size:10px;color:var(--text-secondary);font-weight:700;text-transform:uppercase;letter-spacing:1px;border-bottom:1px solid var(--border);background:rgba(0,0,0,.2)}

/* MEASUREMENT LIST */
.measurement-list{padding:8px 12px;flex:1;overflow-y:auto}
.measurement-item{display:flex;align-items:center;padding:10px 12px;background:var(--bg-card);border:1px solid var(--border);border-radius:8px;margin-bottom:6px;cursor:pointer;transition:all .15s}
.measurement-item:hover{border-color:var(--accent-cyan)}
.measurement-item .idx{font-family:'JetBrains Mono';font-size:11px;color:var(--accent-cyan);min-width:28px;font-weight:700}
.measurement-item .name{flex:1;font-size:12px;font-weight:500}
.measurement-item .value{font-family:'JetBrains Mono';font-size:13px;font-weight:700;color:var(--accent-green)}
.measurement-item .value.fail{color:var(--accent-red)}
.measurement-item .unit{font-size:10px;color:var(--text-secondary);margin-left:4px}

/* BOTTOM BAR */
.bottombar{display:flex;align-items:center;height:32px;background:var(--bg-secondary);border-top:1px solid var(--border);padding:0 12px;justify-content:space-between}
.bottombar .icons{display:flex;gap:12px}
.bottombar .icons svg{width:18px;height:18px;stroke:var(--text-secondary);fill:none;cursor:pointer}
.bottombar .total-label{font-size:12px;font-weight:700}
.bottombar .total-label.pass{color:var(--accent-green)}
.bottombar .total-label.fail{color:var(--accent-red)}

/* FILE INPUT */
.file-overlay{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);display:flex;flex-direction:column;align-items:center;gap:16px;z-index:10}
.file-overlay .drop-text{font-size:14px;color:var(--text-secondary);font-weight:500}
.file-overlay button{background:var(--accent-cyan);color:#000;border:none;padding:10px 24px;border-radius:8px;font-weight:700;cursor:pointer;font-size:13px}
.file-overlay button:hover{background:#00b8d4}
.hidden{display:none!important}

/* Scrollbar */
::-webkit-scrollbar{width:6px}
::-webkit-scrollbar-track{background:var(--bg-primary)}
::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px}
</style>
</head>
<body>

<!-- TOP MENU BAR -->
<div class="topbar">
    <span class="brand">TM-X Navigator</span>
    <span class="menu-item" style="background:rgba(0,229,255,.1);color:var(--accent-cyan);font-weight:700;border-radius:4px">Head A</span>
    <span class="menu-item">⚙ Global ▾</span>
    <span class="menu-item">🔧 Utility</span>
    <span class="menu-item">✏ Edit ▾</span>
    <span class="program-name" id="programName">003_New Program</span>
    <span class="disconnect">▾ ◆ Disconnect</span>
</div>

<!-- TOOLBAR -->
<div class="toolbar">
    <div class="tool-section" onclick="setToolbarTab('head')">
        <svg viewBox="0 0 24 24"><rect x="3" y="3" width="18" height="18" rx="3"/><line x1="3" y1="12" x2="21" y2="12"/></svg>
        <span>Head Settings</span>
    </div>
    <div class="tool-section" onclick="setToolbarTab('register')">
        <svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8"/><path d="M12 2v4M12 18v4M2 12h4M18 12h4"/></svg>
        <span>Register Image</span>
    </div>
    <div class="tool-section" onclick="setToolbarTab('position')">
        <svg viewBox="0 0 24 24"><path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5"/></svg>
        <span>Position Correction</span>
    </div>
    <div class="tool-section active" id="tbMeasurement" onclick="setToolbarTab('measurement')">
        <svg viewBox="0 0 24 24"><path d="M3 3h18v18H3z"/><path d="M3 9h18M9 3v18"/><circle cx="15" cy="15" r="2"/></svg>
        <span>Measurement Settings</span>
    </div>
    <div class="tool-section" onclick="setToolbarTab('output')">
        <svg viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>
        <span>Output Settings</span>
    </div>

    <div class="setup-toggle">
        <label id="lblSetup" class="active">Setup</label>
        <div class="toggle-switch" id="modeToggle" onclick="toggleMode()">
            <div class="toggle-knob"></div>
        </div>
        <label id="lblRun">Run</label>
    </div>

    <div class="total-status" id="totalStatus">
        <span style="font-size:7px;opacity:.6">Total</span>
        <span style="font-size:7px;opacity:.6">Status</span>
        <span class="status-text">--</span>
    </div>
</div>

<!-- MAIN AREA -->
<div class="main-area">
    <!-- VIEWPORT -->
    <div class="viewport" id="viewport">
        <div class="zoom-info">🔍 <span id="zoomLevel">100</span>%</div>
        <div class="zoom-tools">
            <button onclick="zoomIn()">+</button>
            <button onclick="zoomOut()">-</button>
            <button onclick="zoomFit()">Fit</button>
        </div>
        <div class="image-mode" id="imageMode">Reference Image ▾</div>

        <div class="file-overlay" id="fileOverlay">
            <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="#7880a0" stroke-width="1.5"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>
            <span class="drop-text">Load Image or Drop File</span>
            <button onclick="document.getElementById('fileInput').click()">Select Image</button>
            <input type="file" id="fileInput" class="hidden" accept="image/*">
        </div>

        <canvas id="mainCanvas" class="hidden"></canvas>
    </div>

    <!-- RIGHT PANEL: MEASUREMENT SETTINGS -->
    <div class="right-panel" id="rightPanel">
        <div class="panel-header">
            <div class="close-btn"><span>←</span> <span>Close</span></div>
            <div style="font-size:15px;font-weight:700">Measurement Settings</div>
            <div class="delete-btns"><span>✕✕ Delete All</span> <span>✕ Delete</span></div>
        </div>

        <div class="panel-tabs">
            <div class="tab active" data-tab="basics" onclick="setTab('basics')">Basics</div>
            <div class="tab" data-tab="element" onclick="setTab('element')">Element</div>
            <div class="tab" data-tab="auxiliary" onclick="setTab('auxiliary')">Auxiliary</div>
            <div class="tab" data-tab="application" onclick="setTab('application')">Application</div>
            <div class="tab" data-tab="gdt" onclick="setTab('gdt')">Geometric<br>Tolerance</div>
        </div>

        <!-- BASICS TAB -->
        <div class="tab-content" id="tab-basics">
            <div class="section-label">Dimensioning</div>
            <div class="tool-grid">
                <div class="tool-card" id="tool-single" onclick="selectToolType('single_line')"><svg viewBox="0 0 36 36"><line x1="4" y1="8" x2="32" y2="8" stroke-width="2"/><line x1="4" y1="28" x2="32" y2="28" stroke-width="2"/><line x1="18" y1="8" x2="18" y2="28" stroke-width="1.5" stroke-dasharray="3"/><path d="M14 12l4-4 4 4M14 24l4 4 4-4"/></svg><span>Line to Line</span></div>
                <div class="tool-card" onclick="selectTool('LN-PT')"><svg viewBox="0 0 36 36"><line x1="4" y1="28" x2="32" y2="28" stroke-width="2"/><circle cx="18" cy="10" r="3" fill="var(--tool-icon)"/><line x1="18" y1="13" x2="18" y2="28" stroke-width="1.5" stroke-dasharray="3"/></svg><span>LN - PT</span></div>
                <div class="tool-card" onclick="selectTool('PT-PT')"><svg viewBox="0 0 36 36"><circle cx="8" cy="18" r="3" fill="var(--tool-icon)"/><circle cx="28" cy="18" r="3" fill="var(--tool-icon)"/><line x1="11" y1="18" x2="25" y2="18" stroke-width="1.5"/><path d="M13 14l-5 4 5 4M23 14l5 4-5 4"/></svg><span>PT - PT</span></div>
                <div class="tool-card" onclick="selectTool('CL-CL')"><svg viewBox="0 0 36 36"><circle cx="10" cy="18" r="7" stroke-width="1.5"/><circle cx="26" cy="18" r="7" stroke-width="1.5"/><line x1="10" y1="18" x2="26" y2="18" stroke-width="1.5" stroke-dasharray="3"/></svg><span>CL - CL</span></div>
                <div class="tool-card" onclick="selectTool('CL-LN')"><svg viewBox="0 0 36 36"><circle cx="18" cy="14" r="7" stroke-width="1.5"/><line x1="4" y1="30" x2="32" y2="30" stroke-width="2"/><line x1="18" y1="21" x2="18" y2="30" stroke-width="1.5" stroke-dasharray="3"/></svg><span>CL - LN</span></div>
                <div class="tool-card" onclick="selectTool('CL-PT')"><svg viewBox="0 0 36 36"><circle cx="14" cy="18" r="7" stroke-width="1.5"/><circle cx="28" cy="18" r="3" fill="var(--tool-icon)"/><line x1="21" y1="18" x2="25" y2="18" stroke-width="1.5" stroke-dasharray="3"/></svg><span>CL - PT</span></div>
                <div class="tool-card" onclick="selectTool('Circle')"><svg viewBox="0 0 36 36"><circle cx="18" cy="18" r="12" stroke-width="2"/><line x1="18" y1="6" x2="18" y2="30" stroke-width="1" stroke-dasharray="2"/><line x1="6" y1="18" x2="30" y2="18" stroke-width="1" stroke-dasharray="2"/></svg><span>Circle</span></div>
                <div class="tool-card" onclick="selectTool('Arc')"><svg viewBox="0 0 36 36"><path d="M8 28 Q18 2 28 28" stroke-width="2" fill="none"/></svg><span>Arc</span></div>
            </div>
            <div class="section-label">Diameter / Caliper</div>
            <div class="tool-grid" style="grid-template-columns:repeat(2,1fr)">
                <div class="tool-card" id="tool-diameter" onclick="selectToolType('diameter')"><svg viewBox="0 0 36 36"><circle cx="18" cy="18" r="12" stroke-width="2"/><line x1="6" y1="18" x2="30" y2="18" stroke-width="2"/><path d="M10 14l-4 4 4 4M26 14l4 4-4 4"/></svg><span>Diameter</span></div>
                <div class="tool-card" onclick="selectTool('Caliper')"><svg viewBox="0 0 36 36"><rect x="6" y="4" width="4" height="28" stroke-width="1.5"/><rect x="26" y="4" width="4" height="28" stroke-width="1.5"/><line x1="10" y1="18" x2="26" y2="18" stroke-width="1.5"/><path d="M12 14l-4 4 4 4M24 14l4 4-4 4"/></svg><span>Caliper</span></div>
            </div>
            <div class="section-label" style="display:flex;gap:0">
                <span style="flex:1">Angle</span><span style="flex:1">Position</span>
            </div>
            <div class="tool-grid" style="grid-template-columns:repeat(2,1fr)">
                <div class="tool-card" onclick="selectTool('Angle')"><svg viewBox="0 0 36 36"><line x1="4" y1="30" x2="32" y2="30" stroke-width="2"/><line x1="4" y1="30" x2="24" y2="6" stroke-width="2"/><path d="M12 30 Q12 24 16 22" stroke-width="1.5" fill="none"/></svg><span>Angle</span></div>
                <div class="tool-card" onclick="selectTool('Position')"><svg viewBox="0 0 36 36"><line x1="18" y1="4" x2="18" y2="32" stroke-width="1" stroke-dasharray="3"/><line x1="4" y1="18" x2="32" y2="18" stroke-width="1" stroke-dasharray="3"/><circle cx="24" cy="12" r="3" fill="var(--tool-icon)"/></svg><span>Point Position</span></div>
            </div>
            <div class="section-label">Automatic Measurement</div>
            <div class="tool-grid" style="grid-template-columns:repeat(2,1fr)">
                <div class="tool-card" onclick="autoMeasure()"><svg viewBox="0 0 36 36"><rect x="6" y="6" width="24" height="24" rx="4" stroke-width="1.5"/><circle cx="18" cy="18" r="6" stroke-width="1.5"/><path d="M18 12v-4M18 28v-4M12 18h-4M28 18h-4" stroke-width="1.5"/></svg><span>Automatic Measurement</span></div>
                <div class="tool-card" onclick="autoGenerate()"><svg viewBox="0 0 36 36"><rect x="6" y="6" width="24" height="24" rx="4" stroke-width="1.5"/><path d="M12 18l4 4 8-8" stroke-width="2.5"/></svg><span>Automatic Generation</span></div>
            </div>
        </div>

        <!-- ELEMENT TAB -->
        <div class="tab-content hidden" id="tab-element">
            <div class="section-label">Line / Circle</div>
            <div class="tool-grid">
                <div class="tool-card" onclick="selectTool('Line')"><svg viewBox="0 0 36 36"><line x1="4" y1="28" x2="32" y2="8" stroke-width="2.5"/></svg><span>Line</span></div>
                <div class="tool-card" onclick="selectTool('PeakLine')"><svg viewBox="0 0 36 36"><path d="M4 24 L10 16 L14 20 L18 8 L22 20 L26 16 L32 24" stroke-width="2" fill="none"/><line x1="4" y1="12" x2="32" y2="12" stroke-width="1.5" stroke-dasharray="3"/></svg><span>Peak Line</span></div>
                <div class="tool-card" onclick="selectTool('CenterLine')"><svg viewBox="0 0 36 36"><line x1="4" y1="10" x2="32" y2="10" stroke-width="1.5"/><line x1="4" y1="26" x2="32" y2="26" stroke-width="1.5"/><line x1="4" y1="18" x2="32" y2="18" stroke-width="2" stroke-dasharray="4 2"/></svg><span>Center Line</span></div>
                <div class="tool-card" onclick="selectTool('GaugeLine')"><svg viewBox="0 0 36 36"><line x1="4" y1="18" x2="32" y2="18" stroke-width="2.5"/><rect x="12" y="12" width="12" height="12" stroke-width="1" stroke-dasharray="2" fill="none"/></svg><span>Gauge Line</span></div>
                <div class="tool-card" onclick="selectTool('FitCircle')"><svg viewBox="0 0 36 36"><circle cx="18" cy="18" r="12" stroke-width="2"/></svg><span>Circle</span></div>
                <div class="tool-card" onclick="selectTool('FitArc')"><svg viewBox="0 0 36 36"><path d="M6 26 Q18 2 30 26" stroke-width="2" fill="none"/></svg><span>Arc</span></div>
                <div class="tool-card" onclick="selectTool('PeakCircle')"><svg viewBox="0 0 36 36"><circle cx="18" cy="18" r="12" stroke-width="1.5" stroke-dasharray="3"/><circle cx="18" cy="18" r="8" stroke-width="2"/></svg><span>Peak Circle</span></div>
                <div class="tool-card" onclick="selectTool('PeakArc')"><svg viewBox="0 0 36 36"><path d="M6 28 Q18 4 30 28" stroke-width="1.5" stroke-dasharray="3" fill="none"/><path d="M10 24 Q18 8 26 24" stroke-width="2" fill="none"/></svg><span>Peak Arc</span></div>
            </div>
            <div class="section-label">Point / Inflection</div>
            <div class="tool-grid">
                <div class="tool-card" onclick="selectTool('Point')"><svg viewBox="0 0 36 36"><circle cx="18" cy="18" r="4" fill="var(--tool-icon)"/><line x1="18" y1="4" x2="18" y2="14" stroke-width="1.5"/><line x1="18" y1="22" x2="18" y2="32" stroke-width="1.5"/></svg><span>Point</span></div>
                <div class="tool-card" onclick="selectTool('Rectangle')"><svg viewBox="0 0 36 36"><rect x="6" y="10" width="24" height="16" stroke-width="2"/><path d="M12 18 L16 14 L22 20 L28 12" stroke-width="1.5" fill="none"/></svg><span>Rectangle</span></div>
                <div class="tool-card" onclick="selectTool('CircleArcPt')"><svg viewBox="0 0 36 36"><circle cx="18" cy="18" r="10" stroke-width="1.5"/><circle cx="18" cy="8" r="2.5" fill="var(--tool-icon)"/><circle cx="18" cy="28" r="2.5" fill="var(--tool-icon)"/></svg><span>Circle/Arc</span></div>
                <div class="tool-card" onclick="selectTool('Inflection')"><svg viewBox="0 0 36 36"><path d="M4 28 Q12 28 18 18 Q24 8 32 8" stroke-width="2.5" fill="none"/><circle cx="18" cy="18" r="3" fill="var(--tool-icon)"/></svg><span>Inflection Point</span></div>
            </div>
            <div class="section-label">Pitch Element (Distance / Angle)</div>
            <div class="tool-grid">
                <div class="tool-card" onclick="selectTool('PitchDist')"><svg viewBox="0 0 36 36"><path d="M4 28 L8 18 L12 28 L16 18 L20 28 L24 18 L28 28 L32 18" stroke-width="2" fill="none"/></svg><span>Line (Dist)</span></div>
                <div class="tool-card" onclick="selectTool('PitchCircle')"><svg viewBox="0 0 36 36"><circle cx="8" cy="18" r="4" stroke-width="1.5"/><circle cx="18" cy="18" r="4" stroke-width="1.5"/><circle cx="28" cy="18" r="4" stroke-width="1.5"/></svg><span>Circle/Arc</span></div>
                <div class="tool-card" onclick="selectTool('PitchAngle')"><svg viewBox="0 0 36 36"><path d="M4 28 L8 18 L12 28 L16 18 L20 28 L24 18 L28 28 L32 18" stroke-width="2" fill="none"/><path d="M6 10 L16 14" stroke-width="1.5"/></svg><span>Line (Angle)</span></div>
                <div class="tool-card" onclick="selectTool('ContourExtract')"><svg viewBox="0 0 36 36"><path d="M8 28 L8 12 Q8 6 14 6 L22 6 Q28 6 28 12 L28 28" stroke-width="2.5" fill="none"/></svg><span>Contour Extraction</span></div>
            </div>
        </div>

        <!-- AUXILIARY TAB -->
        <div class="tab-content hidden" id="tab-auxiliary">
            <div class="section-label">Line / Circle</div>
            <div class="tool-grid">
                <div class="tool-card" onclick="selectTool('Bisector')"><svg viewBox="0 0 36 36"><line x1="4" y1="8" x2="32" y2="8" stroke-width="1.5"/><line x1="4" y1="28" x2="32" y2="28" stroke-width="1.5"/><line x1="4" y1="18" x2="32" y2="18" stroke-width="2" stroke-dasharray="4 2" stroke="var(--accent-cyan)"/></svg><span>Bisector</span></div>
                <div class="tool-card" onclick="selectTool('Perpendicular')"><svg viewBox="0 0 36 36"><line x1="4" y1="28" x2="32" y2="28" stroke-width="2"/><line x1="18" y1="28" x2="18" y2="6" stroke-width="2"/><rect x="18" y="22" width="6" height="6" stroke-width="1" fill="none"/></svg><span>Perpendicular</span></div>
                <div class="tool-card" onclick="selectTool('Parallel')"><svg viewBox="0 0 36 36"><line x1="4" y1="12" x2="32" y2="12" stroke-width="2"/><line x1="4" y1="24" x2="32" y2="24" stroke-width="2" stroke-dasharray="4 2" stroke="var(--accent-cyan)"/></svg><span>Parallel</span></div>
                <div class="tool-card" onclick="selectTool('Tangent')"><svg viewBox="0 0 36 36"><circle cx="18" cy="18" r="10" stroke-width="1.5"/><line x1="28" y1="18" x2="34" y2="8" stroke-width="2"/></svg><span>Tangent</span></div>
            </div>
            <div class="section-label">Point</div>
            <div class="tool-grid">
                <div class="tool-card" onclick="selectTool('Intersection')"><svg viewBox="0 0 36 36"><line x1="4" y1="4" x2="32" y2="32" stroke-width="1.5"/><line x1="4" y1="32" x2="32" y2="4" stroke-width="1.5"/><circle cx="18" cy="18" r="3" fill="var(--accent-red)"/></svg><span>Intersection</span></div>
                <div class="tool-card" onclick="selectTool('Midpoint')"><svg viewBox="0 0 36 36"><circle cx="6" cy="18" r="3" fill="var(--tool-icon)"/><circle cx="30" cy="18" r="3" fill="var(--tool-icon)"/><circle cx="18" cy="18" r="3" fill="var(--accent-cyan)"/><line x1="9" y1="18" x2="27" y2="18" stroke-width="1.5" stroke-dasharray="3"/></svg><span>Midpoint</span></div>
            </div>
        </div>

        <!-- APPLICATION TAB -->
        <div class="tab-content hidden" id="tab-application">
            <div class="section-label">Corner / Master Difference</div>
            <div class="tool-grid">
                <div class="tool-card" onclick="selectTool('CornerArc')"><svg viewBox="0 0 36 36"><line x1="4" y1="32" x2="4" y2="12" stroke-width="2"/><line x1="4" y1="32" x2="24" y2="32" stroke-width="2"/><path d="M4 20 Q4 32 16 32" stroke-width="2" fill="none" stroke="var(--accent-cyan)"/></svg><span>Corner Arc</span></div>
                <div class="tool-card" onclick="selectTool('Chamfer')"><svg viewBox="0 0 36 36"><line x1="4" y1="32" x2="4" y2="16" stroke-width="2"/><line x1="4" y1="16" x2="20" y2="32" stroke-width="2"/><line x1="20" y1="32" x2="32" y2="32" stroke-width="2"/></svg><span>Chamfer</span></div>
                <div class="tool-card" onclick="selectTool('AreaDiff')"><svg viewBox="0 0 36 36"><rect x="8" y="8" width="20" height="20" stroke-width="1.5" stroke-dasharray="3"/><text x="14" y="22" font-size="10" fill="var(--tool-icon)">mm²</text></svg><span>Area</span></div>
                <div class="tool-card" onclick="selectTool('ContourDiff')"><svg viewBox="0 0 36 36"><path d="M8 28 Q8 8 18 8 Q28 8 28 28" stroke-width="2" fill="none"/><path d="M10 28 Q10 12 18 12 Q26 12 26 28" stroke-width="1.5" stroke-dasharray="3" fill="none" stroke="var(--accent-red)"/></svg><span>Contour</span></div>
            </div>
            <div class="section-label">Thread / Specialized</div>
            <div class="tool-grid">
                <div class="tool-card" onclick="selectTool('Thread')"><svg viewBox="0 0 36 36"><path d="M8 6 L14 10 L8 14 L14 18 L8 22 L14 26 L8 30" stroke-width="2.5" fill="none"/><path d="M22 6 L28 10 L22 14 L28 18 L22 22 L28 26 L22 30" stroke-width="2.5" fill="none"/></svg><span>Thread</span></div>
                <div class="tool-card" onclick="selectTool('Gap')"><svg viewBox="0 0 36 36"><rect x="4" y="4" width="12" height="28" stroke-width="1.5"/><rect x="20" y="4" width="12" height="28" stroke-width="1.5"/><line x1="16" y1="18" x2="20" y2="18" stroke-width="2" stroke="var(--accent-cyan)"/></svg><span>Gap</span></div>
                <div class="tool-card" onclick="selectTool('Defect')"><svg viewBox="0 0 36 36"><line x1="4" y1="18" x2="32" y2="18" stroke-width="2"/><path d="M14 18 L16 12 L20 22 L22 18" stroke-width="2" fill="none" stroke="var(--accent-red)"/></svg><span>Defect Distance</span></div>
                <div class="tool-card" onclick="selectTool('Calc')"><svg viewBox="0 0 36 36"><text x="6" y="16" font-size="14" fill="var(--tool-icon)">x</text><text x="18" y="16" font-size="14" fill="var(--tool-icon)">÷</text><text x="6" y="30" font-size="14" fill="var(--tool-icon)">+</text><text x="18" y="30" font-size="14" fill="var(--tool-icon)">−</text></svg><span>Calc</span></div>
            </div>
        </div>

        <!-- GD&T TAB -->
        <div class="tab-content hidden" id="tab-gdt">
            <div class="section-label">Form</div>
            <div class="tool-grid" style="grid-template-columns:repeat(3,1fr)">
                <div class="tool-card" onclick="selectTool('Straightness')"><svg viewBox="0 0 36 36"><rect x="4" y="14" width="28" height="8" rx="2" stroke-width="2"/><line x1="8" y1="18" x2="28" y2="18" stroke-width="2"/></svg><span>Straightness</span></div>
                <div class="tool-card" onclick="selectTool('Roundness')"><svg viewBox="0 0 36 36"><rect x="4" y="4" width="28" height="28" rx="2" stroke-width="2"/><circle cx="18" cy="18" r="10" stroke-width="2"/></svg><span>Roundness</span></div>
                <div class="tool-card" onclick="selectTool('Profile')"><svg viewBox="0 0 36 36"><rect x="4" y="4" width="28" height="28" rx="2" stroke-width="2"/><path d="M8 24 Q18 8 28 24" stroke-width="2" fill="none"/></svg><span>Profile</span></div>
            </div>
            <div class="section-label">Location / Orientation</div>
            <div class="tool-grid" style="grid-template-columns:repeat(2,1fr)">
                <div class="tool-card" onclick="selectTool('Concentricity')"><svg viewBox="0 0 36 36"><rect x="4" y="4" width="28" height="28" rx="2" stroke-width="2"/><circle cx="18" cy="18" r="10" stroke-width="1.5"/><circle cx="18" cy="18" r="4" stroke-width="1.5"/><circle cx="18" cy="18" r="1.5" fill="var(--tool-icon)"/></svg><span>Concentricity</span></div>
                <div class="tool-card" onclick="selectTool('Squareness')"><svg viewBox="0 0 36 36"><rect x="4" y="4" width="28" height="28" rx="2" stroke-width="2"/><line x1="18" y1="8" x2="18" y2="28" stroke-width="2.5"/><line x1="8" y1="28" x2="28" y2="28" stroke-width="1.5" stroke-dasharray="3"/></svg><span>Squareness</span></div>
            </div>
            <div class="tool-grid" style="grid-template-columns:repeat(2,1fr);padding-top:0">
                <div class="tool-card" onclick="selectTool('Parallelism')"><svg viewBox="0 0 36 36"><rect x="4" y="4" width="28" height="28" rx="2" stroke-width="2"/><line x1="8" y1="14" x2="28" y2="14" stroke-width="2"/><line x1="8" y1="22" x2="28" y2="22" stroke-width="2"/></svg><span>Parallelism</span></div>
            </div>
        </div>

        <!-- MEASUREMENT RESULTS LIST -->
        <div class="measurement-list" id="measurementList"></div>
    </div>
</div>

<!-- BOTTOM BAR -->
<div class="bottombar">
    <div class="icons">
        <svg viewBox="0 0 24 24"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>
        <svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="3"/></svg>
        <svg viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>
    </div>
    <div class="total-label" id="bottomStatus">Total: --</div>
</div>

<script>
// ═══════════════ STATE ═══════════════
let currentImage = null;
let isRunMode = false;
let activeToolType = 'diameter';
let measurements = [];
let zoomScale = 1.0;
let isDrawing = false;
let startX, startY;
const canvas = document.getElementById('mainCanvas');
const ctx = canvas.getContext('2d');

// ═══════════════ INTERACTIVE DRAWING ═══════════════
canvas.addEventListener('mousedown', (e) => {
    if (isRunMode) return;
    isDrawing = true;
    const rect = canvas.getBoundingClientRect();
    startX = (e.clientX - rect.left) / zoomScale;
    startY = (e.clientY - rect.top) / zoomScale;
});

canvas.addEventListener('mousemove', (e) => {
    if (!isDrawing) return;
    const rect = canvas.getBoundingClientRect();
    const currX = (e.clientX - rect.left) / zoomScale;
    const currY = (e.clientY - rect.top) / zoomScale;
    
    renderViewport();
    ctx.strokeStyle = '#00e5ff';
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 5]);
    ctx.strokeRect(startX, startY, currX - startX, currY - startY);
    ctx.setLineDash([]);
});

canvas.addEventListener('mouseup', async (e) => {
    if (!isDrawing) return;
    isDrawing = false;
    const rect = canvas.getBoundingClientRect();
    const endX = (e.clientX - rect.left) / zoomScale;
    const endY = (e.clientY - rect.top) / zoomScale;
    
    const roi = {
        x: Math.min(startX, endX),
        y: Math.min(startY, endY),
        w: Math.abs(endX - startX),
        h: Math.abs(endY - startY)
    };
    
    if (roi.w > 10 && roi.h > 10) {
        console.log("Defining Tool ROI:", roi);
        await registerTool(roi);
    }
});

async function registerTool(roi) {
    const name = prompt("Enter Tool Name (e.g. DIA_NEW):", "DIA_" + (measurements.length + 1));
    if (!name) return;
    
    const res = await fetch('/add_tool', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ name: name, type: activeToolType, roi: roi })
    });
    const d = await res.json();
    if (d.status === 'success') {
        alert("Tool '" + name + "' anchored to bolt datum!");
        autoMeasure();
    }
}

// ═══════════════ MODE TOGGLE ═══════════════
function toggleMode() {
    isRunMode = !isRunMode;
    const toggle = document.getElementById('modeToggle');
    toggle.classList.toggle('run-mode', isRunMode);
    document.getElementById('lblSetup').classList.toggle('active', !isRunMode);
    document.getElementById('lblRun').classList.toggle('active', isRunMode);
    
    const ts = document.getElementById('totalStatus');
    if (isRunMode) {
        ts.querySelector('.status-text').textContent = 'AUTO';
        autoMeasure();
    } else {
        ts.querySelector('.status-text').textContent = '--';
    }
}

// ═══════════════ IMAGE LOADING ═══════════════
document.getElementById('fileInput').addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (ev) => {
        const img = new Image();
        img.onload = () => {
            currentImage = img;
            canvas.width = img.width;
            canvas.height = img.height;
            canvas.classList.remove('hidden');
            document.getElementById('fileOverlay').classList.add('hidden');
            renderViewport();
            analyzeImage(ev.target.result, file.name);
        };
        img.src = ev.target.result;
    };
    reader.readAsDataURL(file);
});

// ═══════════════ VIEWPORT RENDERING ═══════════════
function renderViewport() {
    if (!currentImage) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(currentImage, 0, 0);
}

// ═══════════════ ANALYSIS ═══════════════
async function analyzeImage(dataUrl, filename) {
    try {
        const res = await fetch('/analyze', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({image: dataUrl, filename: filename})
        });
        const d = await res.json();
        if (d.status === 'success') {
            const ts = document.getElementById('totalStatus');
            ts.className = 'total-status ' + (d.passed ? 'pass' : 'fail');
            ts.querySelector('.status-text').textContent = d.passed ? 'PASS' : 'FAIL';
            
            document.getElementById('bottomStatus').textContent = 'VERDICT: ' + (d.passed ? 'PASS' : 'FAIL');
            document.getElementById('bottomStatus').className = 'total-label ' + (d.passed ? 'pass' : 'fail');

            const list = document.getElementById('measurementList');
            list.innerHTML = '';
            if (d.measurements) {
                measurements = d.measurements; // Update local state
                d.measurements.forEach(m => {
                    const el = document.createElement('div');
                    el.className = 'measurement-item';
                    el.innerHTML = `
                        <span class="idx">[${m.index}]</span>
                        <span class="name">${m.name}</span>
                        <span class="value ${m.status === 'FAIL' ? 'fail' : ''}">${m.value.toFixed(3)}</span>
                        <span class="unit">${m.unit}</span>
                    `;
                    list.appendChild(el);
                });
            }

            if (d.case_name) {
                const reportImg = new Image();
                reportImg.onload = () => {
                    currentImage = reportImg;
                    renderViewport();
                };
                reportImg.src = '/output/' + d.case_name + '/scientific_report.jpg?' + Date.now();
            }
        } else {
            console.error('Analysis error:', d.message);
        }
    } catch(e) {
        console.error('Connection error:', e);
    }
}

function autoMeasure() {
    if (currentImage) {
        // Re-analyze current frame to update tools
        const dataUrl = canvas.toDataURL('image/jpeg');
        analyzeImage(dataUrl, 'live_calibration.jpg');
    }
}

// ═══════════════ TABS ═══════════════
function setTab(tabName) {
    document.querySelectorAll('.panel-tabs .tab').forEach(t => t.classList.remove('active'));
    document.querySelector(`.tab[data-tab="${tabName}"]`).classList.add('active');
    document.querySelectorAll('.tab-content').forEach(c => c.classList.add('hidden'));
    document.getElementById('tab-' + tabName).classList.remove('hidden');
}

function selectToolType(type) {
    activeToolType = type;
    document.querySelectorAll('.tool-card').forEach(c => c.classList.remove('selected'));
    const id = type === 'single_line' ? 'tool-single' : 'tool-diameter';
    const el = document.getElementById(id);
    if(el) el.classList.add('selected');
}

function setToolbarTab(name) {
    document.querySelectorAll('.tool-section').forEach(s => s.classList.remove('active'));
    event.currentTarget.classList.add('active');
}

// ═══════════════ ZOOM ═══════════════
function zoomIn() { zoomScale = Math.min(4, zoomScale * 1.25); applyZoom(); }
function zoomOut() { zoomScale = Math.max(0.25, zoomScale / 1.25); applyZoom(); }
function zoomFit() { zoomScale = 1.0; applyZoom(); }
function applyZoom() {
    canvas.style.transform = `scale(${zoomScale})`;
    document.getElementById('zoomLevel').textContent = Math.round(zoomScale * 100);
}

// ═══════════════ DRAG & DROP ═══════════════
const vp = document.getElementById('viewport');
vp.addEventListener('dragover', e => { e.preventDefault(); vp.style.borderColor = 'var(--accent-cyan)'; });
vp.addEventListener('dragleave', () => { vp.style.borderColor = ''; });
vp.addEventListener('drop', e => {
    e.preventDefault(); vp.style.borderColor = '';
    const file = e.dataTransfer.files[0];
    if (file) {
        const input = document.getElementById('fileInput');
        const dt = new DataTransfer(); dt.items.add(file);
        input.files = dt.files;
        input.dispatchEvent(new Event('change'));
    }
});
</script>
</body>
</html>"""


if __name__ == '__main__':
    PORT = 5007
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("", PORT), NavigatorHandler) as httpd:
        print(f"🔬 TM-X Navigator Server listening on port {PORT}")
        print(f"   Open http://localhost:{PORT} in your browser")
        httpd.serve_forever()
