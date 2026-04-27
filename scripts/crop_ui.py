import os
import cv2
import numpy as np
import base64
import http.server
import socketserver
import json
import urllib.parse
from datetime import datetime

"""
Metrology Editor V6.2 — Industrial Robust Edition
================================================
Refactor: Switched from Flask to http.server for 100% compatibility 
          with the industrial Python environment (no dependencies).
Purpose:
  Allows the operator to precisely select the 'Golden Pattern' (the bolt features)
  and mask out the background to create a .png template with an alpha channel.
"""

# Industrial Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
OUTPUT_FOLDER = os.path.join(BASE_DIR, 'scripts', 'output')

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

class MetrologyHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        # Redirect logs to industrial audit trails if needed
        print(f"[{datetime.now()}] EDITOR_LOG: " + (format % args))

    def do_GET(self):
        # 1. Main UI
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html')
            self.end_headers()
            
            # Dynamic File Listing (Manual Template replacement)
            files = sorted([f for f in os.listdir(UPLOAD_FOLDER) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
            file_options = "".join([f'<option value="{f}">{f}</option>' for f in files])
            
            html = HTML_TEMPLATE.replace('{% for file in files %}', '').replace('{% endfor %}', '').replace('<option value="{{ file }}">{{ file }}</option>', file_options)
            self.wfile.write(html.encode('utf-8'))

        # 2. Upload Serving (Fixing 404s)
        elif self.path.startswith('/uploads/'):
            filename = urllib.parse.unquote(self.path.partition('/uploads/')[-1])
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            
            if os.path.exists(filepath):
                # Standard mime detection
                ext = os.path.splitext(filename)[1].lower()
                mime = "image/png" if ext == ".png" else "image/bmp" if ext == ".bmp" else "image/jpeg"
                
                self.send_response(200)
                self.send_header('Content-type', mime)
                self.end_headers()
                with open(filepath, 'rb') as f:
                    self.wfile.write(f.read())
            else:
                self.send_error(404, f"File not found: {filename}")

        else:
            # Fallback to standard SimpleHTTPRequestHandler if needed
            super().do_GET()

    def do_POST(self):
        if self.path == '/save_template':
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            
            try:
                data = json.loads(post_data.decode('utf-8'))
                filename = data['filename']
                rect = data['rect']
                
                img_path = os.path.join(UPLOAD_FOLDER, filename)
                img = cv2.imread(img_path)
                
                if img is None:
                    response = {"status": "error", "message": f"Failed to load image at {img_path}"}
                else:
                    x, y, w, h = int(rect['x']), int(rect['y']), int(rect['w']), int(rect['h'])
                    cropped = img[y:y+h, x:x+w]
                    
                    # Convert to 4-channel (Alpha Masking)
                    tmp = cv2.cvtColor(cropped, cv2.COLOR_BGR2BGRA)
                    
                    out_path = os.path.join(OUTPUT_FOLDER, "upload_cropped.png")
                    cv2.imwrite(out_path, tmp)

                    # Save measurement config relative to template
                    dims = data.get('dimensions', [])
                    config_dims = []
                    for d in dims:
                        config_dims.append({
                            "name": d["name"],
                            "x1": float(d["x1"] - x),
                            "y1": float(d["y1"] - y),
                            "x2": float(d["x2"] - x),
                            "y2": float(d["y2"] - y)
                        })
                    
                    config_path = os.path.join(OUTPUT_FOLDER, "measurement_config.json")
                    with open(config_path, "w") as f:
                        json.dump(config_dims, f, indent=2)

                    response = {"status": "success", "path": out_path, "config": config_path}
            except Exception as e:
                response = {"status": "error", "message": str(e)}

            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(response).encode('utf-8'))

HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Station-1 | Metrology Editor</title>
    <style>
        :root { --p-accent: #00ff88; --p-bg: #0f172a; }
        body { font-family: 'Inter', sans-serif; background: var(--p-bg); color: white; margin: 0; display: flex; flex-direction: column; height: 100vh; overflow: hidden; }
        header { background: #1e293b; padding: 1rem 2rem; display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #334155; }
        .main-container { display: flex; flex: 1; overflow: hidden; }
        .sidebar { width: 320px; background: #1e293b; border-right: 1px solid #334155; padding: 1.5rem; display: flex; flex-direction: column; gap: 1.5rem; }
        .canvas-area { flex: 1; position: relative; overflow: auto; display: flex; justify-content: center; align-items: center; background: #020617; }
        canvas { border: 1px solid #334155; cursor: crosshair; image-rendering: pixelated; box-shadow: 0 0 50px rgba(0,0,0,0.5); }
        .btn { background: #334155; color: white; border: none; padding: 0.75rem 1rem; border-radius: 6px; cursor: pointer; transition: all 0.2s; font-weight: 600; text-align: center; }
        .btn:hover { background: #475569; }
        .btn-primary { background: #0ea5e9; color: white; }
        .btn-primary:hover { background: #38bdf8; }
        .btn-accent { background: var(--p-accent); color: #020617; }
        .btn-accent:hover { opacity: 0.9; }
        .status { padding: 1rem; background: #020617; border-radius: 6px; font-size: 0.85rem; font-family: monospace; }
        .tool-box { display: grid; grid-template-columns: 1fr 1fr; gap: 0.5rem; }
        .label { font-size: 0.75rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.5rem; }
    </style>
</head>
<body>
    <header>
        <div style="display:flex; align-items:center; gap: 1rem;">
            <div style="width:12px; height:24px; background:var(--p-accent); border-radius:3px;"></div>
            <h2 style="margin: 0; font-size: 1.2rem; letter-spacing: -0.02em;">STATION-1 <span style="font-weight:300; opacity:0.6;">METROLOGY EDITOR</span></h2>
        </div>
        <div id="file-name" style="font-family:monospace; color:var(--p-accent);">No image selected</div>
    </header>

    <div class="main-container">
        <div class="sidebar">
            <div>
                <div class="label">Files in Uploads</div>
                <select id="file-select" style="width: 100%; background: #0f172a; color: white; border: 1px solid #334155; padding: 0.5rem; border-radius: 4px; margin-bottom: 0.5rem;">
                    <option value="{{ file }}">{{ file }}</option>
                </select>
                <button onclick="loadImage()" class="btn btn-primary" style="width: 100%;">Load Sample</button>
            </div>

            <div>
                <div class="label">Editor Actions</div>
                <div class="tool-box">
                    <button onclick="setTool('rect')" class="btn">Rectangle (Mask)</button>
                    <button onclick="setTool('line')" class="btn">Dimension Line</button>
                    <button onclick="resetCrop()" class="btn" style="grid-column: span 2;">Reset All</button>
                </div>
            </div>

            <div style="margin-top: auto;">
                <div class="label">Template Output</div>
                <button onclick="saveTemplate()" class="btn btn-accent" style="width: 100%; font-size: 1.1rem; padding: 1rem;">GENERATE TEMPLATE</button>
                <div id="status-log" class="status" style="margin-top: 1rem;">Ready...</div>
            </div>
        </div>

        <div class="canvas-area" id="canvas-wrapper">
            <canvas id="editor-canvas"></canvas>
        </div>
    </div>

    <script>
        const canvas = document.getElementById('editor-canvas');
        const ctx = canvas.getContext('2d');
        let img = new Image();
        let startX, startY, endX, endY;
        let isDrawing = false;
        let cropRect = null;
        let activeTool = 'rect';
        let dimensions = [];

        function setTool(tool) {
            activeTool = tool;
            log("Tool set to: " + tool);
        }

        function log(msg) { document.getElementById('status-log').innerText = msg; }

        function loadImage() {
            const filename = document.getElementById('file-select').value;
            img.onload = function() {
                canvas.width = img.width;
                canvas.height = img.height;
                ctx.drawImage(img, 0, 0);
                log("Image loaded: " + img.width + "x" + img.height);
                document.getElementById('file-name').innerText = filename;
                resetCrop();
            };
            img.src = '/uploads/' + filename;
        }

        canvas.onmousedown = (e) => {
            const rect = canvas.getBoundingClientRect();
            startX = (e.clientX - rect.left) * (canvas.width / rect.width);
            startY = (e.clientY - rect.top) * (canvas.height / rect.height);
            isDrawing = true;
        };

        canvas.onmousemove = (e) => {
            if (!isDrawing) return;
            const rect = canvas.getBoundingClientRect();
            endX = (e.clientX - rect.left) * (canvas.width / rect.width);
            endY = (e.clientY - rect.top) * (canvas.height / rect.height);
            draw();
        };

        canvas.onmouseup = () => {
            if (!isDrawing) return;
            isDrawing = false;
            if (activeTool === 'rect') {
                cropRect = { x: Math.min(startX, endX), y: Math.min(startY, endY), w: Math.abs(startX - endX), h: Math.abs(startY - endY) };
                log("Crop selection: " + Math.round(cropRect.w) + "x" + Math.round(cropRect.h));
            } else if (activeTool === 'line') {
                let name = prompt("Enter dimension name (e.g., 'Total Length'):", "Dim_" + (dimensions.length + 1));
                if (name) {
                    dimensions.push({ name: name, x1: startX, y1: startY, x2: endX, y2: endY });
                    log("Added dimension: " + name);
                }
            }
            draw();
        };

        function draw() {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            ctx.drawImage(img, 0, 0);
            
            // Draw dimmed background
            ctx.fillStyle = 'rgba(0,0,0,0.6)';
            ctx.fillRect(0, 0, canvas.width, canvas.height);
            
            // Cut out the selected area
            if (activeTool === 'rect' && isDrawing || cropRect) {
                const x = (activeTool === 'rect' && isDrawing) ? Math.min(startX, endX) : cropRect.x;
                const y = (activeTool === 'rect' && isDrawing) ? Math.min(startY, endY) : cropRect.y;
                const w = (activeTool === 'rect' && isDrawing) ? Math.abs(startX - endX) : cropRect.w;
                const h = (activeTool === 'rect' && isDrawing) ? Math.abs(startY - endY) : cropRect.h;
                
                ctx.save();
                ctx.beginPath();
                ctx.rect(x, y, w, h);
                ctx.clip();
                ctx.drawImage(img, 0, 0);
                ctx.restore();
                
                ctx.strokeStyle = '#00ff88';
                ctx.lineWidth = 2;
                ctx.strokeRect(x, y, w, h);
            } else if (cropRect) {
                ctx.save();
                ctx.beginPath();
                ctx.rect(cropRect.x, cropRect.y, cropRect.w, cropRect.h);
                ctx.clip();
                ctx.drawImage(img, 0, 0);
                ctx.restore();
                ctx.strokeStyle = '#00ff88';
                ctx.lineWidth = 2;
                ctx.strokeRect(cropRect.x, cropRect.y, cropRect.w, cropRect.h);
            }
            
            // Draw dimensions
            dimensions.forEach(d => {
                ctx.strokeStyle = '#ffcc00';
                ctx.lineWidth = 3;
                ctx.beginPath();
                ctx.moveTo(d.x1, d.y1);
                ctx.lineTo(d.x2, d.y2);
                ctx.stroke();
                
                ctx.fillStyle = 'white';
                ctx.font = '24px Inter, sans-serif';
                ctx.fillText(d.name, (d.x1 + d.x2)/2, (d.y1 + d.y2)/2 - 10);
            });
            
            if (activeTool === 'line' && isDrawing) {
                ctx.strokeStyle = '#ffcc00';
                ctx.lineWidth = 3;
                ctx.beginPath();
                ctx.moveTo(startX, startY);
                ctx.lineTo(endX, endY);
                ctx.stroke();
            }
        }

        function resetCrop() {
            cropRect = null;
            dimensions = [];
            draw();
            log("Editor reset");
        }

        async function saveTemplate() {
            if (!cropRect) { alert("Please select a region first!"); return; }
            log("Processing template...");
            
            const response = await fetch('/save_template', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    filename: document.getElementById('file-select').value,
                    rect: cropRect,
                    dimensions: dimensions
                })
            });
            const data = await response.json();
            if (data.status === 'success') {
                log("TEMPLATE SAVED: " + data.path);
            } else {
                log("ERROR: " + data.message);
            }
        }

        window.onload = loadImage;
    </script>
</body>
</html>
"""

if __name__ == '__main__':
    PORT = 5006
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("", PORT), MetrologyHandler) as httpd:
        print(f"🚀 Metrology Editor listening on http://localhost:{PORT}")
        httpd.serve_forever()