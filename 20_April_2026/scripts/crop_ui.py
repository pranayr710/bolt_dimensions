import os
import json
import http.server
import socketserver
import cv2
import numpy as np
import urllib.parse
import base64
from datetime import datetime

"""
Metrology Editor Supremo (v6.1)
==============================
Alpha-Masked Template Generation.
"""

# --- CONFIGURATION ---
PORT = 8080
BASE_DIR = "/Users/pradhumnarahatkar/aqc/latest/bolt_dimensions_bkp/20_April_2026/outputs"
os.makedirs(BASE_DIR, exist_ok=True)

class MetrologyHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        parsed_path = urllib.parse.urlparse(self.path)
        if parsed_path.path == '/':
            self.send_response(200); self.send_header('Content-type', 'text/html'); self.end_headers()
            self.wfile.write(HTML_CONTENT.encode())
        elif parsed_path.path == '/list_files':
            files = []
            for root, dirs, filenames in os.walk(BASE_DIR):
                for f in filenames:
                    if f.lower().endswith(('.png', '.jpg', '.bmp')) and not "_cropped" in f:
                        files.append(os.path.relpath(os.path.join(root, f), BASE_DIR))
            self.send_response(200); self.send_header('Content-type', 'application/json'); self.end_headers()
            self.wfile.write(json.dumps(sorted(files)).encode())
        elif parsed_path.path == '/get_image':
            query = urllib.parse.parse_qs(parsed_path.query)
            file_path = os.path.join(BASE_DIR, query.get('path', [""])[0])
            if os.path.exists(file_path):
                self.send_response(200); self.send_header('Content-type', 'image/png'); self.end_headers()
                img = cv2.imread(file_path)
                _, buffer = cv2.imencode('.png', img)
                self.wfile.write(buffer.tobytes())
            else: self.send_error(404)
        elif parsed_path.path == '/auto_detect':
            query = urllib.parse.parse_qs(parsed_path.query)
            file_path = os.path.join(BASE_DIR, query.get('path', [""])[0])
            if os.path.exists(file_path):
                img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
                _, thresh = cv2.threshold(img, 180, 255, cv2.THRESH_BINARY_INV)
                coords = cv2.findNonZero(thresh)
                if coords is not None:
                    x, y, w, h = cv2.boundingRect(coords)
                    bbox = {"x": int(x-20), "y": int(y-20), "width": int(w+40), "height": int(h+40)}
                    self.send_response(200); self.send_header('Content-type', 'application/json'); self.end_headers()
                    self.wfile.write(json.dumps(bbox).encode())
                else: self.send_error(404)
            else: self.send_error(404)
        else: super().do_GET()

    def do_POST(self):
        if self.path == '/save_crop':
            content_length = int(self.headers['Content-Length'])
            data = json.loads(self.rfile.read(content_length).decode('utf-8'))
            
            if 'image_base64' in data:
                img_data = base64.b64decode(data['image_base64'].split(',')[1])
                img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_UNCHANGED)
                source_path = os.path.join(BASE_DIR, data.get('filename', 'upload.png'))
                cv2.imwrite(source_path, img)
            else:
                source_path = os.path.join(BASE_DIR, data['source_path'])
                img = cv2.imread(source_path, cv2.IMREAD_UNCHANGED)
            
            if img is None: self.send_error(404); return
            
            x, y, w, h = int(data['x']), int(data['y']), int(data['width']), int(data['height'])
            img_h, img_w = img.shape[:2]
            x, y = max(0, x), max(0, y)
            w, h = min(w, img_w - x), min(h, img_h - y)
            cropped = img[y:y+h, x:x+w]
            
            # --- METROLOGY ALPHA MASKING ---
            gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY) if len(cropped.shape)==3 else cropped
            _, mask = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)
            
            if cropped.shape[2] == 3:
                bgra = cv2.cvtColor(cropped, cv2.COLOR_BGR2BGRA)
            else:
                bgra = cv2.cvtColor(cv2.cvtColor(cropped, cv2.COLOR_GRAY2BGR), cv2.COLOR_BGR2BGRA)
            
            bgra[:, :, 3] = mask
            
            out_name = os.path.basename(source_path).replace('.', '_cropped.')
            if not out_name.endswith('.png'): out_name += '.png'
            out_path = os.path.join(BASE_DIR, out_name)
            cv2.imwrite(out_path, bgra)
            
            self.send_response(200); self.send_header('Content-type', 'application/json'); self.end_headers()
            self.wfile.write(json.dumps({"status": "success", "path": out_path}).encode())

HTML_CONTENT = """
<!DOCTYPE html>
<html>
<head>
    <title>Metrology Editor Supremo</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/cropperjs/1.5.13/cropper.min.css">
    <script src="https://cdnjs.cloudflare.com/ajax/libs/cropperjs/1.5.13/cropper.min.js"></script>
    <style>
        body { background: #020617; color: white; display: flex; height: 100vh; overflow: hidden; font-family: 'Inter', sans-serif; }
        .sidebar { background: #0f172a; border-right: 1px solid #1e293b; }
        .workspace { flex: 1; display: flex; flex-direction: column; background: #000; position: relative; }
        .img-container { flex: 1; position: relative; width: 100%; height: 100%; overflow: hidden; }
        #mainImage { max-width: 100%; }
        ::-webkit-scrollbar { width: 4px; }
        ::-webkit-scrollbar-thumb { background: #334155; }
    </style>
</head>
<body class="antialiased">
    <div class="sidebar w-72 flex flex-col p-6 overflow-hidden">
        <h1 class="text-xl font-bold mb-8 text-blue-500 tracking-tight">Metrology Console</h1>
        <button id="uploadBtn" class="w-full mb-6 py-4 bg-blue-600 hover:bg-blue-500 rounded-2xl text-xs font-bold uppercase tracking-widest transition-all shadow-lg active:scale-95">Import New Image</button>
        <input type="file" id="fileInput" class="hidden" accept="image/*,.bmp">
        <div class="mb-4 text-[10px] uppercase tracking-widest text-slate-500 font-bold">Workspace Disk Browser</div>
        <div id="fileList" class="flex-1 overflow-y-auto space-y-1 pb-10"></div>
    </div>
    <div class="workspace">
        <div class="bg-slate-900 border-b border-slate-800 p-4 flex justify-between items-center z-50">
            <div class="text-xs font-mono text-slate-400 truncate max-w-sm" id="filenameLabel">NO IMAGE ACTIVE</div>
            <div class="flex gap-2">
                <button onclick="cropper.zoom(0.1)" class="p-2.5 bg-slate-800 rounded-lg hover:bg-slate-700">Zoom In</button>
                <button onclick="cropper.zoom(-0.1)" class="p-2.5 bg-slate-800 rounded-lg hover:bg-slate-700">Zoom Out</button>
                <button id="autoDetect" class="p-2.5 bg-indigo-600 rounded-lg hover:bg-indigo-500 text-xs font-bold px-4">AUTO-DETECT BOLT</button>
            </div>
        </div>
        <div class="img-container">
            <img id="mainImage" class="hidden">
        </div>
        <div class="p-8 bg-slate-900/90 border-t border-slate-800 flex justify-between items-center z-50 backdrop-blur-3xl">
            <div id="stats" class="font-mono text-xs text-slate-500">ROI: Ready for pattern definition</div>
            <button id="saveBtn" class="bg-blue-600 hover:bg-blue-500 px-12 py-4 rounded-2xl font-black text-xs uppercase tracking-widest disabled:opacity-30 shadow-2xl transition-all">Extract Masked Pattern</button>
        </div>
    </div>
    <script>
        let cropper = null; let currentPath = ""; let currentMode = "disk"; let upload64 = "";
        async function updateFileList() {
            const r = await fetch('/list_files'); const files = await r.json();
            document.getElementById('fileList').innerHTML = files.map(f => `
                <div onclick="openFile('${f}')" class="p-3 text-xs cursor-pointer rounded-xl hover:bg-white/5 transition-all truncate border border-transparent ${f==currentPath?'bg-blue-600/10 text-blue-400 font-bold border-blue-500/20' : 'text-slate-500'}">
                    ${f.split('/').pop()}
                </div>`).join('');
        }
        function openFile(path) {
            currentPath = path; currentMode = "disk";
            initLoader(`/get_image?path=${encodeURIComponent(path)}`, path);
        }
        document.getElementById('uploadBtn').onclick = () => document.getElementById('fileInput').click();
        document.getElementById('fileInput').onchange = (e) => {
            const f = e.target.files[0]; if (!f) return;
            const r = new FileReader(); r.onload = (ev) => {
                upload64 = ev.target.result; currentMode = "upload";
                initLoader(upload64, f.name);
            }; r.readAsDataURL(f);
        }
        function initLoader(src, name) {
            const img = document.getElementById('mainImage');
            img.src = src; img.classList.remove('hidden');
            document.getElementById('filenameLabel').innerText = name.toUpperCase();
            img.onload = () => {
                if (cropper) cropper.destroy();
                cropper = new Cropper(img, {
                    viewMode: 1, autoCropArea: 0.1, dragMode: 'move', zoomable: true, wheelZoomRatio: 0.05, background: false,  
                    crop(e) {
                        const d = e.detail;
                        document.getElementById('stats').innerText = `ROI: ${Math.round(d.width)}x${Math.round(d.height)} px @ (${Math.round(d.x)},${Math.round(d.y)})`;
                    }
                });
            };
            updateFileList();
        }
        document.getElementById('autoDetect').onclick = async () => {
            if (currentMode !== "disk") return;
            const r = await fetch(`/auto_detect?path=${encodeURIComponent(currentPath)}`);
            if (r.ok) { const b = await r.json(); cropper.setData(b); }
        }
        document.getElementById('saveBtn').onclick = async () => {
            const d = cropper.getData(); const b = document.getElementById('saveBtn');
            b.innerText = "EXTRACTING..."; b.disabled = true;
            const payload = { x: Math.round(d.x), y: Math.round(d.y), width: Math.round(d.width), height: Math.round(d.height) };
            if (currentMode === "disk") payload.source_path = currentPath;
            else { payload.image_base64 = upload64; payload.filename = "upload.png"; }
            const r = await fetch('/save_crop', { method: 'POST', body: JSON.stringify(payload) });
            if (r.ok) { b.innerText = "SUCCESS!"; b.classList.replace('bg-blue-600', 'bg-green-600'); setTimeout(() => window.location.reload(), 1200); }
        }
        updateFileList();
    </script>
</body>
</html>
"""

if __name__ == "__main__":
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("", PORT), MetrologyHandler) as httpd:
        print(f"\\n🔥 Metrology Console Supremo: http://localhost:{PORT}")
        httpd.serve_forever()