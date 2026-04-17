import os
import json
import numpy as np
import cv2
import base64
import http.server
import socketserver
from io import BytesIO

# --- REUSABLE ANALYSIS LOGIC ---
def process_bolt_image(img_path, original_filename, output_root):
    case_name = os.path.splitext(original_filename)[0]
    output_folder = os.path.join(output_root, case_name)
    if not os.path.exists(output_folder): os.makedirs(output_folder)
    
    # 1. Extract Boundary
    img = cv2.imread(img_path)
    if img is None: return {"status": "error", "message": "Invalid image data"}
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours: return {"status": "error", "message": "No bolt detected"}
    
    bolt_cnt = max(contours, key=cv2.contourArea)
    pts = np.array([[pt[0][0], pt[0][1]] for pt in bolt_cnt])
    
    # 2. Analyze Segments (Exact duplicate of final_tuning_v2.py)
    min_x, max_x = np.min(pts[:, 0]), np.max(pts[:, 0])
    min_x_idx, max_x_idx = np.argmin(pts[:, 0]), np.argmax(pts[:, 0])
    if min_x_idx < max_x_idx:
        h1, h2 = pts[min_x_idx:max_x_idx+1], np.vstack((pts[max_x_idx:], pts[:min_x_idx+1]))
    else:
        h1, h2 = pts[max_x_idx:min_x_idx+1], np.vstack((pts[min_x_idx:], pts[:max_x_idx+1]))
    t_h, b_h = (h1, h2) if np.mean(h1[:, 1]) < np.mean(h2[:, 1]) else (h2, h1)
    
    x_range = np.arange(int(min_x), int(max_x) + 1)
    def interp_h(h):
        s = h[np.argsort(h[:, 0])]
        ux, idx = np.unique(s[:, 0], return_index=True)
        return np.interp(x_range, ux, s[idx, 1])
    yt, yb = interp_h(t_h), interp_h(b_h)
    
    window, look_dist = 5, 60
    vars_raw = []
    for i in range(len(x_range) - window):
        vars_raw.append((np.std(yt[i:i+window]) + np.std(yb[i:i+window])) / 2)
    vars_raw = np.array(vars_raw)
    
    p1 = int(x_range[0])
    p2 = p1
    for i in range(int(len(vars_raw)*0.1), len(vars_raw) - look_dist):
        if np.all(vars_raw[i:i+look_dist] < 1.5): p2 = int(x_range[i]); break
    p3 = p2
    s_idx_p3 = p2 - p1
    for i in range(s_idx_p3, len(vars_raw) - look_dist):
        if np.all(vars_raw[i:i+look_dist] < 0.3): p3 = int(x_range[i]); break
    p4 = p3
    s_idx_p4 = p3 - p1
    look_dist_p4 = 100
    for i in range(s_idx_p4 + 200, len(vars_raw) - look_dist_p4):
        if np.all(vars_raw[i:i+look_dist_p4] > 0.3): p4 = int(x_range[i]); break
        
    if p4 <= p3 or p4 < p3 + 500:
        guess_idx = max_x_idx - int(min_x) - 500
        p4 = int(x_range[guess_idx]) if guess_idx < len(x_range) else p3
    
    p5_raw = int(x_range[-1])
    p5 = p5_raw
    s_idx_p5 = p4 - int(min_x)
    for i in range(max(0, s_idx_p5 + 50), len(vars_raw) - look_dist):
        if np.all(vars_raw[i:i+look_dist] < 0.5): p5 = int(x_range[i]); break
    p6 = p5_raw
    s_idx_p6 = p5 - int(min_x)
    for i in range(max(0, s_idx_p6 + 50), len(vars_raw) - 20):
        if vars_raw[i] > 1.0: p6 = int(x_range[i]); break
    p7 = int(x_range[-1])
    major_pts = [p1, p2, p3, p4, p5, p6, p7]
    
    PIXEL_TO_MM = 0.016264
    thread_mm, shank_mm, total_mm = (p2-p1)*PIXEL_TO_MM, (p4-p3)*PIXEL_TO_MM, (p7-p1)*PIXEL_TO_MM
    
    # --- Visualization (Matching final_tuning_v2.py) ---
    w_px, h_px = 3000, 1000
    canvas_sig = np.ones((h_px, w_px, 3), dtype=np.uint8) * 255
    m_x = lambda x: int(50+(x-min_x)/(max_x-min_x)*(w_px-100)) if max_x != min_x else 50
    m_y = lambda v: int(h_px-100-(v/5.0)*(h_px-200))

    thresh_data = [(1.5, (0, 0, 255), "T2: 1.5"), (1.0, (0, 165, 255), "T6: 1.0"), (0.3, (255, 0, 0), "T3/4: 0.3"), (0.5, (255, 0, 255), "T5: 0.5")]
    for i, (val, col, lbl) in enumerate(thresh_data):
        ty = m_y(val); cv2.line(canvas_sig, (50, ty), (w_px-50, ty), col, 5, cv2.LINE_AA)
        cv2.putText(canvas_sig, lbl, (100 + i*700, ty - 25 if val >= 1.0 else ty + 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, col, 4)

    for i in range(len(vars_raw)-1):
        cv2.line(canvas_sig, (m_x(x_range[i]), m_y(vars_raw[i])), (m_x(x_range[i+1]), m_y(vars_raw[i+1])), (0,180,0), 3)
    
    labels = ["Start", "Thread End", "Shank Start", "Shank End", "Pilot Start", "Tip Start", "End"]
    for i, p in enumerate(major_pts):
        tx = m_x(p); cv2.line(canvas_sig, (tx, 50), (tx, h_px-100), (0,0,0), 3)
        cv2.putText(canvas_sig, f"P{i+1}", (tx+10, 150+(i%3)*180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,0), 3)
    
    cv2.putText(canvas_sig, f"Thread: {thread_mm:.2f} mm", (w_px-650, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,0), 3)
    cv2.putText(canvas_sig, f"Shank: {shank_mm:.2f} mm", (w_px-650, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,0), 3)

    canvas_dense = np.zeros((3672, 5496, 3), dtype=np.uint8)
    for i in range(len(pts)-1):
        cv2.line(canvas_dense, (int(pts[i][0]), int(pts[i][1])), (int(pts[i+1][0]), int(pts[i+1][1])), (255, 255, 255), 5)
    
    def draw_dim(img, x1, x2, y, label, color):
        cv2.line(img, (x1, y), (x2, y), color, 8); cv2.line(img, (x1, y-40), (x1, y+40), color, 8); cv2.line(img, (x2, y-40), (x2, y+40), color, 8)
        cv2.putText(img, label, (int((x1+x2)/2)-300, y-60), cv2.FONT_HERSHEY_SIMPLEX, 2.5, color, 8)

    draw_dim(canvas_dense, p1, p2, 3300, f"Thread: {thread_mm:.2f}mm", (0, 255, 0))
    draw_dim(canvas_dense, p3, p4, 3550, f"Shank: {shank_mm:.2f}mm", (0, 255, 255))
    draw_dim(canvas_dense, p1, p7, 300, f"Total: {total_mm:.2f}mm", (200, 200, 200))

    for i, p in enumerate(major_pts):
        cv2.line(canvas_dense, (p, 0), (p, 3672), (0, 100, 255), 4)
        cv2.putText(canvas_dense, f"P{i+1}", (p+10, 1000+(i%3)*500), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 100, 255), 6)

    # --- Overlays on Original Image ---
    canvas_orig = img.copy()
    draw_dim(canvas_orig, p1, p2, 3300, f"Thread: {thread_mm:.2f}mm", (0, 255, 0))
    draw_dim(canvas_orig, p3, p4, 3550, f"Shank: {shank_mm:.2f}mm", (0, 255, 255))
    draw_dim(canvas_orig, p1, p7, 300, f"Total: {total_mm:.2f}mm", (200, 200, 200))
    for i, p in enumerate(major_pts):
        cv2.line(canvas_orig, (p, 0), (p, 3672), (0, 100, 255), 4)
        cv2.putText(canvas_orig, f"P{i+1}", (p+10, 1000+(i%3)*500), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 100, 255), 6)

    # Save
    cv2.imwrite(os.path.join(output_folder, "signal.jpg"), canvas_sig)
    cv2.imwrite(os.path.join(output_folder, "segmented.jpg"), cv2.resize(canvas_dense, (0,0), fx=0.2, fy=0.2))
    cv2.imwrite(os.path.join(output_folder, "overlaid_original.jpg"), cv2.resize(canvas_orig, (0,0), fx=0.2, fy=0.2))
    
    return {
        "status": "success",
        "case_name": case_name,
        "thread_mm": round(thread_mm, 2),
        "shank_mm": round(shank_mm, 2),
        "total_mm": round(total_mm, 2)
    }

# --- ZERO-DEPENDENCY SERVER ---
class BoltHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html')
            self.end_headers()
            self.wfile.write(HTML_CONTENT.encode())
        elif '/output/' in self.path:
            # Handle deep paths like /output/Pic_.../signal.jpg
            clean_path = self.path.split('?')[0].partition('/output/')[-1]
            filepath = os.path.abspath(os.path.join(os.path.dirname(__file__), 'output', clean_path))
            print(f"Serving output: {filepath}")
            if os.path.exists(filepath):
                self.send_response(200)
                self.send_header('Content-type', 'image/jpeg')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                with open(filepath, 'rb') as f: self.wfile.write(f.read())
            else:
                self.send_error(404)
        else:
            super().do_GET()

    def do_POST(self):
        if self.path == '/analyze':
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            data = json.loads(post_data.decode('utf-8'))
            
            # Decode image from base64
            img_data = base64.b64decode(data['image'].split(',')[1])
            filename = data.get('filename', 'unknown_bolt.png')
            temp_path = os.path.join(os.path.dirname(__file__), 'temp_upload.png')
            with open(temp_path, 'wb') as f: f.write(img_data)
            
            result = process_bolt_image(temp_path, filename, os.path.join(os.path.dirname(__file__), 'output'))
            
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())

HTML_CONTENT = """
<!DOCTYPE html>
<html>
<head>
    <title>Bolt Analytics Pro</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&display=swap" rel="stylesheet">
    <style>
        body { font-family: 'Outfit', sans-serif; background: #0f172a; color: white; }
        .glass { background: rgba(30, 41, 59, 0.7); backdrop-filter: blur(12px); border: 1px solid rgba(255,255,255,0.1); }
        .btn-cyan { background: linear-gradient(135deg, #06b6d4, #0891b2); }
    </style>
</head>
<body class="min-h-screen p-8 bg-[radial-gradient(ellipse_at_top_right,_var(--tw-gradient-stops))] from-slate-900 via-slate-900 to-black">
    <div class="max-w-6xl mx-auto">
        <header class="flex justify-between items-center mb-12">
            <h1 class="text-3xl font-bold text-cyan-400">BOLT ANALYTICS PROTO</h1>
            <span class="text-xs text-slate-500 font-mono">STDLIB_SERVER_V1.4</span>
        </header>

        <div class="grid grid-cols-1 md:grid-cols-3 gap-8">
            <div class="glass p-8 rounded-3xl h-fit">
                <h2 class="text-xl font-bold mb-4">Input</h2>
                <div id="dropzone" class="border-2 border-dashed border-slate-700 rounded-2xl p-8 text-center cursor-pointer hover:border-cyan-500 transition-all">
                    <p class="text-slate-500 text-sm">Upload Bolt Image</p>
                    <p id="fileName" class="text-xs text-cyan-400 mt-2 hidden"></p>
                    <input type="file" id="fileInput" class="hidden" accept="image/*,.bmp">
                </div>
                <button id="runBtn" class="w-full mt-6 btn-cyan py-3 rounded-xl font-bold disabled:opacity-50" disabled>ANALYZE</button>
            </div>

            <div class="md:col-span-2 space-y-8">
                <div id="results" class="hidden space-y-8">
                    <div class="grid grid-cols-3 gap-4">
                        <div class="glass p-4 rounded-2xl text-center"><p class="text-[10px] text-slate-500 uppercase tracking-widest mb-1">Thread</p><p class="text-xl font-bold" id="resT">--</p></div>
                        <div class="glass p-4 rounded-2xl text-center"><p class="text-[10px] text-slate-500 uppercase tracking-widest mb-1">Shank</p><p class="text-xl font-bold" id="resS">--</p></div>
                        <div class="glass p-4 rounded-2xl text-center"><p class="text-[10px] text-slate-500 uppercase tracking-widest mb-1">Overall</p><p class="text-xl font-bold text-cyan-400" id="resTot">--</p></div>
                    </div>
                    <div class="glass p-4 rounded-2xl"><p class="mb-2 text-[10px] text-slate-500 uppercase tracking-widest font-bold text-cyan-400 flex items-center gap-2"><span class="w-2 h-2 rounded-full bg-cyan-400"></span> Original Overlaid</p><img id="imgOrig" class="w-full rounded-lg"></div>
                    <div class="glass p-4 rounded-2xl"><p class="mb-2 text-[10px] text-slate-500 uppercase tracking-widest font-bold text-cyan-400 flex items-center gap-2"><span class="w-2 h-2 rounded-full bg-slate-500"></span> Segmentation Map</p><img id="imgSeg" class="w-full rounded-lg"></div>
                    <div class="glass p-4 rounded-2xl"><p class="mb-2 text-[10px] text-slate-500 uppercase tracking-widest font-bold text-cyan-400 flex items-center gap-2"><span class="w-2 h-2 rounded-full bg-green-500"></span> Signal Variation</p><img id="imgSig" class="w-full rounded-lg"></div>
                </div>
                <div id="empty" class="glass h-64 rounded-3xl flex items-center justify-center text-slate-700 italic border-dashed border-2 border-slate-800">
                    Awaiting image upload...
                </div>
            </div>
        </div>
    </div>
    <script>
        const f = document.getElementById('fileInput');
        const r = document.getElementById('runBtn');
        const n = document.getElementById('fileName');
        document.getElementById('dropzone').onclick = () => f.click();
        
        f.onchange = () => {
            if (f.files[0]) {
                n.innerText = f.files[0].name;
                n.classList.remove('hidden');
                r.disabled = false;
            }
        };

        r.onclick = async () => {
            const file = f.files[0];
            const reader = new FileReader();
            reader.onload = async (e) => {
                r.innerText = "PROCESSING..."; r.disabled = true;
                try {
                    const res = await fetch('/analyze', {
                        method: 'POST',
                        body: JSON.stringify({ image: e.target.result, filename: file.name })
                    });
                    const d = await res.json();
                    if(d.status === "success") {
                        const base = "/output/" + d.case_name + "/";
                        document.getElementById('resT').innerText = d.thread_mm + " mm";
                        document.getElementById('resS').innerText = d.shank_mm + " mm";
                        document.getElementById('resTot').innerText = d.total_mm + " mm";
                        document.getElementById('imgOrig').src = base + "overlaid_original.jpg?t=" + Date.now();
                        document.getElementById('imgSeg').src = base + "segmented.jpg?t=" + Date.now();
                        document.getElementById('imgSig').src = base + "signal.jpg?t=" + Date.now();
                        document.getElementById('empty').classList.add('hidden');
                        document.getElementById('results').classList.remove('hidden');
                    } else {
                        alert("Error: " + d.message);
                    }
                } catch (err) {
                    alert("Analysis Request Failed");
                }
                r.innerText = "ANALYZE"; r.disabled = false;
            };
            reader.readAsDataURL(file);
        };
    </script>
</body>
</html>
"""

if __name__ == '__main__':
    PORT = 5005
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("", PORT), BoltHandler) as httpd:
        print(f"\\nBOLT UI Server listening on port {PORT}")
        print(f"URL: http://localhost:{PORT}")
        print("This server has NO external dependencies (no flask required).\\n")
        httpd.serve_forever()
