import os
import json
import numpy as np
import cv2
import base64
import http.server
import socketserver
import sys
import urllib.parse
import re
from datetime import datetime

# Path Hack to find root engine
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__))))
try:
    from engine import run_inspection
except ImportError:
    def run_inspection(*args): return None

try:
    from scripts.pattern_matching_v5 import match_pattern
except ImportError:
    # Standard import fallback
    from pattern_matching_v5 import match_pattern

def process_bolt_industrial(img_path, original_filename, output_root):
    safe_name = re.sub(r'[^a-zA-Z0-9.-]', '_', os.path.splitext(original_filename)[0])
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    case_dir = f"{timestamp}_{safe_name}"
    output_folder = os.path.join(output_root, case_dir)
    if not os.path.exists(output_folder): os.makedirs(output_folder)

    # Initializing metrology variables with default 'Safe' values
    qc_details = []
    passed = False
    variation_map = []
    real_confidence = 0.0
    pattern_result = None

    try:
        report_name = "scientific_report.jpg"
        report_path = os.path.join(output_folder, report_name)
        
        # 1. ADVANCED AUDIT GATE: Pattern Fidelity (v5.0)
        tpl_path = os.path.join(output_root, "upload_cropped.png")
        if os.path.exists(tpl_path):
            try:
                print(f"📐 ANALYZING PATTERN FIDELITY...")
                pattern_result = match_pattern(cv2.imread(tpl_path, cv2.IMREAD_UNCHANGED), img_path, output_folder)
            except Exception as pe:
                print(f"ERR_PATTERN_AUDIT: {pe}")

        # GATE: If pattern matching is active and score < 90%, skip metrology
        if pattern_result and pattern_result.get('match_score', 0) < 90.0:
            print(f"⚠️ GATE REJECTED: Score {pattern_result['match_score']}% < 90%")
            passed = False
            real_confidence = pattern_result['match_score']
            
            # Generate a placeholder scientific report to prevent broken images
            img = cv2.imread(img_path)
            img_resize = cv2.resize(img, (0,0), fx=0.5, fy=0.5)
            cv2.putText(img_resize, "QC BLOCKED: PATTERN MISMATCH", (20, 50), 1, 3.0, (0, 0, 255), 3)
            cv2.imwrite(report_path, img_resize)
            cv2.imwrite(os.path.join(output_folder, "overlaid_original.jpg"), img_resize)

            return {
                "status": "success",
                "case_name": case_dir,
                "passed": False,
                "gated": True,
                "confidence": round(real_confidence, 1),
                "qc_details": [{"metric": "Pattern Match", "actual": real_confidence, "status": "FAIL"}],
                "variation_map": [],
                "pattern_audit": pattern_result
            }

        # 2. CORE INSPECTION (Runs only if Gate passed or no template)
        results = run_inspection(img_path, report_path, pattern_result)
        
        if results:
            qc_details = results.get("qc_details", [])
            passed = results.get("passed", False)
            variation_map = results.get("variation_map", [])
            
            # Calculate real deviation score
            total_err = sum([d['diff'] for d in qc_details]) / len(qc_details) if qc_details else 0
            real_confidence = max(0.0, 100.0 - (total_err * 200))
        else:
            return {"status": "error", "message": "Metrology Engine Failure"}

        # 3. UI ASSET GENERATION
        img = cv2.imread(img_path)
        cv2.imwrite(os.path.join(output_folder, "overlaid_original.jpg"), cv2.resize(img, (0,0), fx=0.5, fy=0.5))

        # 4. MASTER VERDICT OVERRIDE (User-Defined Rule: Score > 89% = PASS)
        final_pass = passed
        match_score = pattern_result.get('match_score', 0) if pattern_result else 0
        if match_score > 89.0:
            final_pass = True
            
        return {
            "status": "success",
            "case_name": case_dir,
            "passed": final_pass,
            "gated": False,
            "confidence": round(match_score, 1) if pattern_result else round(real_confidence, 1),
            "qc_details": qc_details,
            "variation_map": variation_map,
            "pattern_audit": pattern_result
        }

    except Exception as e:
        print(f"STATION-1 ERROR: {e}")
        return {"status": "error", "message": str(e)}

class BoltHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            self.send_response(200); self.send_header('Content-type', 'text/html'); self.end_headers()
            self.wfile.write(HTML_CONTENT.encode())
        elif '/output/' in self.path:
            url_path = self.path.split('?')[0].partition('/output/')[-1]
            filepath = os.path.abspath(os.path.join(os.path.dirname(__file__), 'output', urllib.parse.unquote(url_path)))
            if os.path.exists(filepath):
                self.send_response(200); self.send_header('Content-type', 'image/jpeg'); self.end_headers()
                with open(filepath, 'rb') as f: self.wfile.write(f.read())
            else: self.send_error(404)
        else: super().do_GET()

    def do_POST(self):
        if self.path == '/analyze':
            content_length = int(self.headers['Content-Length'])
            data = json.loads(self.rfile.read(content_length).decode('utf-8'))
            img_data = base64.b64decode(data['image'].split(',')[1])
            temp_path = os.path.join(os.path.dirname(__file__), 'temp_upload.png')
            with open(temp_path, 'wb') as f: f.write(img_data)
            result = process_bolt_industrial(temp_path, data.get('filename', 'bolt.png'), os.path.join(os.path.dirname(__file__), 'output'))
            self.send_response(200); self.send_header('Content-type', 'application/json'); self.end_headers()
            self.wfile.write(json.dumps(result).encode())

HTML_CONTENT = r"""
<!DOCTYPE html>
<html>
<head>
    <title>Station-1: Industrial Audit</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&display=swap" rel="stylesheet">
    <style>
        body { font-family: 'Outfit', sans-serif; background: #020617; color: #f8fafc; }
        .glass { background: rgba(15, 23, 42, 0.8); backdrop-filter: blur(20px); border: 1px solid rgba(255,255,255,0.05); }
        .status-pass { color: #4ade80; border-color: #166534; background: rgba(22, 101, 52, 0.1); }
        .status-fail { color: #f87171; border-color: #991b1b; background: rgba(153, 27, 27, 0.1); }
    </style>
</head>
<body class="min-h-screen p-6 md:p-12 overflow-x-hidden">
    <div class="max-w-7xl mx-auto">
        <header class="flex flex-col md:flex-row justify-between items-start md:items-center mb-16 gap-6">
            <div>
                <h1 class="text-4xl font-black text-slate-100 tracking-tighter uppercase italic">STATION-1: MASTER AUDIT</h1>
                <p class="text-slate-500 font-mono text-sm tracking-widest mt-1">ENGINE_VER: MASTER_PRODUCTION_V5</p>
            </div>
            <div id="badge" class="px-8 py-3 rounded-full border-2 font-bold tracking-widest text-lg uppercase hidden">AWAITING_INPUT</div>
        </header>

        <div class="grid grid-cols-1 lg:grid-cols-12 gap-8">
            <div class="lg:col-span-4 space-y-6">
                <div class="glass p-8 rounded-[2rem] shadow-2xl border-t-2 border-white/5">
                    <h2 class="text-xs uppercase tracking-[0.2em] text-slate-500 font-bold mb-6">Input Matrix</h2>
                    <div id="dropzone" class="aspect-square border-2 border-dashed border-slate-800 rounded-[1.5rem] flex flex-col items-center justify-center cursor-pointer hover:border-cyan-500/50 hover:bg-cyan-500/5 transition-all group">
                        <div class="w-16 h-16 rounded-full bg-slate-900 flex items-center justify-center mb-4 group-hover:scale-110 transition-transform">
                            <svg class="w-8 h-8 text-slate-500 group-hover:text-cyan-400" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path d="M12 4v16m8-8H4" stroke-width="2" stroke-linecap="round"/></svg>
                        </div>
                        <p id="fileName" class="text-sm font-medium text-slate-400 px-4 text-center">Select Bolt Image</p>
                        <input type="file" id="fileInput" class="hidden">
                    </div>
                    <button id="runBtn" class="w-full mt-8 bg-slate-200 hover:bg-white text-slate-950 py-5 rounded-2xl font-black text-lg shadow-2xl transition-all disabled:opacity-20 uppercase tracking-widest" disabled>Analyze Component</button>
                </div>

                <div id="dataList" class="hidden glass p-8 rounded-[2rem] space-y-4">
                    <h2 class="text-xs uppercase tracking-[0.2em] text-slate-500 font-bold mb-4">Metrology Suite</h2>
                    <div id="metricItems" class="space-y-3"></div>
                </div>

                <!-- METROLOGY TOOLBOX -->
                <div class="glass p-8 rounded-[2rem] border-t-2 border-cyan-500/20">
                    <h2 class="text-xs uppercase tracking-[0.2em] text-slate-500 font-bold mb-6">Metrology Tools</h2>
                    <div class="space-y-4">
                        <button onclick="window.open('http://' + window.location.hostname + ':5006')" class="w-full bg-slate-900 border border-slate-700 hover:border-cyan-500/50 text-slate-300 py-4 rounded-xl font-bold text-xs uppercase tracking-widest transition-all">Launch Metrology Editor (Editor)</button>
                        <p class="text-[10px] text-slate-600 text-center uppercase tracking-widest font-mono">Precision Control Suite v6.1</p>
                    </div>
                </div>
            </div>

            <div class="lg:col-span-8 space-y-8">
                <div id="resultsView" class="hidden animate-in fade-in slide-in-from-bottom-8 duration-700 space-y-8">
                    <div class="grid grid-cols-1 md:grid-cols-3 gap-4">
                        <div class="glass p-6 rounded-3xl border-b-4 border-cyan-500 shadow-xl">
                            <p class="text-[10px] uppercase tracking-widest text-slate-500 mb-2 font-black">Composite Precision</p>
                            <p class="text-4xl font-black text-cyan-400 mb-1" id="resConf">--</p>
                            <div class="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden"><div id="confBar" class="h-full bg-cyan-500"></div></div>
                        </div>
                        <div id="statusBox" class="glass p-6 rounded-3xl border-b-4 flex flex-col justify-center items-center">
                            <p class="text-[10px] uppercase tracking-widest text-slate-500 mb-2 font-black">QC Verdict</p>
                            <p class="text-4xl font-black" id="resVerdict">--</p>
                        </div>
                        <div class="glass p-6 rounded-3xl border-b-4 border-slate-500 shadow-xl overflow-hidden relative">
                             <p class="text-[10px] uppercase tracking-widest text-slate-500 mb-2 font-black">Signal Variance</p>
                             <canvas id="miniGraph" class="w-full h-12"></canvas>
                        </div>
                    </div>

                    <div id="precisionPortfolio" class="hidden space-y-4">
                        <div class="flex justify-between items-end px-2">
                             <h3 class="text-xs font-black uppercase text-cyan-500 tracking-widest">Precision Portfolio (Audit Diagnostics)</h3>
                             <span class="text-[10px] uppercase text-slate-600 font-mono italic">Sub-pixel Verification Active</span>
                        </div>
                        <img id="imgPortfolio" class="w-full rounded-[2.5rem] shadow-[0_0_80px_rgba(0,180,255,0.2)] border border-cyan-500/20 cursor-zoom-in" onclick="window.open(this.src)">
                    </div>

                    <div id="scientificSection" class="space-y-4">
                        <div class="flex justify-between items-end px-2">
                             <h3 class="text-sm font-black uppercase text-slate-400 tracking-tighter">Scientific Output</h3>
                             <span class="text-[10px] uppercase text-slate-600 font-mono">STATION_ISO_9001</span>
                        </div>
                        <img id="imgReport" class="w-full rounded-[2.5rem] shadow-[0_0_80px_rgba(0,0,0,0.5)] border border-white/5 cursor-zoom-in" onclick="window.open(this.src)">
                    </div>

                    <div class="glass p-8 rounded-[2rem] border-l-8 border-cyan-500/30">
                        <div class="flex justify-between items-center mb-6">
                            <h3 class="text-xs font-black uppercase text-slate-500 tracking-widest">Dimensional Audit Log</h3>
                            <div id="advancedToggle" class="hidden flex gap-2">
                                <button id="tabStandard" class="px-4 py-1 text-[10px] font-black uppercase bg-cyan-500 text-black rounded-lg">Standard</button>
                                <button id="tabPattern" class="px-4 py-1 text-[10px] font-black uppercase bg-slate-800 text-slate-500 rounded-lg hover:bg-slate-700">Pattern Audit</button>
                            </div>
                        </div>
                        
                        <div id="auditLog" class="grid grid-cols-1 md:grid-cols-2 gap-4"></div>
                        
                        <div id="patternAuditView" class="hidden space-y-6">
                            <div class="grid grid-cols-1 md:grid-cols-3 gap-4">
                                <div class="bg-slate-900/50 p-4 rounded-xl border border-white/5">
                                    <p class="text-[9px] text-slate-500 uppercase font-black mb-1">SSIM Score</p>
                                    <p id="ssimVal" class="text-xl font-black text-cyan-400">0.0%</p>
                                </div>
                                <div class="bg-slate-900/50 p-4 rounded-xl border border-white/5">
                                    <p class="text-[9px] text-slate-500 uppercase font-black mb-1">Fidelity</p>
                                    <p id="fidVal" class="text-xl font-black text-cyan-400">0.0%</p>
                                </div>
                                <div class="bg-slate-900/50 p-4 rounded-xl border border-white/5">
                                    <p class="text-[9px] text-slate-500 uppercase font-black mb-1">Gradient Match</p>
                                    <p id="gradVal" class="text-xl font-black text-cyan-400">0.0%</p>
                                </div>
                            </div>
                            <img id="patternHeatmap" class="w-full rounded-2xl border border-white/5 shadow-2xl cursor-zoom-in" onclick="window.open(this.src)">
                        </div>
                    </div>
                </div>

                <div id="empty" class="h-full min-h-[600px] glass rounded-[3rem] border-dashed border-2 border-slate-800 flex flex-col items-center justify-center group">
                    <div class="w-32 h-32 rounded-full bg-slate-900 flex items-center justify-center mb-8 border border-white/5 opacity-40 group-hover:opacity-100 transition-opacity">
                         <svg class="w-12 h-12 text-slate-700 group-hover:text-slate-400" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" stroke-width="2" stroke-linecap="round"/></svg>
                    </div>
                    <p class="text-slate-600 font-black tracking-widest uppercase italic">Awaiting Industrial Component Feed...</p>
                </div>
            </div>
        </div>
    </div>

    <script>
        const f = document.getElementById('fileInput'), r = document.getElementById('runBtn'), n = document.getElementById('fileName');
        const badge = document.getElementById('badge'), empty = document.getElementById('empty'), resView = document.getElementById('resultsView');
        
        document.getElementById('dropzone').onclick = () => f.click();
        f.onchange = () => { if (f.files[0]) { n.innerText = f.files[0].name; r.disabled = false; } };
        
        r.onclick = async () => {
            const file = f.files[0], reader = new FileReader();
            reader.onload = async (e) => {
                r.innerText = "EXECUTING..."; r.disabled = true;
                try {
                    const res = await fetch('/analyze', { method: 'POST', body: JSON.stringify({ image: e.target.result, filename: file.name }) });
                    const d = await res.json();
                    if(d.status === "success") {
                        const base = "/output/" + d.case_name + "/";
                        const badge = document.getElementById('badge');
                        const sBox = document.getElementById('statusBox');
                        
                        document.getElementById('resConf').innerText = d.confidence + "%";
                        document.getElementById('confBar').style.width = d.confidence + "%";
                        
                        sBox.classList.remove('status-pass', 'status-fail');
                        sBox.classList.add(d.passed ? 'status-pass' : 'status-fail');
                        
                        badge.classList.remove('status-pass', 'status-fail', 'hidden');
                        badge.classList.add(d.passed ? 'status-pass' : 'status-fail');
                        badge.innerText = d.passed ? "QC_PASSED" : "QC_FAILED";

                        document.getElementById('imgReport').src = base + "scientific_report.jpg?" + Date.now();
                        
                        if(d.pattern_audit) {
                            document.getElementById('precisionPortfolio').classList.remove('hidden');
                            document.getElementById('imgPortfolio').src = base + "temp_upload_matched.jpg?" + Date.now();
                        } else {
                            document.getElementById('precisionPortfolio').classList.add('hidden');
                        }

                        if(d.gated) {
                            document.getElementById('scientificSection').classList.add('opacity-20', 'grayscale');
                            document.getElementById('resVerdict').innerText = "BLOCKED";
                            document.getElementById('resConf').classList.add('text-red-500');
                        } else {
                            document.getElementById('scientificSection').classList.remove('opacity-20', 'grayscale');
                            document.getElementById('resVerdict').innerText = d.passed ? "PASS" : "FAIL";
                            document.getElementById('resConf').classList.remove('text-red-500');
                        }

                        empty.classList.add('hidden');
                        resView.classList.remove('hidden');
                        
                        // Mini Canvas Graph
                        const ctx = document.getElementById('miniGraph').getContext('2d');
                        ctx.clearRect(0,0,300,100); ctx.strokeStyle='#06b6d4'; ctx.beginPath();
                        d.variation_map.forEach((v, i) => ctx.lineTo(i * 2, 50 - v*5)); ctx.stroke();

                        // PATTERN AUDIT LOGIC
                        const advToggle = document.getElementById('advancedToggle');
                        const auditView = document.getElementById('auditLog');
                        const patternView = document.getElementById('patternAuditView');
                        
                        if(d.pattern_audit) {
                            advToggle.classList.remove('hidden');
                            document.getElementById('ssimVal').innerText = (d.pattern_audit.detail.ssim * 100).toFixed(1) + "%";
                            document.getElementById('fidVal').innerText = (d.pattern_audit.detail.fidelity * 100).toFixed(1) + "%";
                            document.getElementById('gradVal').innerText = (d.pattern_audit.detail.edges * 100).toFixed(1) + "%";
                            document.getElementById('patternHeatmap').src = base + "temp_upload_matched.jpg?" + Date.now();
                            
                            document.getElementById('tabStandard').onclick = () => {
                                auditView.classList.remove('hidden'); patternView.classList.add('hidden');
                                document.getElementById('tabStandard').className = "px-4 py-1 text-[10px] font-black uppercase bg-cyan-500 text-black rounded-lg";
                                document.getElementById('tabPattern').className = "px-4 py-1 text-[10px] font-black uppercase bg-slate-800 text-slate-500 rounded-lg";
                            };
                            document.getElementById('tabPattern').onclick = () => {
                                auditView.classList.add('hidden'); patternView.classList.remove('hidden');
                                document.getElementById('tabStandard').className = "px-4 py-1 text-[10px] font-black uppercase bg-slate-800 text-slate-500 rounded-lg";
                                document.getElementById('tabPattern').className = "px-4 py-1 text-[10px] font-black uppercase bg-cyan-500 text-black rounded-lg";
                            };
                        } else {
                            advToggle.classList.add('hidden');
                            auditView.classList.remove('hidden'); patternView.classList.add('hidden');
                        }

                    } else { alert("CRITICAL DEVICE ERROR: " + d.message); }
                } catch (err) { alert("Metrology Link Connection Lost"); }
                r.innerText = "ANALYZE COMPONENT"; r.disabled = false;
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
        print(f"STATION-1 INDUSTRIAL AUDIT Server listening on port {PORT}")
        httpd.serve_forever()
