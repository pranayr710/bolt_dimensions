document.addEventListener('DOMContentLoaded', () => {
    const $ = id => document.getElementById(id);
    const fileInput = $('file-input'), importBtn = $('import-btn'), statusMsg = $('status-msg');
    const tabTeach = $('tab-teach'), tabEval = $('tab-eval');
    const teachCtrl = $('teach-controls'), evalCtrl = $('eval-controls');
    const container = $('canvas-container'), displayImg = $('display-img'), resultImg = $('result-img');
    const boxAnchor = $('box-anchor'), box1 = $('box-1'), box2 = $('box-2');
    const setAnchorBtn = $('set-anchor-btn');
    const addLenBtn = $('add-length-btn'), addDiamBtn = $('add-diam-btn');
    const addThreadDiamBtn = $('add-thread-diam-btn'), addThreadLenBtn = $('add-thread-len-btn');
    const measForm = $('meas-form'), saveToolBtn = $('save-tool-btn'), cancelToolBtn = $('cancel-tool-btn');
    const threadForm = $('thread-form'), saveThreadBtn = $('save-thread-btn'), cancelThreadBtn = $('cancel-thread-btn');
    const addThreadAnalysisBtn = $('add-thread-analysis-btn');
    const clearBtn = $('clear-btn'), recipeInfo = $('recipe-info');
    const evalBtn = $('eval-btn'), poseInfo = $('pose-info'), resultsPanel = $('results-panel');

    let base64Img = null, mode = 'teach', teachState = 'idle', measType = null;
    let naturalW = 0, naturalH = 0;

    const boxes = {
        anchor: { el: boxAnchor, d: {x:30, y:30, w:150, h:150} },
        box1:   { el: box1,      d: {x:30, y:30, w:160, h:40} },
        box2:   { el: box2,      d: {x:30, y:200, w:160, h:40} }
    };

    function status(msg) { statusMsg.textContent = msg; }
    function scale() { return (displayImg.clientWidth && naturalW) ? displayImg.clientWidth / naturalW : 1; }

    // ─── Tabs ─────────────────────────────────────────
    tabTeach.onclick = () => {
        mode = 'teach';
        tabTeach.classList.add('active'); tabEval.classList.remove('active');
        teachCtrl.style.display = 'flex'; evalCtrl.style.display = 'none';
        resultImg.style.display = 'none';
        container.style.display = base64Img ? 'block' : 'none';
        hideAllBoxes();
    };
    tabEval.onclick = () => {
        mode = 'eval';
        tabEval.classList.add('active'); tabTeach.classList.remove('active');
        evalCtrl.style.display = 'flex'; teachCtrl.style.display = 'none';
        hideAllBoxes();
        if (base64Img) { evalBtn.disabled = false; container.style.display = 'block'; }
    };

    function hideAllBoxes() {
        boxAnchor.style.display = 'none'; box1.style.display = 'none'; box2.style.display = 'none';
        measForm.style.display = 'none'; threadForm.style.display = 'none'; teachState = 'idle';
    }

    // ─── Box Interaction ──────────────────────────────
    let dragging = false, resizing = false, corner = '', sx, sy, activeBox = null;

    function initBox(name) {
        const b = boxes[name];
        b.el.addEventListener('mousedown', e => {
            activeBox = name;
            if (e.target.classList.contains('handle')) { resizing = true; corner = e.target.classList[1]; }
            else { dragging = true; }
            sx = e.clientX; sy = e.clientY;
            e.preventDefault();
        });
    }
    initBox('anchor'); initBox('box1'); initBox('box2');

    document.addEventListener('mousemove', e => {
        if (!dragging && !resizing || !activeBox) return;
        const b = boxes[activeBox].d;
        const dx = e.clientX - sx, dy = e.clientY - sy;
        const mw = displayImg.clientWidth, mh = displayImg.clientHeight;
        if (dragging) {
            b.x = Math.max(0, Math.min(mw - b.w, b.x + dx));
            b.y = Math.max(0, Math.min(mh - b.h, b.y + dy));
        } else {
            if (corner.includes('w')) { const nx = b.x+dx; if(nx>=0&&nx<b.x+b.w-10){b.w-=dx;b.x=nx;} }
            if (corner.includes('e')) { b.w = Math.max(10, Math.min(mw-b.x, b.w+dx)); }
            if (corner.includes('n')) { const ny = b.y+dy; if(ny>=0&&ny<b.y+b.h-10){b.h-=dy;b.y=ny;} }
            if (corner.includes('s')) { b.h = Math.max(10, Math.min(mh-b.y, b.h+dy)); }
        }
        sx = e.clientX; sy = e.clientY;
        syncBox(activeBox);
    });
    document.addEventListener('mouseup', () => { dragging = false; resizing = false; });

    function syncBox(name) {
        const b = boxes[name].d, el = boxes[name].el;
        el.style.left = b.x+'px'; el.style.top = b.y+'px';
        el.style.width = b.w+'px'; el.style.height = b.h+'px';
    }

    // ─── Image Import ─────────────────────────────────
    importBtn.onclick = () => fileInput.click();
    fileInput.onchange = e => {
        const f = e.target.files[0]; if (!f) return;
        status("Loading...");
        const r = new FileReader();
        r.onload = ev => {
            base64Img = ev.target.result;
            const once = () => {
                naturalW = displayImg.naturalWidth; naturalH = displayImg.naturalHeight;
                displayImg.removeEventListener('load', once);
                container.style.display = 'block';
                resultImg.style.display = 'none';
                hideAllBoxes();
                setAnchorBtn.disabled = false; addLenBtn.disabled = false; addDiamBtn.disabled = false;
                addThreadDiamBtn.disabled = false; addThreadLenBtn.disabled = false;
                addThreadAnalysisBtn.disabled = false;
                evalBtn.disabled = false;
                status("Image loaded. Select an action.");
                loadRecipe();
            };
            displayImg.addEventListener('load', once);
            displayImg.src = base64Img;
        };
        r.readAsDataURL(f);
    };

    function unscaled(name) {
        const s = scale(), b = boxes[name].d;
        return { x: Math.round(b.x/s), y: Math.round(b.y/s), w: Math.round(b.w/s), h: Math.round(b.h/s) };
    }

    // ─── Recipe Info ──────────────────────────────────
    async function loadRecipe() {
        try {
            const res = await fetch('/get_recipe');
            const d = await res.json();
            let h = `<b>Recipe:</b><br>`;
            h += `Anchor: ${d.master_pose ? '✔ Set' : '✘ Not set'}<br>`;
            const nl = d.tools.filter(t=>t.type==='length').length;
            const nd = d.tools.filter(t=>t.type==='diameter').length;
            const ntd = d.tools.filter(t=>t.type==='thread_diameter').length;
            const ntl = d.tools.filter(t=>t.type==='thread_length').length;
            const nta = d.tools.filter(t=>t.type==='thread_analysis').length;
            h += `Lengths: ${nl} | Diameters: ${nd}<br>`;
            h += `Thread ⌀: ${ntd} | Thread L: ${ntl} | Thread ⌀+L: ${nta}<br>`;
            h += `Y-scale: ${d.l_scale ? d.l_scale.toFixed(5) : '—'} | X-scale: ${d.w_scale ? d.w_scale.toFixed(5) : '—'}`;
            recipeInfo.innerHTML = h;
        } catch(e) { console.error(e); }
    }

    // ─── Teach Actions ────────────────────────────────
    setAnchorBtn.onclick = async () => {
        if (teachState !== 'anchor') {
            hideAllBoxes();
            teachState = 'anchor';
            boxAnchor.style.display = 'block'; syncBox('anchor');
            setAnchorBtn.textContent = '💾 Save Anchor';
            status("Position the cyan box over a unique bolt feature, then click Save Anchor.");
            return;
        }
        status("Saving anchor...");
        try {
            const res = await fetch('/set_anchor', {
                method:'POST', headers:{'Content-Type':'application/json'},
                body: JSON.stringify({ image_b64: base64Img, roi: unscaled('anchor') })
            });
            const data = await res.json();
            if (data.status === 'success') {
                status(`Anchor saved. Bolt center: (${data.master_pose.x.toFixed(0)}, ${data.master_pose.y.toFixed(0)})`);
                hideAllBoxes(); setAnchorBtn.textContent = 'Set Anchor Pattern';
                loadRecipe();
            }
        } catch(e) { status("Error: " + e.message); }
    };

    addLenBtn.onclick = () => {
        hideAllBoxes(); teachState = 'measuring'; measType = 'length';
        boxes.box1.d = {x:30, y:30, w:160, h:35};
        boxes.box2.d = {x:30, y:200, w:160, h:35};
        box1.style.display = 'block'; box2.style.display = 'block';
        measForm.style.display = 'flex';
        syncBox('box1'); syncBox('box2');
        status("Position ROI 1 on top edge, ROI 2 on bottom edge. Enter nominal length.");
    };

    addDiamBtn.onclick = () => {
        hideAllBoxes(); teachState = 'measuring'; measType = 'diameter';
        boxes.box1.d = {x:30, y:30, w:35, h:160};
        boxes.box2.d = {x:200, y:30, w:35, h:160};
        box1.style.display = 'block'; box2.style.display = 'block';
        measForm.style.display = 'flex';
        syncBox('box1'); syncBox('box2');
        status("Position ROI 1 on left edge, ROI 2 on right edge. Enter nominal diameter.");
    };

    addThreadDiamBtn.onclick = () => {
        hideAllBoxes(); teachState = 'measuring'; measType = 'thread_diameter';
        // NARROW boxes! Each covers only ONE thread edge, NOT the entire bolt
        boxes.box1.d = {x:20, y:50, w:40, h:250};
        boxes.box2.d = {x:250, y:50, w:40, h:250};
        box1.style.display = 'block'; box2.style.display = 'block';
        measForm.style.display = 'flex';
        syncBox('box1'); syncBox('box2');
        status("🧵 THREAD: Each box must be NARROW (≈40px wide) and TALL. Box1 = LEFT thread edge only. Box2 = RIGHT thread edge only. Do NOT make boxes wide!");
    };

    addThreadLenBtn.onclick = () => {
        hideAllBoxes(); teachState = 'measuring'; measType = 'thread_length';
        boxes.box1.d = {x:30, y:30, w:200, h:35};
        boxes.box2.d = {x:30, y:200, w:200, h:35};
        box1.style.display = 'block'; box2.style.display = 'block';
        measForm.style.display = 'flex';
        syncBox('box1'); syncBox('box2');
        status("🧵 THREAD TOOL: Place ROI 1 on thread top boundary, ROI 2 on thread bottom. Use wide boxes.");
    };

    addThreadAnalysisBtn.onclick = () => {
        hideAllBoxes(); teachState = 'thread_analysis';
        // Single wide+tall box covering the entire thread region
        boxes.box1.d = {x:50, y:50, w:300, h:400};
        box1.style.display = 'block';
        threadForm.style.display = 'flex';
        syncBox('box1');
        status("🧵 THREAD ANALYSIS: Draw ONE box covering the ENTIRE thread region (both edges). Enter nominal thread length.");
    };

    cancelToolBtn.onclick = () => { hideAllBoxes(); status("Cancelled."); };
    cancelThreadBtn.onclick = () => { hideAllBoxes(); status("Cancelled."); };

    saveThreadBtn.onclick = async () => {
        const nomL = parseFloat($('thread-len-input').value);
        const tol = parseFloat($('thread-tol-input').value);
        if (isNaN(nomL) || isNaN(tol)) { status("Enter valid length and tolerance."); return; }
        status("Running thread analysis...");
        try {
            const res = await fetch('/add_thread_analysis', {
                method: 'POST', headers: {'Content-Type':'application/json'},
                body: JSON.stringify({
                    image_b64: base64Img, roi: unscaled('box1'),
                    nominal_length: nomL, tolerance: tol
                })
            });
            const data = await res.json();
            if (data.status === 'success') {
                status(`Thread length tool saved! L=${data.length_mm}mm (${data.n_left_crests}L/${data.n_right_crests}R crests)`);
                hideAllBoxes(); loadRecipe();
            } else {
                status("Error: " + (data.detail || "Unknown"));
            }
        } catch(e) { status("Error: " + e.message); }
    };

    saveToolBtn.onclick = async () => {
        const nom = parseFloat($('nom-input').value);
        const tol = parseFloat($('tol-input').value);
        if (isNaN(nom) || isNaN(tol)) { status("Enter valid nominal and tolerance."); return; }
        status("Adding measurement tool...");
        try {
            const res = await fetch('/add_tool', {
                method: 'POST', headers: {'Content-Type':'application/json'},
                body: JSON.stringify({
                    image_b64: base64Img, type: measType,
                    roi1: unscaled('box1'), roi2: unscaled('box2'),
                    nominal: nom, tolerance: tol
                })
            });
            const data = await res.json();
            if (data.status === 'success') {
                const v = data.validation;
                let msg = `Tool saved. Pixel dist: ${data.pixel_dist.toFixed(2)}px. Confidence: ${(v.confidence*100).toFixed(0)}%`;
                if (v.errors.length) msg += ` ⚠ ${v.errors.join(', ')}`;
                status(msg);
                hideAllBoxes(); loadRecipe();
            } else {
                status("Error: " + (data.detail || "Unknown"));
            }
        } catch(e) { status("Error: " + e.message); }
    };

    clearBtn.onclick = async () => {
        await fetch('/clear_recipe', {method:'POST'});
        loadRecipe(); hideAllBoxes();
        status("Recipe cleared.");
    };

    // ─── Evaluate ─────────────────────────────────────
    evalBtn.onclick = async () => {
        status("Running industrial metrology pipeline...");
        resultsPanel.innerHTML = '';
        poseInfo.innerHTML = '';
        try {
            const res = await fetch('/evaluate', {
                method:'POST', headers:{'Content-Type':'application/json'},
                body: JSON.stringify({ image_b64: base64Img })
            });
            const data = await res.json();
            if (data.status === 'success') {
                container.style.display = 'none';
                resultImg.src = 'data:image/png;base64,' + data.image;
                resultImg.style.display = 'block';

                const p = data.pose;
                poseInfo.innerHTML = `<b>Bolt Pose:</b> x=${p.x.toFixed(1)}, y=${p.y.toFixed(1)}, θ=${p.theta.toFixed(2)}°, score=${p.score.toFixed(3)}`;

                let html = '';
                data.results.forEach(r => {
                    const cls = r.status === 'OK' ? 'result-ok' : 'result-fail';
                    const icon = r.status === 'OK' ? '✔' : '✘';
                    if (r.type === 'thread_analysis') {
                        if (r.length_mm !== null) {
                            html += `<div class="result-item ${cls}">
                                ${icon} #${r.id} THREAD LENGTH<br>
                                L: ${r.length_mm}mm (${r.l_ok?'✔':'✘'} Δ${r.l_diff}mm)<br>
                                Crests: ${r.n_left}L / ${r.n_right}R
                            </div>`;
                        } else {
                            html += `<div class="result-item result-fail">✘ #${r.id} THREAD: ${r.errors.join(', ')}</div>`;
                        }
                    } else if (r.value_mm !== null) {
                        html += `<div class="result-item ${cls}">
                            ${icon} #${r.id} ${r.type.toUpperCase()}<br>
                            Nominal: ${r.nominal}mm | Actual: ${r.value_mm}mm<br>
                            Diff: ${r.diff}mm | Conf: ${(r.confidence*100).toFixed(0)}%
                            ${r.errors && r.errors.length ? '<br>⚠ '+r.errors.join(', ') : ''}
                        </div>`;
                    } else {
                        html += `<div class="result-item result-fail">✘ #${r.id} ${r.type}: ${r.errors.join(', ')}</div>`;
                    }
                });
                resultsPanel.innerHTML = html;
                status("Evaluation complete.");
            } else {
                status("Error: " + (data.detail || "Unknown"));
            }
        } catch(e) { status("Error: " + e.message); }
    };

    loadRecipe();
});
