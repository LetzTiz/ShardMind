// ==================================================
// ANALYSIS (calls Python via PyScript)
// ==================================================
async function runAnalysis() {
    if (uploadedFiles.length === 0) {
        toast(T('upload_first'), 'error');
        return;
    }
    
    if (!pyReady) {
        const elapsed = Math.round((Date.now() - pyLoadStartTime) / 1000);
        const statusBar = document.getElementById('py-status-bar');
        const isError = statusBar && statusBar.classList.contains('error');
        
        if (isError) {
            toast(currentLang === 'de' 
                ? 'Python-Umgebung konnte nicht geladen werden. Bitte Seite neu laden (Retry-Button in der Sidebar).'
                : 'Python environment failed to load. Please reload the page (Retry button in sidebar).', 
                'error');
        } else {
            toast(currentLang === 'de'
                ? `Python-Umgebung lädt noch (${elapsed}s). Bitte warten — die Pakete werden heruntergeladen (~50 MB).`
                : `Python environment still loading (${elapsed}s). Please wait — packages are downloading (~50 MB).`,
                'info');
        }
        return;
    }
    
    const progress = document.getElementById('analysis-progress');
    const progressBar = document.getElementById('progress-bar-inner');
    const progressText = document.getElementById('progress-text');
    progress.style.display = '';
    progressText.textContent = T('analyzing');
    progressBar.style.width = '10%';
    
    const minArea = parseInt(document.getElementById('slider-min-size').value);
    const threshold = parseInt(document.getElementById('slider-cluster-sens').value);
    const separation = parseFloat(document.getElementById('slider-separation').value) / 10;
    const mode = document.getElementById('select-mode').value;
    const project = document.getElementById('input-project').value;
    
    activePieces = [];
    const analysisStartTime = Date.now();
    
    for (let i = 0; i < uploadedFiles.length; i++) {
        progressText.textContent = `${T('analyzing')} ${i+1}/${uploadedFiles.length}`;
        progressBar.style.width = `${(i + 1) / uploadedFiles.length * 80}%`;
        
        try {
            const fileData = await readFileAsArrayBuffer(uploadedFiles[i]);
            const uint8 = new Uint8Array(fileData);
            
            // Check file size — warn if very large
            const fileSizeMB = (uint8.length / 1024 / 1024).toFixed(1);
            if (uint8.length > 15 * 1024 * 1024) {
                progressText.textContent = currentLang === 'de' 
                    ? `⏳ Großes Bild (${fileSizeMB} MB) wird verkleinert…` 
                    : `⏳ Resizing large image (${fileSizeMB} MB)…`;
            }
            
            // Call Python analysis with timeout protection
            const result = await Promise.race([
                callPyAnalysis(uint8, minArea, mode, separation, project),
                new Promise((_, reject) => setTimeout(() => reject(new Error('timeout')), 120000))
            ]);
            
            if (result && result.length > 0) {
                activePieces.push(...result);
            }
        } catch (err) {
            console.error('Analysis error for file', uploadedFiles[i].name, err);
            const errMsg = err.message === 'timeout' 
                ? (currentLang === 'de' ? `Zeitüberschreitung bei ${uploadedFiles[i].name} — Bild zu groß?` : `Timeout for ${uploadedFiles[i].name} — image too large?`)
                : (currentLang === 'de' ? `Fehler bei ${uploadedFiles[i].name}: ${(err.message || '').substring(0, 60)}` : `Error in ${uploadedFiles[i].name}: ${(err.message || '').substring(0, 60)}`);
            toast(errMsg, 'error');
        }
    }
    
    // Cluster
    if (activePieces.length > 1) {
        try {
            const labels = await callPyClustering(activePieces, threshold);
            labels.forEach((label, i) => {
                if (i < activePieces.length) activePieces[i].cluster = label;
            });
        } catch (err) {
            console.error('Clustering error', err);
            activePieces.forEach((p, i) => p.cluster = 0);
        }
    } else if (activePieces.length === 1) {
        activePieces[0].cluster = 0;
    }
    
    progressBar.style.width = '100%';
    const analysisTime = ((Date.now() - analysisStartTime) / 1000).toFixed(1);
    const timePerFragment = activePieces.length > 0 ? ((Date.now() - analysisStartTime) / activePieces.length / 1000).toFixed(2) : '?';
    
    if (activePieces.length === 0) {
        progressText.textContent = currentLang === 'de' 
            ? `⚠️ Keine Fragmente erkannt (${analysisTime}s). Tipps: Kontrast zwischen Scherbe und Hintergrund erhöhen, Mindestgröße reduzieren, oder anderen Modus probieren.`
            : `⚠️ No fragments detected (${analysisTime}s). Tips: improve contrast between sherd and background, reduce min size, or try a different mode.`;
        toast(currentLang === 'de' ? 'Keine Fragmente erkannt — siehe Tipps in der Fortschrittsleiste' : 'No fragments detected — see tips in progress bar', 'info');
        setTimeout(() => { progress.style.display = 'none'; }, 8000);
        return;
    }
    
    progressText.textContent = `✓ ${activePieces.length} ${T('success_fragments')} (${analysisTime}s · ${timePerFragment}s/${currentLang === 'de' ? 'Fragment' : 'fragment'})`;
    
    // Tag each piece with selected material type
    const matType = MATERIAL_TYPES[selectedMaterialType];
    activePieces.forEach(p => {
        p.material_type = selectedMaterialType;
        p.material_type_name = matType ? (currentLang === 'de' ? matType.name_de : matType.name_en) : selectedMaterialType;
        // Auto-estimate orientation from curvature and shape
        p.orientation_hint = estimateOrientation(p);
    });
    
    // Generate visual fingerprints for re-identification
    for (const p of activePieces) {
        try {
            p.fingerprint = await generateVisualFingerprint(p);
        } catch(e) { /* fingerprint optional */ }
    }
    
    setTimeout(() => {
        progress.style.display = 'none';
        
        // Update metrics
        const clusterIds = [...new Set(activePieces.map(p => p.cluster ?? -1))].filter(c => c >= 0);
        document.getElementById('metric-fragments').textContent = activePieces.length;
        document.getElementById('metric-groups').textContent = clusterIds.length;
        document.getElementById('metric-project').textContent = project.substring(0, 15);
        document.getElementById('metric-time').textContent = timePerFragment + 's';
        document.getElementById('metrics-row').style.display = '';
        
        // Show batch stats
        showBatchStats(analysisTime, timePerFragment);
        
        renderGallery();
        renderGroups();
        renderReconOptions();
        renderDatabase();
        renderDecoSelection();
        
        toast(`${activePieces.length} ${T('success_fragments')} · ${analysisTime}s · ${timePerFragment}s/Fragment`, 'success');
    }, 500);
}

// ==================================================
// VISUAL FINGERPRINT & RE-IDENTIFICATION
// ==================================================
// Generate a perceptual hash for each fragment — allows re-identification
// when the same sherd is scanned/photographed again later
function generateVisualFingerprint(piece) {
    if (!piece.thumbnailDataUrl) return null;
    
    // Create a small canvas to compute fingerprint
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    const img = new Image();
    
    return new Promise((resolve) => {
        img.onload = () => {
            // Downsample to 16x16 grayscale
            canvas.width = 16;
            canvas.height = 16;
            ctx.drawImage(img, 0, 0, 16, 16);
            const data = ctx.getImageData(0, 0, 16, 16).data;
            
            // Compute average luminance
            let sum = 0;
            const grays = [];
            for (let i = 0; i < data.length; i += 4) {
                const gray = data[i] * 0.299 + data[i+1] * 0.587 + data[i+2] * 0.114;
                grays.push(gray);
                sum += gray;
            }
            const avg = sum / grays.length;
            
            // Perceptual hash: each pixel above/below average = 1/0 bit
            let hash = '';
            grays.forEach(g => hash += g >= avg ? '1' : '0');
            
            // Also store compact color signature (mean Lab values)
            canvas.width = 8;
            canvas.height = 8;
            ctx.drawImage(img, 0, 0, 8, 8);
            const d8 = ctx.getImageData(0, 0, 8, 8).data;
            let rSum = 0, gSum = 0, bSum = 0;
            const px = d8.length / 4;
            for (let i = 0; i < d8.length; i += 4) {
                rSum += d8[i]; gSum += d8[i+1]; bSum += d8[i+2];
            }
            
            const fingerprint = {
                phash: hash,
                color_sig: [Math.round(rSum/px), Math.round(gSum/px), Math.round(bSum/px)],
                area: piece.area || 0,
                curvature: piece.curvature || 0,
            };
            
            resolve(fingerprint);
        };
        img.onerror = () => resolve(null);
        img.src = piece.thumbnailDataUrl;
    });
}

// Hamming distance between two perceptual hashes
function hammingDistance(h1, h2) {
    if (!h1 || !h2 || h1.length !== h2.length) return Infinity;
    let dist = 0;
    for (let i = 0; i < h1.length; i++) {
        if (h1[i] !== h2[i]) dist++;
    }
    return dist;
}

// Search database for a matching sherd by visual fingerprint
async function searchByFingerprint(piece) {
    const fp = await generateVisualFingerprint(piece);
    if (!fp) return [];
    
    const data = getUserData();
    const dbPieces = Object.values(data.pieces || {});
    const matches = [];
    
    for (const dbP of dbPieces) {
        if (!dbP.fingerprint) continue;
        
        // Compare perceptual hash
        const hDist = hammingDistance(fp.phash, dbP.fingerprint.phash);
        const hashSim = 1 - (hDist / 256); // 256 bits
        
        // Compare color signature
        const cDist = Math.sqrt(
            (fp.color_sig[0] - dbP.fingerprint.color_sig[0])**2 +
            (fp.color_sig[1] - dbP.fingerprint.color_sig[1])**2 +
            (fp.color_sig[2] - dbP.fingerprint.color_sig[2])**2
        );
        const colorSim = Math.max(0, 1 - cDist / 441); // max dist = sqrt(255²*3)
        
        // Area similarity
        const areaSim = (fp.area > 0 && dbP.fingerprint.area > 0) 
            ? Math.min(fp.area, dbP.fingerprint.area) / Math.max(fp.area, dbP.fingerprint.area) : 0.5;
        
        // Weighted score
        const score = hashSim * 0.5 + colorSim * 0.3 + areaSim * 0.2;
        
        if (score > 0.7) {
            matches.push({ piece: dbP, score, hashSim, colorSim });
        }
    }
    
    return matches.sort((a, b) => b.score - a.score).slice(0, 5);
}

// Re-identification button handler
async function runReIdentification() {
    if (activePieces.length === 0) {
        toast(T('upload_first'), 'error');
        return;
    }
    
    const container = document.getElementById('reid-results');
    if (!container) return;
    container.innerHTML = '<p style="color:var(--text-muted);font-size:13px;">🔍 Suche nach bekannten Fragmenten...</p>';
    
    let foundCount = 0;
    let html = '';
    
    for (const piece of activePieces) {
        const matches = await searchByFingerprint(piece);
        if (matches.length > 0) {
            foundCount++;
            const best = matches[0];
            const pct = (best.score * 100).toFixed(0);
            html += `<div style="padding:10px;margin-bottom:8px;background:var(--bg-secondary);border-radius:var(--radius);border-left:3px solid ${best.score > 0.85 ? 'var(--success)' : 'var(--warning)'};">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <div>
                        <strong>${piece.id.substring(0, 11)}</strong> → 
                        <span style="color:var(--accent);">${best.piece.id.substring(0, 11)}</span>
                        <span style="color:var(--text-muted);font-size:12px;"> (${best.piece.name || ''})</span>
                    </div>
                    <span style="font-size:14px;font-weight:700;color:${best.score > 0.85 ? 'var(--success)' : 'var(--warning)'};">${pct}%</span>
                </div>
                <div style="font-size:11px;color:var(--text-muted);margin-top:4px;">
                    ${best.score > 0.85 
                        ? (currentLang === 'de' ? '✅ Sehr wahrscheinlich dieselbe Scherbe' : '✅ Very likely the same sherd') 
                        : (currentLang === 'de' ? '⚠️ Möglicherweise dieselbe Scherbe — bitte prüfen' : '⚠️ Possibly the same sherd — please verify')}
                </div>
            </div>`;
        }
    }
    
    if (foundCount === 0) {
        container.innerHTML = `<p style="color:var(--text-muted);font-size:13px;">
            ${currentLang === 'de' 
                ? '✅ Keine bekannten Fragmente gefunden — alle Stücke sind neu für die Datenbank.' 
                : '✅ No known fragments found — all pieces are new to the database.'}
        </p>`;
    } else {
        container.innerHTML = `<p style="font-size:13px;color:var(--text-primary);margin-bottom:12px;">
            <strong>${foundCount}</strong> ${currentLang === 'de' ? 'mögliche Wiedererkennung(en)' : 'possible re-identification(s)'}:
        </p>` + html;
    }
}

// ==================================================
// ORIENTATION ESTIMATION
// ==================================================
function estimateOrientation(piece) {
    // Attempt to guess if fragment is from rim, body, or base based on shape metrics
    // This is a rough heuristic — not definitive
    const curv = piece.curvature || 0;
    const sol = piece.solidity || 0;
    const circ = piece.circularity || 0;
    const area = piece.area || 0;
    const bbox = piece.bbox || [0,0,100,100];
    const aspectRatio = bbox[2] / (bbox[3] + 1);
    
    let hint = '';
    let confidence = 'low';
    
    // High curvature + thin aspect = likely rim
    if (curv > 0.012 && aspectRatio > 1.5) {
        hint = currentLang === 'de' ? 'Rand (Krümmung hoch, länglich)' : 'Rim (high curvature, elongated)';
        confidence = 'medium';
    }
    // Very flat, wide = likely base/bottom
    else if (curv < 0.003 && sol > 0.8 && aspectRatio < 1.5 && aspectRatio > 0.7) {
        hint = currentLang === 'de' ? 'Boden (flach, kompakt)' : 'Base (flat, compact)';
        confidence = 'medium';
    }
    // Medium curvature = body/wall
    else if (curv >= 0.003 && curv <= 0.012) {
        hint = currentLang === 'de' ? 'Wandung (mittlere Krümmung)' : 'Body wall (medium curvature)';
        confidence = 'low';
    }
    
    return hint ? { hint, confidence } : null;
}

// ==================================================
// BATCH STATS (Throughput Display)
// ==================================================
function showBatchStats(totalTime, timePerFrag) {
    const container = document.getElementById('gallery-content');
    if (!container || activePieces.length === 0) return;
    
    const nPieces = activePieces.length;
    const colors = [...new Set(activePieces.map(p => p.color_name).filter(Boolean))];
    const materials = [...new Set(activePieces.map(p => p.material).filter(Boolean))];
    const decoCount = activePieces.filter(p => p.has_decoration).length;
    const orientHints = activePieces.filter(p => p.orientation_hint).length;
    const diagCount = activePieces.filter(p => isDiagnostic(p)).length;
    const nonDiagCount = nPieces - diagCount;
    
    // Extrapolation for large batches (Jan's 5-6 digit scenario)
    const per1000 = (parseFloat(timePerFrag) * 1000 / 60).toFixed(1);
    const per10000 = (parseFloat(timePerFrag) * 10000 / 60).toFixed(0);
    
    const statsHtml = `<div style="background:linear-gradient(135deg, var(--bg-card), var(--bg-secondary));border:1px solid var(--border);border-radius:var(--radius-lg);padding:16px 20px;margin-bottom:20px;">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
            <div>
                <div style="font-size:11px;color:var(--text-muted);font-weight:600;letter-spacing:0.5px;text-transform:uppercase;">⚡ ${currentLang === 'de' ? 'Analyse-Statistik' : 'Analysis Stats'}</div>
                <div style="font-size:13px;color:var(--text-primary);margin-top:4px;">
                    <strong>${nPieces}</strong> ${currentLang === 'de' ? 'Fragmente' : 'fragments'} · 
                    <strong>${totalTime}s</strong> ${currentLang === 'de' ? 'gesamt' : 'total'} · 
                    <strong>${timePerFrag}s</strong> / Fragment
                </div>
            </div>
            <div style="display:flex;gap:16px;flex-wrap:wrap;">
                <div style="text-align:center;">
                    <div style="font-size:18px;font-weight:700;color:var(--accent);">${diagCount}</div>
                    <div style="font-size:10px;color:var(--text-muted);">${currentLang === 'de' ? 'Diagnostisch' : 'Diagnostic'}</div>
                </div>
                <div style="text-align:center;">
                    <div style="font-size:18px;font-weight:700;color:var(--text-muted);">${nonDiagCount}</div>
                    <div style="font-size:10px;color:var(--text-muted);">${currentLang === 'de' ? 'Wandscherben' : 'Body sherds'}</div>
                </div>
                <div style="text-align:center;">
                    <div style="font-size:18px;font-weight:700;color:var(--accent);">${decoCount}</div>
                    <div style="font-size:10px;color:var(--text-muted);">${currentLang === 'de' ? 'mit Dekor' : 'w/ decor'}</div>
                </div>
                <div style="text-align:center;">
                    <div style="font-size:18px;font-weight:700;color:var(--accent);">${colors.length}</div>
                    <div style="font-size:10px;color:var(--text-muted);">${currentLang === 'de' ? 'Farben' : 'Colors'}</div>
                </div>
            </div>
        </div>
        <div style="font-size:11px;color:var(--text-muted);margin-top:8px;padding-top:8px;border-top:1px solid var(--border);">
            📊 ${currentLang === 'de' ? 'Hochrechnung' : 'Extrapolation'}: 
            ~${per1000} min / 1.000 Fragmente · 
            ~${per10000} min / 10.000 Fragmente
        </div>
    </div>`;
    
    // Prepend to gallery
    container.insertAdjacentHTML('afterbegin', statsHtml);
    
    // Also generate inventory summary
    generateInventorySummary(container);
}

// ==================================================
// FUNDBEUTEL-INVENTARLISTE (Inventory Summary)
// ==================================================
function generateInventorySummary(container) {
    if (activePieces.length === 0) return;
    const lang = currentLang;
    
    // Morphometric statistics helper
    function calcStats(values) {
        if (values.length === 0) return null;
        const n = values.length;
        const mean = values.reduce((a, b) => a + b, 0) / n;
        const variance = values.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1 || 1);
        const sd = Math.sqrt(variance);
        const cv = mean > 0 ? (sd / mean * 100) : 0; // Coefficient of variation
        const min = Math.min(...values);
        const max = Math.max(...values);
        return { n, mean: mean.toFixed(1), sd: sd.toFixed(2), cv: cv.toFixed(1), min: min.toFixed(1), max: max.toFixed(1) };
    }
    
    // Count by vessel part
    const partCounts = {};
    activePieces.forEach(p => {
        const part = p.vessel_part || '_wand';
        const label = p.vessel_part ? getPartLabel(p.vessel_part) : (lang === 'de' ? 'Wandscherbe (unbest.)' : 'Body sherd (unident.)');
        if (!partCounts[part]) partCounts[part] = { label, count: 0, diag: 0 };
        partCounts[part].count++;
        if (isDiagnostic(p)) partCounts[part].diag++;
    });
    
    // Count by material
    const matCounts = {};
    activePieces.forEach(p => {
        const mat = p.material || '?';
        if (!matCounts[mat]) matCounts[mat] = 0;
        matCounts[mat]++;
    });
    
    // Count by color
    const colorCounts = {};
    activePieces.forEach(p => {
        const c = p.color_name || '?';
        if (!colorCounts[c]) colorCounts[c] = 0;
        colorCounts[c]++;
    });
    
    // Count by decoration type
    const decoCounts = {};
    activePieces.forEach(p => {
        if (p.deco_type && p.deco_type !== '' && p.deco_type !== 'keine') {
            const d = getDecoLabel(p.deco_type);
            if (!decoCounts[d]) decoCounts[d] = 0;
            decoCounts[d]++;
        }
    });
    
    // Total weight if any
    const totalWeight = activePieces.reduce((sum, p) => sum + (p.weight_g || 0), 0);
    
    const sortedParts = Object.entries(partCounts).sort((a, b) => b[1].count - a[1].count);
    const sortedMats = Object.entries(matCounts).sort((a, b) => b[1] - a[1]);
    const sortedColors = Object.entries(colorCounts).sort((a, b) => b[1] - a[1]);
    
    let invHtml = `<div style="background:var(--bg-card);border:1px solid var(--border);border-radius:var(--radius-lg);padding:16px 20px;margin-bottom:20px;">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
            <h4 style="font-size:14px;color:var(--text-primary);margin:0;">📋 ${lang === 'de' ? 'Fundbeutel-Inventar' : 'Find Bag Inventory'}</h4>
            <button class="btn btn-secondary" onclick="copyInventoryToClipboard()" style="font-size:11px;padding:4px 10px;">
                📋 ${lang === 'de' ? 'Kopieren' : 'Copy'}
            </button>
        </div>
        
        <table style="width:100%;border-collapse:collapse;font-size:12px;" id="inventory-table">
            <thead>
                <tr style="border-bottom:2px solid var(--border);">
                    <th style="text-align:left;padding:4px 8px;color:var(--text-muted);font-size:10px;">${lang === 'de' ? 'Typ / Bereich' : 'Type / Part'}</th>
                    <th style="text-align:right;padding:4px 8px;color:var(--text-muted);font-size:10px;">${lang === 'de' ? 'Anzahl' : 'Count'}</th>
                    <th style="text-align:right;padding:4px 8px;color:var(--text-muted);font-size:10px;">${lang === 'de' ? 'davon diag.' : 'diagnostic'}</th>
                </tr>
            </thead>
            <tbody>
                ${sortedParts.map(([key, val]) => `<tr style="border-bottom:1px solid var(--border);">
                    <td style="padding:4px 8px;">${val.label}</td>
                    <td style="text-align:right;padding:4px 8px;font-weight:600;">${val.count}</td>
                    <td style="text-align:right;padding:4px 8px;color:${val.diag > 0 ? 'var(--accent)' : 'var(--text-muted)'};">${val.diag}</td>
                </tr>`).join('')}
                <tr style="border-top:2px solid var(--accent);font-weight:700;">
                    <td style="padding:4px 8px;">${lang === 'de' ? 'Gesamt' : 'Total'}</td>
                    <td style="text-align:right;padding:4px 8px;">${activePieces.length}</td>
                    <td style="text-align:right;padding:4px 8px;color:var(--accent);">${activePieces.filter(p => isDiagnostic(p)).length}</td>
                </tr>
            </tbody>
        </table>
        
        <div style="display:flex;gap:24px;margin-top:12px;padding-top:10px;border-top:1px solid var(--border);font-size:11px;color:var(--text-muted);flex-wrap:wrap;">
            <div><strong>${lang === 'de' ? 'Material:' : 'Material:'}</strong> ${sortedMats.map(([m, c]) => `${m} (${c})`).join(', ')}</div>
            <div><strong>${lang === 'de' ? 'Farbe:' : 'Color:'}</strong> ${sortedColors.map(([c, n]) => `${c} (${n})`).join(', ')}</div>
            ${Object.keys(decoCounts).length > 0 ? `<div><strong>${lang === 'de' ? 'Dekor:' : 'Decor:'}</strong> ${Object.entries(decoCounts).map(([d, n]) => `${d} (${n})`).join(', ')}</div>` : ''}
            ${totalWeight > 0 ? `<div><strong>⚖️</strong> ${totalWeight.toFixed(1)}g ${lang === 'de' ? 'Gesamtgewicht' : 'total weight'}</div>` : ''}
        </div>
    </div>`;
    
    container.insertAdjacentHTML('afterbegin', invHtml);
}

function copyInventoryToClipboard() {
    const lang = currentLang;
    const partCounts = {};
    activePieces.forEach(p => {
        const label = p.vessel_part ? getPartLabel(p.vessel_part) : (lang === 'de' ? 'Wandscherbe' : 'Body sherd');
        if (!partCounts[label]) partCounts[label] = 0;
        partCounts[label]++;
    });
    
    let text = lang === 'de' ? 'Fundbeutel-Inventar\n' : 'Find Bag Inventory\n';
    text += '─'.repeat(30) + '\n';
    Object.entries(partCounts).sort((a,b) => b[1]-a[1]).forEach(([label, count]) => {
        text += `${label}: ${count}\n`;
    });
    text += '─'.repeat(30) + '\n';
    text += `${lang === 'de' ? 'Gesamt' : 'Total'}: ${activePieces.length}\n`;
    
    const totalWeight = activePieces.reduce((sum, p) => sum + (p.weight_g || 0), 0);
    if (totalWeight > 0) text += `${lang === 'de' ? 'Gewicht' : 'Weight'}: ${totalWeight.toFixed(1)}g\n`;
    
    text += `\nShardMind v${APP_VERSION} | ${new Date().toLocaleDateString('de-DE')}`;
    
    navigator.clipboard.writeText(text).then(() => {
        toast(lang === 'de' ? 'Inventar in Zwischenablage kopiert!' : 'Inventory copied to clipboard!', 'success');
    }).catch(() => {
        toast('Clipboard error', 'error');
    });
}

function readFileAsArrayBuffer(file) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = reject;
        reader.readAsArrayBuffer(file);
    });
}

function clearAnalysis() {
    activePieces = [];
    clusterLabels = [];
    clusterNames = {};
    reconImage = null;
    reconMatches = [];
    uploadedFiles = [];
    document.getElementById('file-input').value = '';
    document.getElementById('upload-files-list').innerHTML = '';
    document.getElementById('metrics-row').style.display = 'none';
    
    renderGallery();
    renderGroups();
    renderReconOptions();
    renderDecoSelection();
    document.getElementById('culture-results').innerHTML = '';
    document.getElementById('culture-empty').style.display = '';
    selectedDecoFragment = null;
    decoOriginalImg = null;
    decoLineArtImg = null;
    decoSvgData = null;
    
    toast('Cleared', 'info');
}

// ==================================================
// RECONSTRUCTION (calls Python)
// ==================================================
async function runReconstruction() {
    const select = document.getElementById('recon-group-select');
    if (!select) return;
    const cid = parseInt(select.value);
    const canvasSize = parseInt(document.getElementById('slider-canvas-size')?.value || 800);
    
    const rp = activePieces.filter(p => p.cluster === cid);
    if (rp.length === 0) { toast('No pieces in group', 'error'); return; }
    
    toast('Reconstructing...', 'info');
    
    try {
        const result = await callPyReconstruction(rp, canvasSize);
        if (result && result.imageDataUrl) {
            const canvas = document.getElementById('recon-canvas');
            canvas.width = canvasSize;
            canvas.height = canvasSize;
            const ctx = canvas.getContext('2d');
            const img = new Image();
            img.onload = () => {
                ctx.drawImage(img, 0, 0);
            };
            img.src = result.imageDataUrl;
            
            const matchList = document.getElementById('match-list');
            if (result.matches && result.matches.length > 0) {
                matchList.innerHTML = result.matches.slice(0, 8).map(m =>
                    `<div class="match-item">
                        <span>Teil ${m.piece_i + 1} ↔ ${m.piece_j + 1}</span>
                        <span class="match-score">${m.score.toFixed(0)}%</span>
                    </div>`
                ).join('');
            } else {
                matchList.innerHTML = '<p style="color:var(--text-muted);font-size:13px;">Circle-fitting reconstruction (no edge matching needed)</p>';
            }
            
            toast(`Reconstruction complete`, 'success');
        }
    } catch (err) {
        console.error('Reconstruction error', err);
        toast('Reconstruction error: ' + err.message, 'error');
    }
}

