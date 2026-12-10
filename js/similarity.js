// ==================================================
// SIMILARITY COMPARISON
// ==================================================

function calcPieceSimilarity(a, b) {
    // Compare two pieces based on available features
    // Returns 0..1 score (1 = identical)
    let score = 0;
    let weights = 0;
    
    // Material match (weight: 3)
    if (a.material && b.material) {
        score += (a.material === b.material ? 1 : 0) * 3;
        weights += 3;
    }
    
    // Color match (weight: 2.5)
    if (a.color_name && b.color_name) {
        if (a.color_name === b.color_name) {
            score += 2.5;
        } else {
            // Partial match for similar colors
            const similar = {
                'Braun': ['Orange', 'Rot'], 'Orange': ['Braun', 'Rot', 'Gelb'],
                'Rot': ['Orange', 'Braun'], 'Gelb': ['Orange', 'Braun'],
                'Grau': ['Schwarz', 'Weiß'], 'Schwarz': ['Grau'],
                'Weiß': ['Grau'], 'Blau': ['Cyan', 'Violett'],
                'Violett': ['Blau'], 'Grün': ['Cyan'],
            };
            if ((similar[a.color_name] || []).includes(b.color_name)) {
                score += 1.2; // partial match
            }
        }
        weights += 2.5;
    }
    
    // Area similarity (weight: 2) — ratio-based
    if (a.area && b.area && a.area > 0 && b.area > 0) {
        const ratio = Math.min(a.area, b.area) / Math.max(a.area, b.area);
        score += ratio * 2;
        weights += 2;
    }
    
    // Curvature similarity (weight: 1.5)
    if (a.curvature !== undefined && b.curvature !== undefined) {
        const diff = Math.abs(a.curvature - b.curvature);
        const sim = Math.max(0, 1 - diff / 0.02); // 0.02 = max expected difference
        score += sim * 1.5;
        weights += 1.5;
    }
    
    // Solidity similarity (weight: 1)
    if (a.solidity && b.solidity) {
        const diff = Math.abs(a.solidity - b.solidity);
        score += Math.max(0, 1 - diff / 0.3) * 1;
        weights += 1;
    }
    
    // Circularity similarity (weight: 1)
    if (a.circularity && b.circularity) {
        const diff = Math.abs(a.circularity - b.circularity);
        score += Math.max(0, 1 - diff / 0.3) * 1;
        weights += 1;
    }
    
    // Decoration match (weight: 1.5)
    if (a.has_decoration !== undefined && b.has_decoration !== undefined) {
        score += (a.has_decoration === b.has_decoration ? 1 : 0) * 1.5;
        weights += 1.5;
    }
    
    // Decoration TYPE match (weight: 2) — more specific than just has/hasn't
    if (a.deco_type && b.deco_type && a.deco_type !== '' && b.deco_type !== '') {
        score += (a.deco_type === b.deco_type ? 1 : 0.2) * 2;
        weights += 2;
    }
    
    // Vessel part match (weight: 1.5)
    if (a.vessel_part && b.vessel_part && a.vessel_part !== '' && b.vessel_part !== '') {
        score += (a.vessel_part === b.vessel_part ? 1 : 0) * 1.5;
        weights += 1.5;
    }
    
    // Weight similarity (if both have weight data)
    if (a.weight_g && b.weight_g && a.weight_g > 0 && b.weight_g > 0) {
        const wRatio = Math.min(a.weight_g, b.weight_g) / Math.max(a.weight_g, b.weight_g);
        score += wRatio * 1.0;
        weights += 1.0;
    }
    
    // Haptics match
    if (a.haptics && b.haptics && a.haptics !== '' && b.haptics !== '') {
        score += (a.haptics === b.haptics ? 1 : 0) * 1.5;
        weights += 1.5;
    }
    
    return weights > 0 ? score / weights : 0;
}

function runSimilarityComparison() {
    const data = getUserData();
    const dbPieces = data.pieces || {};
    const dbPieceList = Object.entries(dbPieces);
    const resultsDiv = document.getElementById('sim-results');
    
    if (activePieces.length === 0 || dbPieceList.length === 0) {
        resultsDiv.innerHTML = `<p style="color:var(--text-muted);">${currentLang === 'de' ? 'Keine Vergleichsdaten vorhanden.' : 'No comparison data available.'}</p>`;
        return;
    }
    
    // For each active piece, find best matches in DB
    const allMatches = [];
    
    activePieces.forEach(active => {
        const matches = [];
        dbPieceList.forEach(([dbId, dbPiece]) => {
            // Skip if same piece
            if (dbPiece.id === active.id) return;
            const sim = calcPieceSimilarity(active, dbPiece);
            if (sim > 0.3) { // minimum threshold
                matches.push({ dbId, dbPiece, similarity: sim });
            }
        });
        matches.sort((a, b) => b.similarity - a.similarity);
        if (matches.length > 0) {
            allMatches.push({ active, topMatches: matches.slice(0, 3) });
        }
    });
    
    // Sort by best match score
    allMatches.sort((a, b) => (b.topMatches[0]?.similarity || 0) - (a.topMatches[0]?.similarity || 0));
    
    if (allMatches.length === 0) {
        resultsDiv.innerHTML = `<div class="empty-state" style="padding:30px;">
            <div class="icon">🔍</div>
            <p>${currentLang === 'de' ? 'Keine ähnlichen Fragmente in der Datenbank gefunden (Schwelle: 30%).' : 'No similar fragments found in database (threshold: 30%).'}</p>
        </div>`;
        return;
    }
    
    let html = `<p style="font-size:13px;color:var(--text-secondary);margin-bottom:16px;">
        ${allMatches.length} ${currentLang === 'de' ? 'Fragmente mit Übereinstimmungen gefunden' : 'fragments with matches found'}
    </p>`;
    
    allMatches.forEach(({ active, topMatches }) => {
        topMatches.forEach(match => {
            const pct = Math.round(match.similarity * 100);
            const scoreColor = pct >= 80 ? 'var(--success)' : pct >= 60 ? 'var(--warning)' : 'var(--text-muted)';
            const scoreLabel = pct >= 80 ? (currentLang === 'de' ? 'Sehr ähnlich' : 'Very similar') :
                               pct >= 60 ? (currentLang === 'de' ? 'Ähnlich' : 'Similar') :
                               (currentLang === 'de' ? 'Mäßig ähnlich' : 'Somewhat similar');
            
            // What matched?
            const reasons = [];
            if (active.material === match.dbPiece.material) reasons.push(active.material);
            if (active.color_name === match.dbPiece.color_name) reasons.push(active.color_name);
            if (active.has_decoration === match.dbPiece.has_decoration && active.has_decoration) reasons.push(currentLang === 'de' ? 'Verzierung' : 'Decoration');
            if (active.deco_type && active.deco_type === match.dbPiece.deco_type) reasons.push(getDecoLabel(active.deco_type));
            if (active.vessel_part && active.vessel_part === match.dbPiece.vessel_part) reasons.push(getPartLabel(active.vessel_part));
            
            html += `<div class="sim-match-card">
                <div class="sim-pair">
                    ${active.thumbnailDataUrl ? `<img src="${active.thumbnailDataUrl}" title="${active.id}">` : '<div style="width:80px;height:80px;background:var(--bg-secondary);border-radius:8px;"></div>'}
                    <div class="sim-arrow">⟷</div>
                    ${match.dbPiece.thumbnailDataUrl ? `<img src="${match.dbPiece.thumbnailDataUrl}" title="${match.dbId}">` : '<div style="width:80px;height:80px;background:var(--bg-secondary);border-radius:8px;"></div>'}
                </div>
                <div class="sim-match-info">
                    <div style="font-size:12px;color:var(--text-muted);">
                        <strong>${(active.id || '').substring(0, 11)}</strong> → <strong>${(match.dbId || '').substring(0, 11)}</strong>
                    </div>
                    <div style="font-size:11px;color:var(--text-muted);margin-top:2px;">
                        ${active.name || ''} → ${match.dbPiece.name || ''}
                    </div>
                    ${reasons.length ? `<div style="font-size:11px;color:var(--text-muted);margin-top:4px;">
                        ${currentLang === 'de' ? 'Übereinstimmung' : 'Match'}: ${reasons.join(', ')}</div>` : ''}
                </div>
                <div class="sim-match-score" style="color:${scoreColor};">
                    ${pct}%
                    <div style="font-size:10px;font-weight:400;">${scoreLabel}</div>
                </div>
            </div>`;
        });
    });
    
    resultsDiv.innerHTML = html;
    toast(currentLang === 'de' ? `${allMatches.length} Vergleiche gefunden` : `${allMatches.length} matches found`, 'success');
}

// ==================================================
// RECONSTRUCTION RENDERING
// ==================================================
function renderReconOptions() {
    const container = document.getElementById('recon-content');
    if (activePieces.length === 0) {
        container.innerHTML = `<div class="empty-state"><div class="icon">🧩</div><p>${T('upload_first')}</p></div>`;
        // Also update 3D panel
        document.getElementById('recon-3d-empty').style.display = '';
        document.getElementById('recon-3d-main').style.display = 'none';
        return;
    }
    
    // 3D panel: show main, hide empty
    document.getElementById('recon-3d-empty').style.display = 'none';
    document.getElementById('recon-3d-main').style.display = '';
    updateRecon3DGroupSelect();
    
    const clusterIds = [...new Set(activePieces.map(p => p.cluster ?? -1))].filter(c => c >= 0).sort();
    
    let optionsHtml = '';
    clusterIds.forEach(cid => {
        const cp = activePieces.filter(p => p.cluster === cid);
        const name = clusterNames[cid] || `Group_${cid + 1}`;
        optionsHtml += `<option value="${cid}">${name} (${cp.length} ${T('pieces')})</option>`;
    });
    
    container.innerHTML = `
        <div class="recon-container">
            <div class="recon-main">
                <div class="form-group" style="margin-bottom:16px;">
                    <label>${T('select_group')}</label>
                    <select id="recon-group-select">${optionsHtml}</select>
                </div>
                <div class="slider-group" style="margin-bottom:16px;">
                    <div class="slider-label"><span>${T('canvas_size')}</span><span id="val-canvas-size">800</span></div>
                    <input type="range" id="slider-canvas-size" min="500" max="1200" value="800" step="50"
                           oninput="document.getElementById('val-canvas-size').textContent=this.value">
                </div>
                <button class="btn btn-primary btn-full" onclick="runReconstruction()">🧩 ${T('reconstruct')}</button>
                <div class="recon-canvas-wrapper" style="margin-top:16px;" id="recon-canvas-wrapper">
                    <canvas id="recon-canvas" width="800" height="800"></canvas>
                </div>
                <button class="btn btn-secondary btn-full" style="margin-top:8px;" onclick="downloadReconImage()" id="btn-download-recon" style="display:none;">
                    📥 ${T('export_img')}
                </button>
            </div>
            <div class="recon-sidebar">
                <h4 style="margin-bottom:12px;">${T('edge_matches')}</h4>
                <div class="match-list" id="match-list"></div>
            </div>
        </div>
    `;
}

function downloadReconImage() {
    const canvas = document.getElementById('recon-canvas');
    if (!canvas) return;
    const link = document.createElement('a');
    link.download = 'reconstruction.png';
    link.href = canvas.toDataURL('image/png');
    link.click();
}

