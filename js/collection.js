function renderGroups() {
    const container = document.getElementById('groups-content');
    if (activePieces.length === 0) {
        container.innerHTML = `<div class="empty-state"><div class="icon">📦</div><p>${T('upload_first')}</p></div>`;
        return;
    }
    
    const groupMode = document.getElementById('group-mode')?.value || 'cluster';
    
    // Build groups based on selected mode
    let groups = {};
    
    if (groupMode === 'cluster') {
        const clusterIds = [...new Set(activePieces.map(p => p.cluster ?? -1))].filter(c => c >= 0).sort();
        clusterIds.forEach(cid => {
            const cp = activePieces.filter(p => p.cluster === cid);
            const name = clusterNames[cid] || `Gruppe_${cid + 1}`;
            groups[cid] = { name, pieces: cp, color: CLUSTER_COLORS[cid % CLUSTER_COLORS.length] };
        });
    } else {
        const fieldMap = {
            'deco_type': { getter: p => p.deco_type || '_keine', labeler: v => v === '_keine' ? (currentLang === 'de' ? 'Keine Verzierung' : 'No decoration') : getDecoLabel(v), icon: '🎭' },
            'vessel_part': { getter: p => p.vessel_part || '_wand', labeler: v => v === '_wand' ? (currentLang === 'de' ? 'Wandscherbe' : 'Body sherd') : getPartLabel(v), icon: '🏺' },
            'deco_technique': { getter: p => p.deco_technique || '_unbestimmt', labeler: v => v === '_unbestimmt' ? (currentLang === 'de' ? 'Unbestimmt' : 'Undetermined') : getDecoTechLabel(v), icon: '🔧' },
            'material': { getter: p => p.material || '?', labeler: v => v, icon: '📦' },
        };
        const field = fieldMap[groupMode];
        if (field) {
            activePieces.forEach(p => {
                const key = field.getter(p);
                if (!groups[key]) groups[key] = { name: `${field.icon} ${field.labeler(key)}`, pieces: [], color: CLUSTER_COLORS[Object.keys(groups).length % CLUSTER_COLORS.length] };
                groups[key].pieces.push(p);
            });
        }
    }
    
    if (Object.keys(groups).length === 0) {
        container.innerHTML = `<div class="empty-state"><div class="icon">📦</div><p>No groups</p></div>`;
        return;
    }
    
    let html = '';
    Object.entries(groups).forEach(([key, group]) => {
        const cp = group.pieces;
        const color = group.color;
        const name = group.name;
        
        html += `<div class="group-card" style="border-left:4px solid ${color};">
            <div class="group-header">
                <div>
                    <span style="font-size:18px;font-weight:600;color:var(--text-primary);">${name}</span>
                </div>
                <span class="group-badge">${cp.length} ${T('pieces')}</span>
            </div>
            <div class="group-pieces">
                ${cp.slice(0, 8).map(p => `<div class="group-piece">
                    ${p.thumbnailDataUrl ? `<img src="${p.thumbnailDataUrl}">` : '<div style="width:80px;height:80px;background:var(--bg-secondary);"></div>'}
                </div>`).join('')}
            </div>
            ${groupMode === 'cluster' ? `<div class="group-actions">
                <button class="btn btn-sm btn-primary" onclick="saveGroupToDB('${key}')">💾 ${T('save')}</button>
            </div>` : ''}
        </div>`;
    });
    container.innerHTML = html;
}

function mode(arr) {
    const freq = {};
    arr.forEach(v => freq[v] = (freq[v]||0) + 1);
    return Object.entries(freq).sort((a,b) => b[1]-a[1])[0]?.[0] || 'Unknown';
}

async function saveGroupToDB(cid) {
    const data = getUserData();
    const cp = activePieces.filter(p => p.cluster === cid);
    if (cp.length === 0) { toast('Keine Fragmente in Gruppe', 'error'); return; }
    
    const name = clusterNames[cid] || `Group_${cid+1}`;
    const key = `${name}_${Date.now()}`;
    
    data.clusters = data.clusters || {};
    data.pieces = data.pieces || {};
    
    data.clusters[key] = {
        name, created: new Date().toISOString(),
        piece_ids: cp.map(p => p.id)
    };
    
    for (const p of cp) {
        const saved = { ...p };
        delete saved.imageData;
        delete saved.contour_global; // too large for localStorage
        delete saved.color_features;
        // Compress thumbnail synchronously (small JPEG)
        if (saved.thumbnailDataUrl) {
            try {
                const compressed = await compressThumbnailAsync(saved.thumbnailDataUrl, 80);
                saved.thumbnailDataUrl = compressed;
            } catch { /* keep original */ }
        }
        data.pieces[p.id] = saved;
    }
    
    try {
        saveUserData(data);
        updateDBMetrics();
        renderDatabase();
        toast(T('saved'), 'success');
    } catch (e) {
        console.error('Save error:', e);
        // If quota exceeded, try without thumbnails
        if (e.name === 'QuotaExceededError' || String(e).includes('quota') || String(e).includes('storage')) {
            toast(currentLang === 'de' 
                ? 'Versuche ohne Bilder zu speichern...'
                : 'Trying to save without images...', 'info');
            for (const pid in data.pieces) {
                delete data.pieces[pid].thumbnailDataUrl;
            }
            try {
                saveUserData(data);
                updateDBMetrics();
                renderDatabase();
                toast(T('saved') + ' (ohne Bilder)', 'success');
            } catch (e2) {
                toast(currentLang === 'de' 
                    ? 'Speicher voll! Bitte alte Daten in der Datenbank löschen.'
                    : 'Storage full! Delete old data in database.', 'error');
            }
        } else {
            toast('Speicherfehler: ' + (e.message || e), 'error');
        }
    }
}

function compressThumbnailAsync(dataUrl, maxSize) {
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => {
            try {
                const canvas = document.createElement('canvas');
                const scale = Math.min(1, maxSize / Math.max(img.width, img.height));
                canvas.width = Math.max(1, Math.round(img.width * scale));
                canvas.height = Math.max(1, Math.round(img.height * scale));
                const ctx = canvas.getContext('2d');
                ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
                resolve(canvas.toDataURL('image/jpeg', 0.5));
            } catch (e) { reject(e); }
        };
        img.onerror = () => reject(new Error('Image load failed'));
        img.src = dataUrl;
    });
}

function renderDatabase() {
    const container = document.getElementById('database-content');
    const statsBar = document.getElementById('db-stats-bar');
    const simSection = document.getElementById('sim-section');
    const data = getUserData();
    const pieces = data.pieces || {};
    const clusters = data.clusters || {};
    const pieceCount = Object.keys(pieces).length;
    const clusterCount = Object.keys(clusters).length;
    
    // Show/hide similarity section based on whether we have both active pieces and saved pieces
    if (simSection) {
        simSection.style.display = (activePieces.length > 0 && pieceCount > 0) ? '' : 'none';
    }
    const reidSection = document.getElementById('reid-section');
    if (reidSection) {
        reidSection.style.display = (activePieces.length > 0 && pieceCount > 0) ? '' : 'none';
    }
    
    if (pieceCount === 0) {
        container.innerHTML = `<div class="empty-state"><div class="icon">💾</div>
            <p id="database-empty-text">${currentLang === 'de' ? 'Noch leer — speichere Fragmente über „💾 Speichern" in der Galerie' : 'Empty — save fragments via "💾 Save" in the gallery'}</p></div>`;
        if (statsBar) statsBar.style.display = 'none';
        return;
    }
    
    // Stats
    if (statsBar) {
        statsBar.style.display = 'flex';
        const materials = new Set(Object.values(pieces).map(p => p.material).filter(Boolean));
        const dbJson = JSON.stringify(data);
        const sizeKB = Math.round(dbJson.length / 1024);
        
        document.getElementById('db-stat-pieces').textContent = pieceCount;
        document.getElementById('db-stat-groups').textContent = clusterCount;
        document.getElementById('db-stat-materials').textContent = materials.size;
        document.getElementById('db-stat-size').textContent = sizeKB;
    }
    
    // Render clusters with their pieces
    let html = '';
    
    // Filter helper
    const matchesFilter = (p) => {
        if (dbFilterState.search) {
            const s = dbFilterState.search;
            const ctx = p.context || {};
            const haystack = [p.id, p.name, p.material, p.color_name, p.munsell, p.excavation, p.vessel_part, p.deco_type, p.haptics, p.manufacturing, p.vessel_form, p.source_citation, p.form_classification, ctx.site, ctx.fundnr, ctx.finder].filter(Boolean).join(' ').toLowerCase();
            if (!haystack.includes(s)) return false;
        }
        if (dbFilterState.material && p.material !== dbFilterState.material) return false;
        if (dbFilterState.diag === 'diag' && !isDiagnostic(p)) return false;
        if (dbFilterState.diag === 'nondiag' && isDiagnostic(p)) return false;
        if (dbFilterState.diag === 'deco' && !p.has_decoration && !p.deco_type) return false;
        return true;
    };
    
    let filteredTotal = 0;
    
    if (clusterCount > 0) {
        Object.entries(clusters).forEach(([key, cluster]) => {
            let cPieces = (cluster.piece_ids || []).map(pid => pieces[pid]).filter(Boolean);
            cPieces = cPieces.filter(matchesFilter);
            filteredTotal += cPieces.length;
            if (cPieces.length === 0) return;
            
            html += `<div style="margin-bottom:24px;">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
                    <div>
                        <h3 style="font-size:16px;color:var(--text-primary);margin:0;">${cluster.name || key}</h3>
                        <span style="font-size:12px;color:var(--text-muted);">${cPieces.length} ${T('pieces')} · ${cluster.created ? new Date(cluster.created).toLocaleDateString('de-DE') : ''}</span>
                    </div>
                    <button class="btn btn-sm btn-secondary" onclick="deleteClusterFromDB('${key}')" title="Gruppe löschen">🗑️</button>
                </div>
                <div class="db-grid">`;
            
            cPieces.forEach(p => {
                const colorMap = {'Blau':'#4488cc','Rot':'#cc4444','Grün':'#44aa66','Braun':'#a0774a','Orange':'#dd8833','Gelb':'#ccaa33','Weiß':'#e8e4de','Grau':'#888','Schwarz':'#333','Violett':'#8855aa','Cyan':'#44aaaa'};
                const colorDot = colorMap[p.color_name] || '#999';
                
                html += `<div class="db-item" onclick="showPieceDetail('${p.id}')" style="cursor:pointer;">
                    <button class="db-delete" onclick="event.stopPropagation();deletePieceFromDB('${p.id}','${key}')" title="Löschen">✕</button>
                    ${p.thumbnailDataUrl ? `<img src="${p.thumbnailDataUrl}" alt="${p.id}">` : '<div style="width:100%;aspect-ratio:1;background:var(--bg-secondary);border-radius:8px;"></div>'}
                    <div class="db-id">${(p.id || '').substring(0, 11)}</div>
                    <div class="db-name">${p.name || 'Fragment'}</div>
                    <div class="db-tags">
                        <span class="db-tag material">${p.material || '?'}</span>
                        <span class="db-tag color" style="border-left-color:${colorDot};">${p.color_name || '?'}${p.munsell ? ' · ' + p.munsell : ''}</span>
                        ${p.area ? `<span class="db-tag">${Math.round(p.area)} px²</span>` : ''}
                        ${p.has_decoration ? `<span class="db-tag" style="border-left:3px solid var(--warning);">${p.deco_type ? getDecoLabel(p.deco_type) : 'Deko'}</span>` : ''}
                        ${p.vessel_part ? `<span class="db-tag" style="border-left:3px solid #8b5cf6;">${getPartLabel(p.vessel_part)}</span>` : ''}
                        ${p.haptics ? `<span class="db-tag" style="border-left:3px solid #e67e22;">🤲 ${p.haptics}</span>` : ''}
                        ${p.manufacturing ? `<span class="db-tag" style="border-left:3px solid #3498db;">🔧 ${p.manufacturing}</span>` : ''}
                        ${p.vessel_form ? `<span class="db-tag" style="border-left:3px solid #9b59b6;">${p.vessel_form}</span>` : ''}
                        ${p.weight ? `<span class="db-tag">⚖ ${p.weight}g</span>` : ''}
                    </div>
                    ${(p.context && (p.context.site || p.context.fundnr)) || p.excavation ? `<div style="font-size:9px;color:var(--text-muted);margin-top:3px;padding:2px 4px;background:var(--bg-secondary);border-radius:4px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">📍 ${p.context?.site || p.excavation || ''} ${p.context?.fundnr ? '· Fund-Nr: ' + p.context.fundnr : ''}</div>` : ''}
                    ${p.source_citation || p.form_classification ? `<div style="font-size:9px;color:var(--text-muted);margin-top:2px;padding:2px 4px;background:var(--bg-secondary);border-radius:4px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">📚 ${p.source_citation || ''} ${p.form_classification ? '· ' + p.form_classification : ''}</div>` : ''}
                    <button onclick="event.stopPropagation();publishSavedPieceToCloud('${p.id}')" class="btn btn-sm" style="width:100%;font-size:9px;padding:3px 6px;margin-top:4px;background:transparent;color:var(--accent);border:1px solid var(--accent);border-radius:6px;">☁️ ${currentLang === 'de' ? 'Veröffentlichen' : 'Publish'}</button>
                </div>`;
            });

            html += '</div></div>';
        });
    }

    // Orphan pieces (saved but not in any cluster)
    const clusteredIds = new Set();
    Object.values(clusters).forEach(c => (c.piece_ids || []).forEach(id => clusteredIds.add(id)));
    const orphans = Object.entries(pieces).filter(([pid]) => !clusteredIds.has(pid));
    
    if (orphans.length > 0) {
        html += `<div style="margin-top:24px;">
            <h3 style="font-size:16px;color:var(--text-muted);margin-bottom:12px;">${currentLang === 'de' ? 'Einzelfragmente' : 'Individual fragments'} (${orphans.length})</h3>
            <div class="db-grid">`;
        orphans.forEach(([pid, p]) => {
            html += `<div class="db-item" onclick="showPieceDetail('${pid}')" style="cursor:pointer;">
                <button class="db-delete" onclick="event.stopPropagation();deletePieceFromDB('${pid}',null)" title="Löschen">✕</button>
                ${p.thumbnailDataUrl ? `<img src="${p.thumbnailDataUrl}">` : '<div style="width:100%;aspect-ratio:1;background:var(--bg-secondary);border-radius:8px;"></div>'}
                <div class="db-id">${pid.substring(0, 11)}</div>
                <div class="db-name">${p.name || 'Fragment'}</div>
                <div class="db-tags">
                    <span class="db-tag material">${p.material || '?'}</span>
                    <span class="db-tag color">${p.color_name || '?'}</span>
                    ${p.haptics ? `<span class="db-tag" style="border-left:3px solid #e67e22;">🤲 ${p.haptics}</span>` : ''}
                    ${p.manufacturing ? `<span class="db-tag" style="border-left:3px solid #3498db;">🔧 ${p.manufacturing}</span>` : ''}
                    ${p.vessel_form ? `<span class="db-tag" style="border-left:3px solid #9b59b6;">${p.vessel_form}</span>` : ''}
                    ${p.weight ? `<span class="db-tag">⚖ ${p.weight}g</span>` : ''}
                </div>
                ${(p.context && (p.context.site || p.context.fundnr)) || p.excavation ? `<div style="font-size:9px;color:var(--text-muted);margin-top:3px;padding:2px 4px;background:var(--bg-secondary);border-radius:4px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">📍 ${p.context?.site || p.excavation || ''} ${p.context?.fundnr ? '· Fund-Nr: ' + p.context.fundnr : ''}</div>` : ''}
                ${p.source_citation || p.form_classification ? `<div style="font-size:9px;color:var(--text-muted);margin-top:2px;padding:2px 4px;background:var(--bg-secondary);border-radius:4px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">📚 ${p.source_citation || ''} ${p.form_classification ? '· ' + p.form_classification : ''}</div>` : ''}
                <button onclick="event.stopPropagation();publishSavedPieceToCloud('${pid}')" class="btn btn-sm" style="width:100%;font-size:9px;padding:3px 6px;margin-top:4px;background:transparent;color:var(--accent);border:1px solid var(--accent);border-radius:6px;">☁️ ${currentLang === 'de' ? 'Veröffentlichen' : 'Publish'}</button>
            </div>`;
        });
        html += '</div></div>';
    }
    
    container.innerHTML = html;
    
    // Update search count
    const countEl = document.getElementById('db-search-count');
    if (countEl) {
        const hasFilter = dbFilterState.search || dbFilterState.material || dbFilterState.diag;
        countEl.textContent = hasFilter 
            ? `${filteredTotal} von ${pieceCount} Fragmenten angezeigt` 
            : '';
    }
}

function deletePieceFromDB(pid, clusterKey) {
    if (!confirm(currentLang === 'de' ? `Fragment ${pid} wirklich löschen?` : `Delete fragment ${pid}?`)) return;
    const data = getUserData();
    if (data.pieces) delete data.pieces[pid];
    if (clusterKey && data.clusters && data.clusters[clusterKey]) {
        data.clusters[clusterKey].piece_ids = (data.clusters[clusterKey].piece_ids || []).filter(id => id !== pid);
        if (data.clusters[clusterKey].piece_ids.length === 0) delete data.clusters[clusterKey];
    }
    saveUserData(data);
    renderDatabase();
    toast(currentLang === 'de' ? 'Fragment gelöscht' : 'Fragment deleted', 'info');
}

function deleteClusterFromDB(key) {
    if (!confirm(currentLang === 'de' ? 'Gruppe und alle Fragmente löschen?' : 'Delete group and all fragments?')) return;
    const data = getUserData();
    if (data.clusters && data.clusters[key]) {
        const pids = data.clusters[key].piece_ids || [];
        pids.forEach(pid => { if (data.pieces) delete data.pieces[pid]; });
        delete data.clusters[key];
    }
    saveUserData(data);
    renderDatabase();
    toast(currentLang === 'de' ? 'Gruppe gelöscht' : 'Group deleted', 'info');
}

