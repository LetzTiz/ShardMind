// Cloud DB cache for offline/render
let _cloudCache = [];

// Check if a valid Supabase auth session exists (not a local-only account)
// Returns the session object if valid, null otherwise
async function getSupabaseSession() {
    if (!sb) return null;
    try {
        const { data: { session } } = await sb.auth.getSession();
        return session || null;
    } catch(e) { return null; }
}
async function hasSupabaseSession() {
    return !!(await getSupabaseSession());
}

// Cache the Supabase user UUID so _pieceToRow can use it synchronously
let _supabaseUserId = null;
async function ensureSupabaseUserId() {
    if (_supabaseUserId) return _supabaseUserId;
    const session = await getSupabaseSession();
    if (session?.user?.id) _supabaseUserId = session.user.id;
    return _supabaseUserId;
}

function _pieceToRow(piece) {
    const row = {
        id: smIdToUUID(piece.id),
        name: piece.name || null,
        material: piece.material || null,
        color_name: piece.color_name || null,
        munsell: piece.munsell || null,
        vessel_part: piece.vessel_part || null,
        deco_type: piece.deco_type || null,
        deco_technique: piece.deco_technique || null,
        vessel_form: piece.vessel_form || null,
        firing_atmosphere: piece.firing_atmosphere || null,
        fracture_type: piece.fracture_type || null,
        firing_hardness: piece.firing_hardness || null,
        manufacturing: piece.manufacturing || null,
        weight_g: piece.weight_g || null,
        diameter_cm: piece.diameter_cm || null,
        wall_thickness_mm: piece.wall_thickness_mm || null,
        excavation: document.getElementById('context-excavation')?.value || null,
        site: document.getElementById('context-site')?.value || null,
        thumbnail_url: piece.thumbnailDataUrl || null,
        published_by: _supabaseUserId || null,
        metadata: {}
    };
    // Store SM-ID, display name, and extra fields in metadata
    row.metadata.sm_id = piece.id;
    row.metadata.display_name = displayName || currentUser || 'Anonym';
    const skip = new Set(Object.keys(row));
    skip.add('thumbnailDataUrl_full');
    for (const [k,v] of Object.entries(piece)) {
        if (!skip.has(k) && v !== undefined) row.metadata[k] = v;
    }
    return row;
}

async function savePieceToDB(idx) {
    const piece = activePieces[idx];
    if (!piece) return;

    const data = getUserData();
    data.pieces = data.pieces || {};

    // Collect current context data from forms
    updateContextData();

    // Prepare piece for storage (remove large data)
    const saved = { ...piece };
    delete saved.imageData;
    delete saved.contour_global;
    delete saved.color_features;

    // Attach fund context to the piece
    saved.context = { ...contextData };

    // Attach excavation/site from context fields for cloud DB compatibility
    saved.excavation = contextData.site || saved.excavation || null;
    saved.site = contextData.befund || saved.site || null;

    // Compress thumbnail
    if (saved.thumbnailDataUrl) {
        try {
            saved.thumbnailDataUrl = await compressThumbnailAsync(saved.thumbnailDataUrl, 80);
        } catch { /* keep original */ }
    }

    data.pieces[piece.id] = saved;

    try {
        saveUserData(data);
        updateDBMetrics();
        if (typeof renderDatabase === 'function') renderDatabase();
        toast(currentLang === 'de' ? '💾 In Sammlung gespeichert!' : '💾 Saved to collection!', 'success');
    } catch (e) {
        if (e.name === 'QuotaExceededError' || String(e).includes('quota')) {
            delete saved.thumbnailDataUrl;
            data.pieces[piece.id] = saved;
            try {
                saveUserData(data);
                updateDBMetrics();
                if (typeof renderDatabase === 'function') renderDatabase();
                toast(currentLang === 'de' ? '💾 Gespeichert (ohne Bild)' : '💾 Saved (without image)', 'success');
            } catch (e2) {
                toast(currentLang === 'de' ? 'Speicher voll!' : 'Storage full!', 'error');
            }
        } else {
            toast('Speicherfehler: ' + (e.message || e), 'error');
        }
    }
}

async function publishSavedPieceToCloud(pieceId) {
    const data = getUserData();
    const piece = (data.pieces || {})[pieceId];
    if (!piece) { toast('Fragment nicht gefunden', 'error'); return; }

    if (!sb) initSupabase();

    if (sb && await hasSupabaseSession()) {
        await ensureSupabaseUserId();
        try {
            const row = _pieceToRow(piece);
            if (row.thumbnail_url && row.thumbnail_url.length > 500000) row.thumbnail_url = null;
            const { data: result, error } = await sb.from('fragments').upsert(row, { onConflict: 'id' });
            if (error) {
                toast(currentLang === 'de' ? `Cloud-Fehler: ${error.message}` : `Cloud error: ${error.message}`, 'error');
            } else {
                toast(currentLang === 'de' ? '☁️ In Cloud-DB veröffentlicht!' : '☁️ Published to Cloud DB!', 'success');
                return;
            }
        } catch(e) {
            toast(currentLang === 'de' ? `Verbindungsfehler: ${e.message}` : `Connection error: ${e.message}`, 'error');
        }
    }
    // Fallback: localStorage cloud DB
    const cloud = JSON.parse(localStorage.getItem('shardmind_cloud_db') || '{}');
    cloud[piece.id] = { ...piece, published_by: displayName || currentUser || 'Anonym', published_at: new Date().toISOString() };
    delete cloud[piece.id].thumbnailDataUrl_full;
    localStorage.setItem('shardmind_cloud_db', JSON.stringify(cloud));
    toast(currentLang === 'de' ? '☁️ Lokal veröffentlicht' : '☁️ Published locally', 'success');
}

async function publishToCloud(idx) {
    const piece = activePieces[idx];
    if (!piece) return;

    // Ensure Supabase is initialized
    if (!sb) initSupabase();

    if (sb && await hasSupabaseSession()) {
        await ensureSupabaseUserId();
        try {
            const row = _pieceToRow(piece);
            // Remove thumbnail if too large (>500KB base64 = ~375KB actual)
            if (row.thumbnail_url && row.thumbnail_url.length > 500000) {
                row.thumbnail_url = null;
            }
            const { data, error } = await sb.from('fragments').upsert(row, { onConflict: 'id' });
            if (error) {
                console.error('[ShardMind] Supabase publish error:', error);
                toast(currentLang === 'de' ? `Cloud-Fehler: ${error.message}` : `Cloud error: ${error.message}`, 'error');
                // Still save locally
            } else {
                toast(currentLang === 'de' ? '☁️ In Cloud-DB veröffentlicht!' : '☁️ Published to Cloud DB!', 'success');
                return;
            }
        } catch(e) {
            console.error('[ShardMind] Supabase publish exception:', e);
            toast(currentLang === 'de' ? `Verbindungsfehler: ${e.message}` : `Connection error: ${e.message}`, 'error');
        }
    } else {
        toast(currentLang === 'de' ? '⚠️ Supabase noch nicht geladen — warte kurz und versuche es nochmal' : '⚠️ Supabase not loaded yet — wait and try again', 'warning');
    }
    // Fallback: localStorage
    const cloud = JSON.parse(localStorage.getItem('shardmind_cloud_db') || '{}');
    cloud[piece.id] = { ...piece, published_by: displayName || currentUser || 'Anonym', published_at: new Date().toISOString() };
    delete cloud[piece.id].thumbnailDataUrl_full;
    localStorage.setItem('shardmind_cloud_db', JSON.stringify(cloud));
}

async function publishAllToCloud() {
    if (activePieces.length === 0) {
        toast(currentLang === 'de' ? 'Keine Fragmente zum Veröffentlichen' : 'No fragments to publish', 'info');
        return;
    }
    const confirmMsg = currentLang === 'de'
        ? `Alle ${activePieces.length} Fragmente in die Cloud-DB veröffentlichen?`
        : `Publish all ${activePieces.length} fragments to Cloud DB?`;
    if (!confirm(confirmMsg)) return;
    
    if (!sb) initSupabase();

    if (sb && await hasSupabaseSession()) {
        await ensureSupabaseUserId();
        try {
            const rows = activePieces.map(p => _pieceToRow(p));
            const { error } = await sb.from('fragments').upsert(rows, { onConflict: 'id' });
            if (error) throw error;
            toast(currentLang === 'de' ? `☁️ ${activePieces.length} Fragmente veröffentlicht!` : `☁️ ${activePieces.length} fragments published!`, 'success');
            if (document.getElementById('tab-clouddb')) renderCloudDB();
            return;
        } catch(e) {
            console.error('[ShardMind] Supabase batch publish failed:', e);
            toast(currentLang === 'de' ? `Cloud-Fehler: ${e.message}` : `Cloud error: ${e.message}`, 'error');
        }
    }
    // Fallback
    const cloud = JSON.parse(localStorage.getItem('shardmind_cloud_db') || '{}');
    activePieces.forEach(p => {
        cloud[p.id] = { ...p, published_by: displayName || currentUser || 'Anonym', published_at: new Date().toISOString() };
        delete cloud[p.id].thumbnailDataUrl_full;
    });
    localStorage.setItem('shardmind_cloud_db', JSON.stringify(cloud));
    toast(currentLang === 'de' ? `☁️ ${activePieces.length} lokal veröffentlicht` : `☁️ ${activePieces.length} published locally`, 'success');
    if (document.getElementById('tab-clouddb')) renderCloudDB();
}

async function renderCloudDB() {
    const container = document.getElementById('clouddb-content');
    if (!container) return;
    
    const searchVal = (document.getElementById('cloud-search')?.value || '').toLowerCase();
    let entries = [];
    let fromSupabase = false;
    
    // Try Supabase
    if (sb) {
        try {
            let query = sb.from('fragments').select('*').order('published_at', { ascending: false }).limit(300);
            if (searchVal) {
                query = query.or(`name.ilike.%${searchVal}%,material.ilike.%${searchVal}%,excavation.ilike.%${searchVal}%,site.ilike.%${searchVal}%,id.ilike.%${searchVal}%`);
            }
            const { data, error } = await query;
            if (!error && data) {
                entries = data;
                _cloudCache = data;
                fromSupabase = true;
            }
        } catch(e) { console.warn('[ShardMind] Supabase fetch failed:', e.message); }
    }
    
    // Fallback: localStorage
    if (!fromSupabase) {
        const cloud = JSON.parse(localStorage.getItem('shardmind_cloud_db') || '{}');
        entries = Object.values(cloud);
        if (searchVal) {
            entries = entries.filter(e =>
                (e.id || '').toLowerCase().includes(searchVal) ||
                (e.name || '').toLowerCase().includes(searchVal) ||
                (e.material || '').toLowerCase().includes(searchVal) ||
                (e.excavation || '').toLowerCase().includes(searchVal) ||
                (e.published_by || '').toLowerCase().includes(searchVal)
            );
        }
        entries.sort((a, b) => (b.published_at || '').localeCompare(a.published_at || ''));
    }
    
    // Update stats
    const statCount = document.getElementById('cloud-stat-count');
    const statUsers = document.getElementById('cloud-stat-users');
    const statSites = document.getElementById('cloud-stat-sites');
    if (statCount) statCount.textContent = entries.length;
    if (statUsers) statUsers.textContent = [...new Set(entries.map(e => e.published_by))].length;
    if (statSites) statSites.textContent = [...new Set(entries.map(e => e.excavation || e.site).filter(Boolean))].length;
    
    // Connection indicator
    const connHtml = fromSupabase
        ? '<span style="font-size:10px;color:var(--success);">🟢 Supabase verbunden</span>'
        : '<span style="font-size:10px;color:var(--warning);">🟡 Offline-Modus (localStorage)</span>';
    
    if (entries.length === 0) {
        container.innerHTML = `${connHtml}<div class="empty-state"><div class="icon">☁️</div><p>${currentLang === 'de' ? 'Noch keine Funde veröffentlicht.' : 'No finds published yet.'}</p></div>`;
        return;
    }
    
    let html = `${connHtml}<div style="font-size:11px;color:var(--text-muted);margin:8px 0;">${entries.length} ${currentLang === 'de' ? 'Funde' : 'finds'}</div>`;
    html += '<div class="gallery-grid">';
    
    entries.forEach(p => {
        const pubDate = p.published_at ? new Date(p.published_at).toLocaleDateString('de-DE') : '?';
        const isDiag = !!(p.vessel_part && p.vessel_part !== 'wand') || !!(p.deco_type && p.deco_type !== 'keine');
        const thumbSrc = p.thumbnail_url || p.thumbnailDataUrl || '';
        const thumbHtml = thumbSrc
            ? `<img class="gallery-thumb" src="${thumbSrc}" alt="${p.id}">`
            : '<div style="width:100%;aspect-ratio:1;background:var(--bg-secondary);display:flex;align-items:center;justify-content:center;font-size:24px;">🏺</div>';
        
        html += `<div class="gallery-item" style="position:relative;cursor:pointer;" onclick="showCloudPieceDetail('${p.id}')">
            <div class="gallery-item-border" style="background:${isDiag ? 'var(--accent)' : '#B0B0B0'};"></div>
            ${thumbHtml}
            <div class="gallery-info">
                <div class="gallery-id">${(p.name || (p.metadata && p.metadata.sm_id) || p.id || '?').substring(0, 20)}</div>
                <div style="font-size:10px;color:var(--text-muted);">${p.material || '?'} · ${p.color_name || '?'}</div>
                ${p.excavation ? `<div style="font-size:10px;color:var(--text-muted);">📍 ${p.excavation}</div>` : ''}
                <div style="font-size:9px;color:var(--text-muted);margin-top:2px;">👤 ${(p.metadata && p.metadata.display_name) || p.published_by || '?'} · ${pubDate}</div>
            </div>
            <div style="padding:4px 8px 8px;display:flex;gap:4px;">
                <button onclick="event.stopPropagation();importFromCloud('${p.id}')" class="btn btn-sm" style="flex:1;font-size:9px;padding:3px 6px;background:var(--accent);color:white;border:none;border-radius:6px;">📥 ${currentLang === 'de' ? 'Importieren' : 'Import'}</button>
                <button onclick="event.stopPropagation();removeFromCloud('${p.id}')" class="btn btn-sm" style="font-size:9px;padding:3px 6px;background:transparent;color:#ef4444;border:1px solid #ef4444;border-radius:6px;">🗑️</button>
            </div>
        </div>`;
    });
    
    html += '</div>';
    container.innerHTML = html;
}

async function importFromCloud(pieceId) {
    if (activePieces.find(p => p.id === pieceId || smIdToUUID(p.id) === pieceId)) {
        toast(currentLang === 'de' ? 'Fragment bereits in der Sitzung' : 'Fragment already in session', 'info');
        return;
    }
    
    // Try from cache first, then Supabase
    let piece = _cloudCache.find(p => p.id === pieceId);
    if (!piece && sb) {
        try {
            const { data } = await sb.from('fragments').select('*').eq('id', pieceId).single();
            if (data) piece = data;
        } catch(e) {}
    }
    if (!piece) {
        const cloud = JSON.parse(localStorage.getItem('shardmind_cloud_db') || '{}');
        piece = cloud[pieceId];
    }
    if (!piece) { toast('Fragment nicht gefunden', 'error'); return; }
    
    // Reconstruct thumbnailDataUrl from thumbnail_url if needed
    const imported = { ...piece, ...(piece.metadata || {}) };
    if (piece.thumbnail_url && !imported.thumbnailDataUrl) imported.thumbnailDataUrl = piece.thumbnail_url;
    // Restore SM-ID from metadata if available, otherwise keep Supabase UUID
    if (imported.sm_id) imported.id = imported.sm_id;
    delete imported.metadata;
    delete imported.sm_id;

    activePieces.push(imported);
    renderGallery();
    renderGroups();
    toast(currentLang === 'de' ? '📥 Fragment importiert!' : '📥 Fragment imported!', 'success');
}

async function removeFromCloud(pieceId) {
    const confirmMsg = currentLang === 'de' ? 'Aus Cloud-DB entfernen?' : 'Remove from Cloud DB?';
    if (!confirm(confirmMsg)) return;
    
    if (sb && await hasSupabaseSession()) {
        try {
            const { error } = await sb.from('fragments').delete().eq('id', pieceId);
            if (!error) {
                toast(currentLang === 'de' ? '🗑️ Aus Cloud-DB entfernt' : '🗑️ Removed from Cloud DB', 'info');
                renderCloudDB();
                return;
            }
        } catch(e) { console.warn('[ShardMind] Supabase delete failed:', e.message); }
    }
    // Fallback
    const cloud = JSON.parse(localStorage.getItem('shardmind_cloud_db') || '{}');
    delete cloud[pieceId];
    localStorage.setItem('shardmind_cloud_db', JSON.stringify(cloud));
    renderCloudDB();
    toast(currentLang === 'de' ? '🗑️ Lokal entfernt' : '🗑️ Removed locally', 'info');
}

async function publishDBToCloud() {
    const data = getUserData();
    const pieces = data.pieces || {};
    const keys = Object.keys(pieces);
    if (keys.length === 0) {
        toast(currentLang === 'de' ? 'Datenbank ist leer' : 'Database is empty', 'info');
        return;
    }
    const confirmMsg = currentLang === 'de'
        ? `${keys.length} gespeicherte Fragmente veröffentlichen?`
        : `Publish ${keys.length} saved fragments?`;
    if (!confirm(confirmMsg)) return;
    
    if (sb && await hasSupabaseSession()) {
        await ensureSupabaseUserId();
        try {
            const rows = keys.map(k => _pieceToRow(pieces[k]));
            const { error } = await sb.from('fragments').upsert(rows, { onConflict: 'id' });
            if (!error) {
                toast(currentLang === 'de' ? `☁️ ${keys.length} Fragmente veröffentlicht!` : `☁️ ${keys.length} fragments published!`, 'success');
                if (document.getElementById('tab-clouddb')) renderCloudDB();
                return;
            }
        } catch(e) { console.warn('[ShardMind] Supabase DB publish failed:', e.message); }
    }
    // Fallback
    const cloud = JSON.parse(localStorage.getItem('shardmind_cloud_db') || '{}');
    keys.forEach(k => { cloud[pieces[k].id || k] = { ...pieces[k], published_by: displayName || currentUser || 'Anonym', published_at: new Date().toISOString() }; });
    localStorage.setItem('shardmind_cloud_db', JSON.stringify(cloud));
    toast(currentLang === 'de' ? `☁️ ${keys.length} lokal veröffentlicht` : `☁️ ${keys.length} published locally`, 'success');
    if (document.getElementById('tab-clouddb')) renderCloudDB();
}

async function exportCloudJSON() {
    let entries = [];
    if (sb) {
        try {
            const { data } = await sb.from('fragments').select('*').order('published_at', { ascending: false });
            if (data) entries = data;
        } catch(e) {}
    }
    if (entries.length === 0) {
        const cloud = JSON.parse(localStorage.getItem('shardmind_cloud_db') || '{}');
        entries = Object.values(cloud);
    }
    if (entries.length === 0) {
        toast(currentLang === 'de' ? 'Cloud-DB ist leer' : 'Cloud DB is empty', 'info');
        return;
    }
    const obj = {};
    entries.forEach(e => obj[e.id] = e);
    const blob = new Blob([JSON.stringify(obj, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `shardmind_cloud_${new Date().toISOString().slice(0,10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
    toast(currentLang === 'de' ? '📥 Cloud-DB exportiert!' : '📥 Cloud DB exported!', 'success');
}

async function importCloudJSON(file) {
    const reader = new FileReader();
    reader.onload = async (e) => {
        try {
            const imported = JSON.parse(e.target.result);
            const entries = Object.values(imported).filter(v => v && typeof v === 'object' && v.id);
            if (entries.length === 0) { toast('Keine Funde gefunden', 'info'); return; }

            if (sb && await hasSupabaseSession()) {
                await ensureSupabaseUserId();
                try {
                    const rows = entries.map(p => ({
                        id: smIdToUUID(p.id),
                        name: p.name || null,
                        material: p.material || null,
                        color_name: p.color_name || null,
                        vessel_part: p.vessel_part || null,
                        deco_type: p.deco_type || null,
                        excavation: p.excavation || null,
                        site: p.site || null,
                        thumbnail_url: p.thumbnailDataUrl || p.thumbnail_url || null,
                        published_by: _supabaseUserId || null,
                        metadata: { ...p, sm_id: p.id, display_name: displayName || currentUser || 'Import' }
                    }));
                    const { error } = await sb.from('fragments').upsert(rows, { onConflict: 'id' });
                    if (!error) {
                        renderCloudDB();
                        toast(currentLang === 'de' ? `📥 ${entries.length} Funde importiert!` : `📥 ${entries.length} finds imported!`, 'success');
                        return;
                    }
                } catch(ex) { console.warn('[ShardMind] Supabase import failed:', ex.message); }
            }
            // Fallback
            const cloud = JSON.parse(localStorage.getItem('shardmind_cloud_db') || '{}');
            entries.forEach(v => cloud[v.id] = v);
            localStorage.setItem('shardmind_cloud_db', JSON.stringify(cloud));
            renderCloudDB();
            toast(currentLang === 'de' ? `📥 ${entries.length} Funde lokal importiert` : `📥 ${entries.length} finds imported locally`, 'success');
        } catch(err) {
            toast(currentLang === 'de' ? 'Fehler beim Import' : 'Import error', 'error');
        }
    };
    reader.readAsText(file);
}

// Bulk import: multiple images of published ceramics
async function bulkImportImages(files) {
    if (!files || files.length === 0) return;
    const source = document.getElementById('bulk-import-source')?.value || '';
    const site = document.getElementById('bulk-import-site')?.value || '';
    const progressDiv = document.getElementById('bulk-import-progress');
    const bar = document.getElementById('bulk-import-bar');
    const status = document.getElementById('bulk-import-status');
    if (progressDiv) progressDiv.style.display = 'block';

    let imported = 0;
    const total = files.length;

    for (let i = 0; i < total; i++) {
        const file = files[i];
        if (!file.type.startsWith('image/')) continue;
        if (bar) bar.style.width = `${((i + 1) / total) * 100}%`;
        if (status) status.textContent = `Verarbeite ${i + 1}/${total}: ${file.name}`;

        try {
            if (pyReady) {
                const fileData = await readFileAsArrayBuffer(file);
                const uint8 = new Uint8Array(fileData);
                const result = await Promise.race([
                    callPyAnalysis(uint8, 500, 'single', 0.5, ''),
                    new Promise((_, reject) => setTimeout(() => reject(new Error('timeout')), 60000))
                ]);
                if (result && result.length > 0) {
                    result.forEach(p => {
                        p.source_citation = source;
                        p.comparable_finds = site;
                        p.material_type = 'keramik';
                        p.imported_from = file.name;
                    });
                    activePieces.push(...result);
                    imported += result.length;
                }
            } else {
                // Fallback: create simple entry from image without Python analysis
                const dataUrl = await new Promise((resolve) => {
                    const reader = new FileReader();
                    reader.onload = (e) => resolve(e.target.result);
                    reader.readAsDataURL(file);
                });
                const piece = {
                    id: genId(),
                    name: file.name.replace(/\.[^.]+$/, ''),
                    material: 'Keramik',
                    material_type: 'keramik',
                    thumbnailDataUrl: dataUrl,
                    source_citation: source,
                    comparable_finds: site,
                    imported_from: file.name,
                    published_at: new Date().toISOString()
                };
                activePieces.push(piece);
                imported++;
            }
        } catch (err) {
            console.warn(`[ShardMind] Bulk import error for ${file.name}:`, err.message);
        }
    }

    if (status) status.textContent = currentLang === 'de'
        ? `Fertig: ${imported} Fragmente aus ${total} Bildern importiert`
        : `Done: ${imported} fragments from ${total} images imported`;
    renderGallery();
    renderGroups();
    toast(currentLang === 'de'
        ? `📚 ${imported} Fragmente importiert${source ? ` (Quelle: ${source})` : ''}`
        : `📚 ${imported} fragments imported${source ? ` (source: ${source})` : ''}`, 'success');
}

// Bulk import: PDF with ceramic images (extract pages as images)
async function bulkImportPDF(file) {
    if (!file) return;
    const progressDiv = document.getElementById('bulk-import-progress');
    const bar = document.getElementById('bulk-import-bar');
    const status = document.getElementById('bulk-import-status');
    if (progressDiv) progressDiv.style.display = 'block';
    if (status) status.textContent = 'PDF wird geladen...';

    try {
        // Use pdf.js if available, otherwise try canvas extraction
        if (!window.pdfjsLib) {
            // Try to load pdf.js dynamically
            const script = document.createElement('script');
            script.src = 'https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.min.js';
            document.head.appendChild(script);
            await new Promise((resolve, reject) => {
                script.onload = resolve;
                script.onerror = () => reject(new Error('PDF.js konnte nicht geladen werden'));
                setTimeout(reject, 15000);
            });
            pdfjsLib.GlobalWorkerOptions.workerSrc = 'https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js';
        }

        const arrayBuffer = await file.arrayBuffer();
        const pdf = await pdfjsLib.getDocument({ data: arrayBuffer }).promise;
        const totalPages = pdf.numPages;
        const source = document.getElementById('bulk-import-source')?.value || file.name;
        const site = document.getElementById('bulk-import-site')?.value || '';

        if (status) status.textContent = `PDF mit ${totalPages} Seiten — extrahiere Bilder...`;

        const imageFiles = [];
        for (let pageNum = 1; pageNum <= totalPages; pageNum++) {
            if (bar) bar.style.width = `${(pageNum / totalPages) * 50}%`;
            if (status) status.textContent = `Seite ${pageNum}/${totalPages} wird gerendert...`;

            const page = await pdf.getPage(pageNum);
            const viewport = page.getViewport({ scale: 2.0 });
            const canvas = document.createElement('canvas');
            canvas.width = viewport.width;
            canvas.height = viewport.height;
            const ctx = canvas.getContext('2d');
            await page.render({ canvasContext: ctx, viewport }).promise;

            // Convert page to blob
            const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
            const imgFile = new File([blob], `${file.name}_seite_${pageNum}.png`, { type: 'image/png' });
            imageFiles.push(imgFile);
        }

        if (status) status.textContent = `${imageFiles.length} Seiten extrahiert — analysiere Fragmente...`;
        // Now process all page images through bulk import
        await bulkImportImages(imageFiles);
    } catch (err) {
        console.error('[ShardMind] PDF import error:', err);
        toast(currentLang === 'de'
            ? `PDF-Import-Fehler: ${err.message}. Tipp: Bilder vorher aus dem PDF extrahieren und als Bilddateien laden.`
            : `PDF import error: ${err.message}. Tip: Extract images from PDF first and load as image files.`, 'error');
        if (status) status.textContent = 'Fehler beim PDF-Import';
    }
}

function toggleSelectPublish() {
    const panel = document.getElementById('select-publish-panel');
    const visible = panel.style.display !== 'none';
    panel.style.display = visible ? 'none' : 'block';
    if (!visible) renderSelectPublishList();
}

function renderSelectPublishList() {
    const list = document.getElementById('select-publish-list');
    if (!list || activePieces.length === 0) {
        if (list) list.innerHTML = `<div style="font-size:12px;color:var(--text-muted);">Keine Fragmente in der aktuellen Sitzung.</div>`;
        return;
    }
    let html = '';
    activePieces.forEach((p, idx) => {
        html += `<label style="display:flex;align-items:center;gap:8px;padding:6px 8px;border-radius:4px;cursor:pointer;font-size:12px;" 
                        onmouseover="this.style.background='var(--bg-secondary)'" onmouseout="this.style.background='transparent'">
            <input type="checkbox" class="publish-checkbox" data-idx="${idx}" checked onchange="updatePublishCount()">
            ${p.thumbnailDataUrl ? `<img src="${p.thumbnailDataUrl}" style="width:32px;height:32px;object-fit:cover;border-radius:4px;">` : '🏺'}
            <span style="flex:1;">${p.name || p.id}</span>
            <span style="color:var(--text-muted);font-size:10px;">${p.material || '?'}</span>
        </label>`;
    });
    list.innerHTML = html;
    updatePublishCount();
}

function selectAllPublish(val) {
    document.querySelectorAll('.publish-checkbox').forEach(cb => cb.checked = val);
    updatePublishCount();
}

function updatePublishCount() {
    const checked = document.querySelectorAll('.publish-checkbox:checked').length;
    const countEl = document.getElementById('select-publish-count');
    if (countEl) countEl.textContent = `${checked} ausgewählt`;
}

async function publishSelected() {
    const checkboxes = document.querySelectorAll('.publish-checkbox:checked');
    const indices = [...checkboxes].map(cb => parseInt(cb.dataset.idx));
    if (indices.length === 0) { toast('Keine Fragmente ausgewählt', 'info'); return; }
    
    if (!sb) initSupabase();
    
    if (sb) {
        try {
            const rows = indices.map(i => _pieceToRow(activePieces[i])).filter(Boolean);
            const { error } = await sb.from('fragments').upsert(rows, { onConflict: 'id' });
            if (error) throw error;
            toast(currentLang === 'de' ? `☁️ ${rows.length} Fragmente veröffentlicht!` : `☁️ ${rows.length} fragments published!`, 'success');
            document.getElementById('select-publish-panel').style.display = 'none';
            renderCloudDB();
            return;
        } catch(e) {
            toast(`Cloud-Fehler: ${e.message}`, 'error');
        }
    }
    // Fallback
    const cloud = JSON.parse(localStorage.getItem('shardmind_cloud_db') || '{}');
    indices.forEach(i => {
        const p = activePieces[i];
        if (p) { cloud[p.id] = { ...p, published_by: displayName || currentUser || 'Anonym', published_at: new Date().toISOString() }; }
    });
    localStorage.setItem('shardmind_cloud_db', JSON.stringify(cloud));
    toast(`${indices.length} Fragmente lokal veröffentlicht`, 'success');
    document.getElementById('select-publish-panel').style.display = 'none';
    renderCloudDB();
}

