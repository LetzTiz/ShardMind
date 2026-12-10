// ==================================================
// PROFILE DRAWING (Cross-section / Profilschnitt)
// ==================================================

let profileDrawColor = '#222222';
let profileBrushSize = 2;
let profileTool = 'pen';
let profileIsDrawing = false;
let profileLastX = 0, profileLastY = 0;
let profileHistory = [];
let profileShowGrid = true;
let profileShowSymmetry = false;
let profileInitialized = false;

function initProfileCanvas() {
    const canvas = document.getElementById('profile-canvas');
    if (!canvas || profileInitialized) return;
    
    const ctx = canvas.getContext('2d');
    
    // Draw initial grid and center line
    drawProfileBackground(ctx, canvas.width, canvas.height);
    
    // Mouse events
    canvas.addEventListener('mousedown', (e) => {
        profileIsDrawing = true;
        const rect = canvas.getBoundingClientRect();
        const sx = canvas.width / rect.width;
        const sy = canvas.height / rect.height;
        profileLastX = (e.clientX - rect.left) * sx;
        profileLastY = (e.clientY - rect.top) * sy;
        // Save state for undo
        profileHistory.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
        if (profileHistory.length > 30) profileHistory.shift();
    });
    
    canvas.addEventListener('mousemove', (e) => {
        if (!profileIsDrawing) return;
        const rect = canvas.getBoundingClientRect();
        const sx = canvas.width / rect.width;
        const sy = canvas.height / rect.height;
        const x = (e.clientX - rect.left) * sx;
        const y = (e.clientY - rect.top) * sy;
        
        ctx.beginPath();
        ctx.moveTo(profileLastX, profileLastY);
        ctx.lineTo(x, y);
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        
        if (profileTool === 'eraser') {
            ctx.globalCompositeOperation = 'destination-out';
            ctx.strokeStyle = 'rgba(0,0,0,1)';
            ctx.lineWidth = profileBrushSize * 5;
        } else {
            ctx.globalCompositeOperation = 'source-over';
            ctx.strokeStyle = profileDrawColor;
            ctx.lineWidth = profileBrushSize;
        }
        ctx.stroke();
        
        // Mirror for symmetry mode
        if (profileShowSymmetry && profileTool !== 'eraser') {
            const centerX = canvas.width / 2;
            const mirrorX1 = centerX - (profileLastX - centerX);
            const mirrorX2 = centerX - (x - centerX);
            ctx.beginPath();
            ctx.moveTo(mirrorX1, profileLastY);
            ctx.lineTo(mirrorX2, y);
            ctx.strokeStyle = profileDrawColor;
            ctx.globalCompositeOperation = 'source-over';
            ctx.lineWidth = profileBrushSize;
            ctx.stroke();
        }
        
        profileLastX = x;
        profileLastY = y;
    });
    
    canvas.addEventListener('mouseup', () => { profileIsDrawing = false; });
    canvas.addEventListener('mouseleave', () => { profileIsDrawing = false; });
    
    // Touch events
    canvas.addEventListener('touchstart', (e) => {
        e.preventDefault();
        profileIsDrawing = true;
        const rect = canvas.getBoundingClientRect();
        const sx = canvas.width / rect.width;
        const sy = canvas.height / rect.height;
        profileLastX = (e.touches[0].clientX - rect.left) * sx;
        profileLastY = (e.touches[0].clientY - rect.top) * sy;
        profileHistory.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
        if (profileHistory.length > 30) profileHistory.shift();
    }, { passive: false });
    
    canvas.addEventListener('touchmove', (e) => {
        e.preventDefault();
        if (!profileIsDrawing) return;
        const rect = canvas.getBoundingClientRect();
        const sx = canvas.width / rect.width;
        const sy = canvas.height / rect.height;
        const x = (e.touches[0].clientX - rect.left) * sx;
        const y = (e.touches[0].clientY - rect.top) * sy;
        ctx.beginPath();
        ctx.moveTo(profileLastX, profileLastY);
        ctx.lineTo(x, y);
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        if (profileTool === 'eraser') {
            ctx.globalCompositeOperation = 'destination-out';
            ctx.strokeStyle = 'rgba(0,0,0,1)';
            ctx.lineWidth = profileBrushSize * 5;
        } else {
            ctx.globalCompositeOperation = 'source-over';
            ctx.strokeStyle = profileDrawColor;
            ctx.lineWidth = profileBrushSize;
        }
        ctx.stroke();
        profileLastX = x;
        profileLastY = y;
    }, { passive: false });
    canvas.addEventListener('touchend', () => { profileIsDrawing = false; });
    
    profileInitialized = true;
}

function drawProfileBackground(ctx, w, h) {
    // Clear
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#faf8f5';
    ctx.fillRect(0, 0, w, h);
    
    // Grid
    if (profileShowGrid) {
        ctx.strokeStyle = 'rgba(0,0,0,0.06)';
        ctx.lineWidth = 0.5;
        for (let x = 0; x <= w; x += 20) {
            ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
        }
        for (let y = 0; y <= h; y += 20) {
            ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
        }
    }
    
    // Center line (vertical)
    ctx.strokeStyle = 'rgba(200,50,50,0.4)';
    ctx.lineWidth = 1;
    ctx.setLineDash([8, 4]);
    ctx.beginPath(); ctx.moveTo(w / 2, 0); ctx.lineTo(w / 2, h); ctx.stroke();
    ctx.setLineDash([]);
    
    // Baseline
    const baseY = h * 0.85;
    ctx.strokeStyle = 'rgba(0,0,0,0.15)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(20, baseY); ctx.lineTo(w - 20, baseY); ctx.stroke();
    
    // Scale label
    ctx.fillStyle = 'rgba(0,0,0,0.3)';
    ctx.font = '11px "DM Sans", sans-serif';
    ctx.textAlign = 'center';
    const scaleSelect = document.getElementById('profile-scale');
    const scale = scaleSelect ? scaleSelect.value : '1:2';
    ctx.fillText(`M. ${scale}`, w / 2, h - 8);
    ctx.fillText('Mittellinie', w / 2, 14);
    
    // Symmetry indicator
    if (profileShowSymmetry) {
        ctx.fillStyle = 'rgba(200,50,50,0.25)';
        ctx.fillText('↔ Symmetrie aktiv', w / 2, 28);
    }
}

function setProfileTool(tool, btn) {
    profileTool = tool;
    document.querySelectorAll('#tab-profile .three-toggle').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const canvas = document.getElementById('profile-canvas');
    if (canvas) canvas.style.cursor = tool === 'eraser' ? 'cell' : 'crosshair';
}

function undoProfile() {
    if (profileHistory.length === 0) return;
    const canvas = document.getElementById('profile-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const prev = profileHistory.pop();
    ctx.putImageData(prev, 0, 0);
}

function clearProfile() {
    const canvas = document.getElementById('profile-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    profileHistory.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
    drawProfileBackground(ctx, canvas.width, canvas.height);
}

function toggleProfileGrid() {
    profileShowGrid = !profileShowGrid;
    // Redraw background while preserving drawing
    toast(profileShowGrid ? 'Raster ein' : 'Raster aus', 'info');
}

function toggleProfileSymmetry() {
    profileShowSymmetry = !profileShowSymmetry;
    toast(profileShowSymmetry ? 'Symmetrie-Modus ein' : 'Symmetrie-Modus aus', 'info');
    // Update label
    const canvas = document.getElementById('profile-canvas');
    if (canvas) {
        const ctx = canvas.getContext('2d');
        // Redraw symmetry indicator
        if (profileShowSymmetry) {
            ctx.fillStyle = 'rgba(200,50,50,0.25)';
            ctx.font = '11px "DM Sans", sans-serif';
            ctx.textAlign = 'center';
            ctx.fillText('↔ Symmetrie aktiv', canvas.width / 2, 28);
        }
    }
}

function updateProfileScale() {
    // Just a label update for now
}

function loadProfileReference() {
    const select = document.getElementById('profile-fragment-select');
    const container = document.getElementById('profile-reference-img');
    if (!select || !container) return;
    
    const idx = parseInt(select.value);
    if (isNaN(idx) || !activePieces[idx]) {
        container.innerHTML = '<p style="font-size:12px;color:var(--text-muted);">Fragment als Vorlage einblenden</p>';
        return;
    }
    
    const piece = activePieces[idx];
    if (piece.thumbnailDataUrl) {
        container.innerHTML = `<img src="${piece.thumbnailDataUrl}" style="max-width:100%;border-radius:var(--radius);opacity:0.7;">`;
    }
}

function updateProfileFragmentSelect() {
    const select = document.getElementById('profile-fragment-select');
    if (!select) return;
    select.innerHTML = '<option value="">— Fragment wählen —</option>';
    activePieces.forEach((p, i) => {
        select.innerHTML += `<option value="${i}">${p.id} — ${p.name || 'Fragment'}</option>`;
    });
}

function downloadProfile(format) {
    const canvas = document.getElementById('profile-canvas');
    if (!canvas) return;
    
    if (format === 'png') {
        const link = document.createElement('a');
        link.download = `shardmind_profil_${Date.now()}.png`;
        link.href = canvas.toDataURL('image/png');
        link.click();
    } else if (format === 'svg') {
        // Simple SVG export — convert canvas to image in SVG
        const w = canvas.width, h = canvas.height;
        const dataUrl = canvas.toDataURL('image/png');
        const svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">
  <image width="${w}" height="${h}" xlink:href="${dataUrl}"/>
</svg>`;
        const blob = new Blob([svg], { type: 'image/svg+xml' });
        const link = document.createElement('a');
        link.download = `shardmind_profil_${Date.now()}.svg`;
        link.href = URL.createObjectURL(blob);
        link.click();
    }
    toast('Profilschnitt exportiert!', 'success');
}

// Profile overlay image (hand drawings / scanner)
let _profileOverlayImg = null;
let _profileOverlayOpacity = 0.4;

function loadProfileImage(file) {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = function(e) {
        const img = new Image();
        img.onload = function() {
            _profileOverlayImg = img;
            redrawProfileOverlay();
            toast(currentLang === 'de' ? '📷 Profilbild geladen — wird als Vorlage angezeigt' : '📷 Profile image loaded as overlay', 'success');
        };
        img.src = e.target.result;
    };
    reader.readAsDataURL(file);
}

function redrawProfileOverlay() {
    const canvas = document.getElementById('profile-canvas');
    if (!canvas || !_profileOverlayImg) return;
    const ctx = canvas.getContext('2d');
    // Save current drawing
    const currentDrawing = ctx.getImageData(0, 0, canvas.width, canvas.height);
    // Draw overlay image behind (clear, draw overlay, then restore drawing on top)
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.globalAlpha = _profileOverlayOpacity;
    // Fit image to canvas maintaining aspect ratio
    const scale = Math.min(canvas.width / _profileOverlayImg.width, canvas.height / _profileOverlayImg.height);
    const w = _profileOverlayImg.width * scale;
    const h = _profileOverlayImg.height * scale;
    const x = (canvas.width - w) / 2;
    const y = (canvas.height - h) / 2;
    ctx.drawImage(_profileOverlayImg, x, y, w, h);
    ctx.globalAlpha = 1.0;
    // Restore drawing on top
    ctx.putImageData(currentDrawing, 0, 0);
}

function updateProfileOverlayOpacity(val) {
    _profileOverlayOpacity = parseInt(val) / 100;
    const label = document.getElementById('profile-overlay-opacity-val');
    if (label) label.textContent = val + '%';
    if (_profileOverlayImg) redrawProfileOverlay();
}

function removeProfileOverlay() {
    _profileOverlayImg = null;
    toast(currentLang === 'de' ? 'Vorlage entfernt' : 'Overlay removed', 'info');
}

// CULTURE CLASSIFICATION
// ==================================================
let selectedCultureOverride = null;

const CRITERIA_LABELS = {
    de: {
        'has_decoration': 'Verzierung vorhanden',
        'high_curvature': 'Hohe Krümmung (dünne Wandung)',
        'low_curvature': 'Niedrige Krümmung (dicke Wandung)',
        'thick_walls': 'Dicke Wandung',
        'thin_walls': 'Dünne Wandung',
        'very_thin_walls': 'Sehr dünne Wandung',
        'regular_shape': 'Regelmäßige Form (Drehscheibe)',
        'irregular_shape': 'Unregelmäßige Form (Handarbeit)',
        'circular': 'Kreisförmig',
        'manual_override': 'Manuell zugeordnet',
    },
    en: {
        'has_decoration': 'Decoration present',
        'high_curvature': 'High curvature (thin walls)',
        'low_curvature': 'Low curvature (thick walls)',
        'thick_walls': 'Thick walls',
        'thin_walls': 'Thin walls',
        'very_thin_walls': 'Very thin walls',
        'regular_shape': 'Regular shape (wheel-thrown)',
        'irregular_shape': 'Irregular shape (hand-built)',
        'circular': 'Circular',
        'manual_override': 'Manual assignment',
    }
};

function formatCriteria(raw) {
    const labels = CRITERIA_LABELS[currentLang] || CRITERIA_LABELS.de;
    if (raw.startsWith('color:')) {
        const color = raw.split(':')[1];
        return (currentLang === 'de' ? 'Farbe: ' : 'Color: ') + color;
    }
    if (raw.startsWith('material:')) {
        const mat = raw.split(':')[1];
        return 'Material: ' + mat;
    }
    if (raw.startsWith('deco_type:')) {
        const dt = raw.split(':')[1];
        return (currentLang === 'de' ? 'Dekortyp: ' : 'Decor type: ') + getDecoLabel(dt);
    }
    if (raw.startsWith('vessel_part:')) {
        const vp = raw.split(':')[1];
        return (currentLang === 'de' ? 'Gefäßbereich: ' : 'Vessel part: ') + getPartLabel(vp);
    }
    if (raw.startsWith('sub_dating:')) {
        const dt = raw.split(':')[1];
        return (currentLang === 'de' ? '📅 Datierung verfeinert durch: ' : '📅 Dating refined by: ') + getDecoLabel(dt);
    }
    return labels[raw] || raw.replace(/_/g, ' ');
}

function toggleCultureChip(el) {
    document.querySelectorAll('.culture-chip').forEach(c => c.classList.remove('selected'));
    if (el.classList.contains('selected')) {
        selectedCultureOverride = null;
    } else {
        el.classList.add('selected');
        selectedCultureOverride = el.dataset.culture;
    }
}

function classifyPieceCulture(piece) {
    const scores = {};

    Object.entries(CULTURE_DB).forEach(([key, culture]) => {
        let score = 0;
        const matchedCriteria = [];

        // Color matching — LOW weight: color is unreliable due to soil staining
        // (Two fitting sherds can be completely differently colored after burial)
        if (piece.color_name && culture.color_hints.includes(piece.color_name)) {
            score += 5; // Was 25, reduced per Stolle feedback
            matchedCriteria.push(`color:${piece.color_name}⚠️`);
        }

        // Material matching
        if (piece.material && culture.material_hints.includes(piece.material)) {
            score += 15;
            matchedCriteria.push(`material:${piece.material}`);
        }

        // Decoration presence
        if (piece.has_decoration) {
            score += 10;
            matchedCriteria.push('has_decoration');
        }
        
        // Decoration TYPE matching — HIGH weight: most reliable criterion
        if (piece.deco_type && piece.deco_type !== '' && piece.deco_type !== 'keine' && culture.deco_type_hints) {
            if (culture.deco_type_hints.includes(piece.deco_type)) {
                score += 30; // Was 20, increased per Stolle feedback
                matchedCriteria.push(`deco_type:${piece.deco_type}`);
            }
        }
        
        // Decoration TECHNIQUE matching — NEW
        if (piece.deco_technique && culture.deco_tech_hints) {
            if (culture.deco_tech_hints.includes(piece.deco_technique)) {
                score += 15;
                matchedCriteria.push(`deco_tech:${piece.deco_technique}`);
            }
        }
        
        // LBK-specific band type matching
        if (piece.lbk_band_type && piece.lbk_band_type !== '' && key === 'neolithic') {
            score += 25; // Very strong indicator
            matchedCriteria.push(`lbk_band:${piece.lbk_band_type}`);
        }
        
        // Vessel part can also hint at culture (e.g. Knubbe = neolithic/bronze age)
        if (piece.vessel_part) {
            if (piece.vessel_part === 'knubbe' && (key === 'neolithic' || key === 'bronze-age')) {
                score += 10; matchedCriteria.push('vessel_part:knubbe');
            }
            if (piece.vessel_part === 'henkel' && (key === 'medieval' || key === 'early-modern' || key === 'roman')) {
                score += 5; matchedCriteria.push('vessel_part:henkel');
            }
        }

        // Curvature — LOW weight: rarely informative (per Stolle)
        const curv = piece.curvature || 0;
        if (key === 'roman' || key === 'modern' || key === 'early-modern') {
            if (curv > 0.01) { score += 2; matchedCriteria.push('high_curvature↓'); }
        } else if (key === 'neolithic') {
            if (curv < 0.005) { score += 2; matchedCriteria.push('low_curvature↓'); }
        }

        // Area analysis (rough proxy for wall thickness)
        const area = piece.area || 0;
        const bbox = piece.bbox || [0,0,100,100];
        const perimeter = 2 * (bbox[2] + bbox[3]);
        const thickness_proxy = area / (perimeter + 1);

        if (key === 'neolithic' && thickness_proxy > 15) { score += 15; matchedCriteria.push('thick_walls'); }
        if (key === 'roman' && thickness_proxy < 10) { score += 15; matchedCriteria.push('thin_walls'); }
        if (key === 'modern' && thickness_proxy < 8) { score += 15; matchedCriteria.push('very_thin_walls'); }

        // Solidity (regular = wheel-thrown = later periods)
        const sol = piece.solidity || 0;
        if (sol > 0.85 && (key === 'roman' || key === 'medieval' || key === 'modern' || key === 'early-modern')) {
            score += 10; matchedCriteria.push('regular_shape');
        }
        if (sol < 0.7 && (key === 'neolithic' || key === 'bronze-age')) {
            score += 10; matchedCriteria.push('irregular_shape');
        }

        // Circularity
        const circ = piece.circularity || 0;
        if (circ > 0.7 && (key === 'roman' || key === 'modern')) {
            score += 5; matchedCriteria.push('circular');
        }

        // Compute dating refinement
        let dating = { from: culture.date_range[0], to: culture.date_range[1], refined: false, sub_period: null };
        if (piece.deco_type && culture.sub_dating && culture.sub_dating[piece.deco_type]) {
            const sub = culture.sub_dating[piece.deco_type];
            dating = { from: sub.date[0], to: sub.date[1], refined: true, sub_period: sub.period_de };
            score += 10;
            matchedCriteria.push(`sub_dating:${piece.deco_type}`);
        }
        
        // Completeness confidence modifier — more complete = more reliable
        const compMod = {
            'vollstaendig': 1.3, 'grossfragment': 1.15, 'fragment': 1.0, 
            'kleinfragment': 0.7, 'splitter': 0.4,
        };
        const modifier = compMod[piece.completeness] || 1.0;
        score = Math.round(score * modifier);

        scores[key] = { score: Math.min(score, 100), criteria: matchedCriteria, dating };
    });

    // Sort and return top matches
    const sorted = Object.entries(scores)
        .sort((a, b) => b[1].score - a[1].score)
        .filter(([, v]) => v.score > 15);

    return sorted.slice(0, 3);
}

function formatDateRange(from, to) {
    const fmtYear = (y) => {
        if (y < 0) return `${Math.abs(y)} v.Chr.`;
        if (y === 0) return 'Zeitenwende';
        return `${y} n.Chr.`;
    };
    return `${fmtYear(from)} – ${fmtYear(to)}`;
}

function runCultureClassification() {
    if (activePieces.length === 0) {
        toast(T('upload_first'), 'error');
        return;
    }

    const results = document.getElementById('culture-results');
    const empty = document.getElementById('culture-empty');
    empty.style.display = 'none';

    let html = '';
    const lang = currentLang;

    // Classify each piece
    activePieces.forEach((piece, idx) => {
        let topMatches;

        if (selectedCultureOverride) {
            topMatches = [[selectedCultureOverride, { score: 100, criteria: ['manual_override'], dating: { from: CULTURE_DB[selectedCultureOverride]?.date_range?.[0] || 0, to: CULTURE_DB[selectedCultureOverride]?.date_range?.[1] || 0, refined: false } }]];
        } else {
            topMatches = classifyPieceCulture(piece);
        }

        if (topMatches.length === 0) {
            topMatches = [['unknown', { score: 0, criteria: [], dating: { from: 0, to: 0, refined: false } }]];
        }

        const topKey = topMatches[0][0];
        const topScore = topMatches[0][1].score;
        const topCriteria = topMatches[0][1].criteria;
        const topDating = topMatches[0][1].dating || { from: 0, to: 0, refined: false };
        const culture = CULTURE_DB[topKey] || { name_de: 'Unbestimmt', name_en: 'Undetermined', icon: '❓', class: 'unknown', period: '?', criteria: {}, date_range: [0,0] };
        
        // Store dating on the piece for later use
        piece._dating = topDating;
        piece._culture_key = topKey;

        html += `<div class="culture-card ${culture.class}">
            <div class="culture-header">
                <div style="display:flex;align-items:center;gap:12px;">
                    ${piece.thumbnailDataUrl ? `<img src="${piece.thumbnailDataUrl}" style="width:50px;height:50px;object-fit:cover;border-radius:8px;">` : ''}
                    <div>
                        <div class="culture-title">${piece.id.substring(0,11)}</div>
                        <div style="font-size:12px;color:var(--text-muted);">${piece.name || 'Fragment'}${piece.vessel_part ? ' · ' + getPartLabel(piece.vessel_part) : ''}${piece.deco_type && piece.deco_type !== 'keine' ? ' · ' + getDecoLabel(piece.deco_type) : ''}</div>
                    </div>
                </div>
                <div>
                    <span class="culture-badge ${culture.class}">${culture.icon} ${lang === 'de' ? culture.name_de : culture.name_en}</span>
                    <div class="culture-confidence">${T('culture_confidence')}: ${topScore}%</div>
                </div>
            </div>

            <!-- DATING SECTION — prominent -->
            <div style="background:var(--bg-secondary);border-radius:var(--radius);padding:14px 16px;margin:12px 0;border-left:4px solid var(--accent);">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                    <div>
                        <div style="font-size:11px;color:var(--text-muted);font-weight:600;letter-spacing:0.5px;text-transform:uppercase;">📅 ${lang === 'de' ? 'Datierung' : 'Dating'}</div>
                        <div style="font-size:20px;font-weight:700;color:var(--text-primary);margin-top:2px;">
                            ${formatDateRange(topDating.from, topDating.to)}
                        </div>
                        ${topDating.refined ? `<div style="font-size:12px;color:var(--accent);margin-top:2px;">
                            ↳ ${topDating.sub_period || ''} <span style="font-size:10px;color:var(--text-muted);">(${lang === 'de' ? 'verfeinert durch Dekortyp' : 'refined by decor type'})</span>
                        </div>` : `<div style="font-size:11px;color:var(--text-muted);margin-top:2px;">
                            ${lang === 'de' ? 'Grobe Datierung — Dekortyp-Angabe kann die Datierung verfeinern' : 'Broad dating — specifying decor type can refine the date'}
                        </div>`}
                    </div>
                    <div style="text-align:center;min-width:80px;">
                        <div style="font-size:28px;font-weight:800;color:var(--accent);">${Math.abs(topDating.to - topDating.from)}</div>
                        <div style="font-size:10px;color:var(--text-muted);">${lang === 'de' ? 'Jahre Spanne' : 'year range'}</div>
                    </div>
                </div>
            </div>

            <div class="culture-details">
                <div class="culture-detail">
                    <div class="culture-detail-label">🎨 ${T('culture_decoration')}</div>
                    <div class="culture-detail-value">${culture.criteria.decoration ? (lang === 'de' ? culture.criteria.decoration.de : culture.criteria.decoration.en) : '-'}</div>
                </div>
                <div class="culture-detail">
                    <div class="culture-detail-label">🔥 ${T('culture_firing')}</div>
                    <div class="culture-detail-value">${culture.criteria.firing ? (lang === 'de' ? culture.criteria.firing.de : culture.criteria.firing.en) : '-'}</div>
                </div>
                <div class="culture-detail">
                    <div class="culture-detail-label">📐 ${T('culture_wall_thickness')}</div>
                    <div class="culture-detail-value">${culture.criteria.wall_thickness ? (lang === 'de' ? culture.criteria.wall_thickness.de : culture.criteria.wall_thickness.en) : '-'}</div>
                </div>
                <div class="culture-detail">
                    <div class="culture-detail-label">🏺 ${lang === 'de' ? 'Typische Formen' : 'Typical forms'}</div>
                    <div class="culture-detail-value">${culture.criteria.typical_forms ? (lang === 'de' ? culture.criteria.typical_forms.de : culture.criteria.typical_forms.en) : '-'}</div>
                </div>
            </div>

            <div class="culture-criteria">
                <h5>${T('culture_criteria_used')}</h5>
                <ul>
                    ${topCriteria.map(c => `<li class="match">✓ ${formatCriteria(c)}</li>`).join('')}
                </ul>
                ${topMatches.length > 1 ? `<p style="margin-top:8px;font-size:11px;color:var(--text-muted);">
                    ${lang === 'de' ? 'Weitere Möglichkeiten' : 'Other possibilities'}: 
                    ${topMatches.slice(1).map(([k, v]) => {
                        const c = CULTURE_DB[k];
                        return c ? `${c.icon} ${lang === 'de' ? c.name_de : c.name_en} (${v.score}%, ${formatDateRange(v.dating.from, v.dating.to)})` : '';
                    }).filter(Boolean).join(', ')}
                </p>` : ''}
            </div>
        </div>`;
    });

    // Add export button after results
    html += `<div style="margin-top:20px;display:flex;gap:12px;">
        <button class="btn btn-primary" onclick="exportTechnicalReport()">📄 ${lang === 'de' ? 'Technischen Schnellbericht exportieren (PDF)' : 'Export technical report (PDF)'}</button>
    </div>`;

    results.innerHTML = html;

    // Render knowledge base
    renderCultureKnowledgeBase();
}

// ==================================================
// TECHNICAL REPORT EXPORT (Schnellbericht für Firmenarchäologie)
// ==================================================
function exportTechnicalReport() {
    if (typeof jspdf === 'undefined' && typeof window.jspdf === 'undefined') {
        toast('PDF library not loaded', 'error');
        return;
    }
    if (!checkLib('jsPDF')) return;
    const { jsPDF } = window.jspdf;
    const doc = new jsPDF('p', 'mm', 'a4');
    const pageW = 210, marginL = 18, marginR = 18, contentW = pageW - marginL - marginR;
    let y = 20;
    
    // Header
    doc.setFontSize(16);
    doc.setFont('helvetica', 'bold');
    doc.text('ShardMind — Technischer Keramik-Schnellbericht', marginL, y);
    y += 8;
    doc.setFontSize(9);
    doc.setFont('helvetica', 'normal');
    doc.setTextColor(100, 100, 100);
    doc.text(`Erstellt: ${new Date().toLocaleDateString('de-DE')} | ${activePieces.length} Fragmente analysiert`, marginL, y);
    y += 4;
    doc.text(`Hinweis: Automatische Vorklassifikation — keine facharchäologische Bestimmung. Datierung vorbehaltlich Materialanalyse.`, marginL, y);
    y += 8;
    
    // Context info if available
    if (contextData.site || contextData.befund || contextData.fundnr) {
        doc.setDrawColor(200, 200, 200);
        doc.line(marginL, y, pageW - marginR, y);
        y += 6;
        doc.setTextColor(30, 30, 30);
        doc.setFontSize(11);
        doc.setFont('helvetica', 'bold');
        doc.text('Fundkontext', marginL, y);
        y += 5;
        doc.setFontSize(9);
        doc.setFont('helvetica', 'normal');
        if (contextData.site) { doc.text(`Grabungsort: ${contextData.site}`, marginL, y); y += 4; }
        if (contextData.fundnr) { doc.text(`Fundnummer: ${contextData.fundnr}`, marginL, y); y += 4; }
        if (contextData.befund) { doc.text(`Befundtyp: ${contextData.befund}`, marginL, y); y += 4; }
        if (contextData.stratum) { doc.text(`Schicht: ${contextData.stratum}`, marginL, y); y += 4; }
        if (contextData.closed !== 'unknown') { doc.text(`Geschlossener Fund: ${contextData.closed === 'yes' ? 'Ja' : 'Nein'}`, marginL, y); y += 4; }
        if (contextData.clay) { doc.text(`Warenart: ${contextData.clay}`, marginL, y); y += 4; }
        if (contextData.temper) { doc.text(`Magerung: ${contextData.temper}`, marginL, y); y += 4; }
        if (contextData.firing) { doc.text(`Brenntechnik: ${contextData.firing}`, marginL, y); y += 4; }
        y += 4;
    }
    
    // Fragment table header
    doc.setDrawColor(200, 200, 200);
    doc.line(marginL, y, pageW - marginR, y);
    y += 6;
    doc.setFontSize(11);
    doc.setFont('helvetica', 'bold');
    doc.setTextColor(30, 30, 30);
    doc.text('Fragmentliste mit Datierung', marginL, y);
    y += 6;
    
    // Table header
    doc.setFontSize(8);
    doc.setFont('helvetica', 'bold');
    doc.setFillColor(240, 240, 240);
    doc.rect(marginL, y - 3, contentW, 5, 'F');
    const cols = [marginL, marginL + 26, marginL + 56, marginL + 90, marginL + 116, marginL + 144];
    doc.text('ID', cols[0], y);
    doc.text('Material', cols[1], y);
    doc.text('Farbe (Munsell)', cols[2], y);
    doc.text('Gef.bereich', cols[3], y);
    doc.text('Dekortyp', cols[4], y);
    doc.text('Datierung', cols[5], y);
    y += 5;
    
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(7.5);
    
    activePieces.forEach((piece, idx) => {
        if (y > 270) {
            doc.addPage();
            y = 20;
        }
        
        // Alternating row bg
        if (idx % 2 === 0) {
            doc.setFillColor(248, 248, 248);
            doc.rect(marginL, y - 3, contentW, 4.5, 'F');
        }
        
        doc.setTextColor(30, 30, 30);
        
        // Mark diagnostic pieces with a dot
        if (isDiagnostic(piece)) {
            doc.setFillColor(99, 102, 241);
            doc.circle(cols[0] - 2.5, y - 1, 1, 'F');
        }
        
        doc.text((piece.id || '').substring(0, 11), cols[0], y);
        doc.text((piece.material || '?').substring(0, 14), cols[1], y);
        doc.text((piece.color_name || '?').substring(0, 10) + (piece.munsell ? ' (' + piece.munsell + ')' : ''), cols[2], y);
        doc.text(piece.vessel_part ? getPartLabel(piece.vessel_part).substring(0, 12) : '-', cols[3], y);
        doc.text(piece.deco_type ? getDecoLabel(piece.deco_type).substring(0, 14) : '-', cols[4], y);
        
        // Dating
        const dating = piece._dating;
        if (dating) {
            doc.setFont('helvetica', 'bold');
            doc.text(formatDateRange(dating.from, dating.to).substring(0, 28), cols[5], y);
            doc.setFont('helvetica', 'normal');
        } else {
            doc.text('-', cols[5], y);
        }
        
        y += 4.5;
    });
    
    y += 6;
    
    // Summary: date range across all pieces
    const allDatings = activePieces.filter(p => p._dating).map(p => p._dating);
    if (allDatings.length > 0) {
        const overallFrom = Math.min(...allDatings.map(d => d.from));
        const overallTo = Math.max(...allDatings.map(d => d.to));
        const refinedCount = allDatings.filter(d => d.refined).length;
        
        if (y > 260) { doc.addPage(); y = 20; }
        
        doc.setDrawColor(200, 200, 200);
        doc.line(marginL, y, pageW - marginR, y);
        y += 6;
        doc.setFontSize(11);
        doc.setFont('helvetica', 'bold');
        doc.text('Zusammenfassung Datierung', marginL, y);
        y += 6;
        doc.setFontSize(9);
        doc.text(`Gesamtspanne: ${formatDateRange(overallFrom, overallTo)}`, marginL, y);
        y += 5;
        doc.setFont('helvetica', 'normal');
        doc.text(`${refinedCount} von ${allDatings.length} Fragmenten mit verfeinerter Datierung (durch Dekortyp)`, marginL, y);
        y += 5;
        doc.text(`${allDatings.length - refinedCount} Fragmente nur grob datiert — Dekortyp-Bestimmung empfohlen`, marginL, y);
        y += 5;
        
        // Diagnostic breakdown
        const diagTotal = activePieces.filter(p => isDiagnostic(p)).length;
        const nonDiagTotal = activePieces.length - diagTotal;
        const withWeight = activePieces.filter(p => p.weight_g).length;
        const withHaptics = activePieces.filter(p => p.haptics).length;
        doc.setFont('helvetica', 'bold');
        doc.text(`Diagnostische Scherben: ${diagTotal} (Rand/Boden/Dekor) | Wandscherben: ${nonDiagTotal}`, marginL, y);
        doc.setFont('helvetica', 'normal');
        y += 5;
        if (withWeight > 0 || withHaptics > 0) {
            doc.text(`Manuelle Ergänzungen: ${withWeight} mit Gewicht, ${withHaptics} mit Haptik-Angabe`, marginL, y);
            y += 5;
        }
        doc.setFillColor(99, 102, 241);
        doc.circle(marginL + 1, y - 1, 1, 'F');
        doc.text('  = diagnostische Scherbe', marginL + 3, y);
        y += 8;
        
        // Culture summary
        const cultureCount = {};
        activePieces.forEach(p => {
            if (p._culture_key) {
                const c = CULTURE_DB[p._culture_key];
                const name = c ? c.name_de : p._culture_key;
                cultureCount[name] = (cultureCount[name] || 0) + 1;
            }
        });
        doc.setFontSize(9);
        Object.entries(cultureCount).sort((a,b) => b[1]-a[1]).forEach(([name, count]) => {
            doc.text(`• ${name}: ${count} Fragment${count > 1 ? 'e' : ''}`, marginL, y);
            y += 4;
        });
        
        // Inventory counts by vessel part
        y += 4;
        if (y > 260) { doc.addPage(); y = 20; }
        doc.setFont('helvetica', 'bold');
        doc.setFontSize(11);
        doc.text('Inventarliste (Fundbeutel)', marginL, y);
        y += 6;
        doc.setFont('helvetica', 'normal');
        doc.setFontSize(9);
        
        const partCounts = {};
        activePieces.forEach(p => {
            const label = p.vessel_part ? getPartLabel(p.vessel_part) : 'Wandscherbe (unbest.)';
            if (!partCounts[label]) partCounts[label] = 0;
            partCounts[label]++;
        });
        Object.entries(partCounts).sort((a,b) => b[1]-a[1]).forEach(([label, count]) => {
            doc.text(`${label}: ${count}`, marginL + 4, y);
            y += 4;
        });
        y += 2;
        doc.setFont('helvetica', 'bold');
        doc.text(`Gesamt: ${activePieces.length} Fragmente`, marginL + 4, y);
        doc.setFont('helvetica', 'normal');
        y += 4;
        const tw = activePieces.reduce((s, p) => s + (p.weight_g || 0), 0);
        if (tw > 0) { doc.text(`Gesamtgewicht: ${tw.toFixed(1)} g`, marginL + 4, y); y += 4; }
    }
    
    // Footer
    y = 287;
    doc.setFontSize(6);
    doc.setTextColor(130, 130, 130);
    doc.text(`ShardMind v${APP_VERSION} — Automatischer Schnellbericht — Keine facharchäologische Bestimmung`, marginL, y);
    doc.text(`Datierung basiert auf visuellen Merkmalen. Materialanalyse (Dünnschliff, p-RFA) kann zu abweichenden Ergebnissen führen.`, marginL, y + 3);
    
    doc.save(`shardmind_schnellbericht_${new Date().toISOString().slice(0,10)}.pdf`);
    toast(currentLang === 'de' ? 'Technischer Schnellbericht exportiert!' : 'Technical report exported!', 'success');
}

function renderCultureKnowledgeBase() {
    const container = document.getElementById('culture-kb-content');
    const lang = currentLang;
    let html = '';

    Object.entries(CULTURE_DB).forEach(([key, culture]) => {
        html += `<div class="culture-card ${culture.class}" style="padding:16px;">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
                <span style="font-size:16px;font-weight:600;">${culture.icon} ${lang === 'de' ? culture.name_de : culture.name_en}</span>
                <span style="font-size:12px;color:var(--text-muted);">${culture.period}</span>
            </div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;">
                ${Object.entries(culture.criteria).map(([ck, cv]) => `
                    <div style="padding:6px 10px;background:var(--bg-secondary);border-radius:6px;">
                        <div style="font-size:10px;color:var(--text-muted);text-transform:uppercase;">${T('culture_' + ck) || ck}</div>
                        <div style="font-size:12px;color:var(--text-secondary);">${lang === 'de' ? cv.de : cv.en}</div>
                    </div>
                `).join('')}
            </div>
        </div>`;
    });

    container.innerHTML = html;
}

// ==================================================
// DECORATION → LINE DRAWING
// ==================================================
let selectedDecoFragment = null;
let decoOriginalImg = null;
let decoLineArtImg = null;
let decoSvgData = null;

function renderDecoSelection() {
    const grid = document.getElementById('deco-select-grid');
    const empty = document.getElementById('deco-empty');
    const main = document.getElementById('deco-main');

    // Show all pieces, highlight decorated ones
    const decorated = activePieces.filter(p => p.has_decoration);
    const all = activePieces;

    if (all.length === 0) {
        empty.style.display = '';
        main.style.display = 'none';
        return;
    }

    empty.style.display = 'none';
    main.style.display = '';

    let html = '';
    all.forEach((p, idx) => {
        const isDeco = p.has_decoration;
        html += `<div class="deco-select-item ${selectedDecoFragment === idx ? 'selected' : ''}" 
                     onclick="selectDecoFragment(${idx})"
                     style="${isDeco ? 'border-color:var(--accent);' : ''}">
            ${p.thumbnailDataUrl ? `<img src="${p.thumbnailDataUrl}">` : '<div style="width:100%;aspect-ratio:1;background:var(--bg-secondary);border-radius:6px;"></div>'}
            <div class="deco-id">${p.id.substring(0,8)} ${isDeco ? '🎨' : ''}</div>
        </div>`;
    });
    grid.innerHTML = html;
}

function selectDecoFragment(idx) {
    selectedDecoFragment = idx;
    document.querySelectorAll('.deco-select-item').forEach((el, i) => {
        el.classList.toggle('selected', i === idx);
    });
}

async function runDecoExtraction() {
    if (selectedDecoFragment === null || !activePieces[selectedDecoFragment]) {
        toast(currentLang === 'de' ? 'Bitte erst ein Fragment wählen' : 'Please select a fragment first', 'error');
        return;
    }

    if (!pyReady || !window.py_extract_decoration) {
        toast(currentLang === 'de'
            ? 'Python-Umgebung noch nicht bereit. Bitte warten.'
            : 'Python environment not ready yet. Please wait.', 'error');
        return;
    }

    const piece = activePieces[selectedDecoFragment];
    const lineThickness = parseInt(document.getElementById('slider-line-thickness').value);
    const detailLevel = parseInt(document.getElementById('slider-detail-level').value);
    const edgeSensitivity = parseInt(document.getElementById('slider-edge-sensitivity').value);
    const decoType = document.getElementById('select-deco-type').value;

    toast(currentLang === 'de' ? 'Extrahiere Verzierung...' : 'Extracting decoration...', 'info');

    try {
        const result = window.py_extract_decoration(
            piece.thumbnailDataUrl,
            lineThickness,
            detailLevel,
            edgeSensitivity,
            decoType
        );

        let data;
        if (result && typeof result.toJs === 'function') {
            data = result.toJs({dict_converter: Object.fromEntries});
        } else {
            data = result;
        }

        if (data && data.lineartDataUrl) {
            decoOriginalImg = piece.thumbnailDataUrl;
            decoLineArtImg = data.lineartDataUrl;
            decoSvgData = data.svgData || null;

            // Draw original
            const canvasOrig = document.getElementById('deco-canvas-original');
            const ctxOrig = canvasOrig.getContext('2d');
            const imgOrig = new Image();
            imgOrig.onload = () => {
                canvasOrig.width = imgOrig.width;
                canvasOrig.height = imgOrig.height;
                ctxOrig.drawImage(imgOrig, 0, 0);
            };
            imgOrig.src = decoOriginalImg;

            // Draw line art
            const canvasLine = document.getElementById('deco-canvas-lineart');
            const ctxLine = canvasLine.getContext('2d');
            const imgLine = new Image();
            imgLine.onload = () => {
                canvasLine.width = imgLine.width;
                canvasLine.height = imgLine.height;
                ctxLine.drawImage(imgLine, 0, 0);
            };
            imgLine.src = decoLineArtImg;

            // Scale info
            const dims = data.dimensions || {};
            document.getElementById('deco-scale-info').textContent = `1:1 (${dims.ppmm ? dims.ppmm.toFixed(1) + ' px/mm' : 'auto'})`;
            document.getElementById('deco-dimensions').textContent = `${dims.width_mm ? dims.width_mm.toFixed(0) : '?'} × ${dims.height_mm ? dims.height_mm.toFixed(0) : '?'} mm`;

            document.getElementById('deco-result').style.display = '';
            updateDecoOverlay();
            
            // Init drawing layer
            const drawCanvas = document.getElementById('deco-canvas-draw');
            const lineartCanvas = document.getElementById('deco-canvas-lineart');
            if (drawCanvas && lineartCanvas) {
                drawCanvas.width = lineartCanvas.width;
                drawCanvas.height = lineartCanvas.height;
            }
            initDrawCanvas();
            clearDrawing();

            toast(currentLang === 'de' ? 'Strichzeichnung erstellt!' : 'Line drawing created!', 'success');
        }
    } catch (err) {
        console.error('Decoration extraction error:', err);
        toast('Error: ' + err.message, 'error');
    }
}

let overlayMode = 'lines';
function toggleOverlayMode(el, mode) {
    overlayMode = mode;
    document.querySelectorAll('.deco-overlay-toggle').forEach(t => t.classList.remove('active'));
    el.classList.add('active');
    updateDecoOverlay();
}

function updateDecoOverlay() {
    if (!decoOriginalImg || !decoLineArtImg) return;
    const canvas = document.getElementById('deco-canvas-overlay');
    const ctx = canvas.getContext('2d');
    const opacity = parseInt(document.getElementById('slider-overlay-opacity').value) / 100;

    const imgA = new Image();
    const imgB = new Image();

    const base = overlayMode === 'lines' ? decoOriginalImg : decoLineArtImg;
    const overlay = overlayMode === 'lines' ? decoLineArtImg : decoOriginalImg;

    imgA.onload = () => {
        canvas.width = imgA.width;
        canvas.height = imgA.height;
        ctx.drawImage(imgA, 0, 0);
        imgB.onload = () => {
            ctx.globalAlpha = opacity;
            ctx.drawImage(imgB, 0, 0, canvas.width, canvas.height);
            ctx.globalAlpha = 1.0;
        };
        imgB.src = overlay;
    };
    imgA.src = base;
}

function downloadDecoImage(type) {
    let canvas;
    if (type === 'lineart') canvas = document.getElementById('deco-canvas-lineart');
    else if (type === 'overlay') canvas = document.getElementById('deco-canvas-overlay');
    else return;

    const link = document.createElement('a');
    link.download = `shardmind_${type}_${Date.now()}.png`;
    link.href = canvas.toDataURL('image/png');
    link.click();
}

function downloadDecoSVG() {
    if (!decoSvgData) {
        toast('No SVG data available', 'error');
        return;
    }
    const blob = new Blob([decoSvgData], { type: 'image/svg+xml' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.download = `shardmind_decoration_${Date.now()}.svg`;
    link.href = url;
    link.click();
    URL.revokeObjectURL(url);
}

// ==================================================
// DECORATION DRAWING TOOLS
// ==================================================

let drawTool = 'pen';
let drawColor = '#222';
let drawBrushSize = 2;
let drawIsDrawing = false;
let drawLastX = 0, drawLastY = 0;
let drawInitialized = false;

function initDrawCanvas() {
    const canvas = document.getElementById('deco-canvas-draw');
    if (!canvas || drawInitialized) return;
    
    // Make draw canvas match lineart canvas size
    const lineartCanvas = document.getElementById('deco-canvas-lineart');
    if (lineartCanvas) {
        canvas.width = lineartCanvas.width;
        canvas.height = lineartCanvas.height;
    }
    
    const ctx = canvas.getContext('2d');
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    
    // Mouse events
    canvas.addEventListener('mousedown', (e) => {
        drawIsDrawing = true;
        const rect = canvas.getBoundingClientRect();
        const scaleX = canvas.width / rect.width;
        const scaleY = canvas.height / rect.height;
        drawLastX = (e.clientX - rect.left) * scaleX;
        drawLastY = (e.clientY - rect.top) * scaleY;
    });
    
    canvas.addEventListener('mousemove', (e) => {
        if (!drawIsDrawing) return;
        const rect = canvas.getBoundingClientRect();
        const scaleX = canvas.width / rect.width;
        const scaleY = canvas.height / rect.height;
        const x = (e.clientX - rect.left) * scaleX;
        const y = (e.clientY - rect.top) * scaleY;
        
        const ctx = canvas.getContext('2d');
        ctx.beginPath();
        ctx.moveTo(drawLastX, drawLastY);
        ctx.lineTo(x, y);
        
        if (drawTool === 'eraser') {
            ctx.globalCompositeOperation = 'destination-out';
            ctx.strokeStyle = 'rgba(0,0,0,1)';
            ctx.lineWidth = drawBrushSize * 4;
        } else {
            ctx.globalCompositeOperation = 'source-over';
            ctx.strokeStyle = drawColor;
            ctx.lineWidth = drawBrushSize;
        }
        ctx.stroke();
        
        drawLastX = x;
        drawLastY = y;
    });
    
    canvas.addEventListener('mouseup', () => { drawIsDrawing = false; });
    canvas.addEventListener('mouseleave', () => { drawIsDrawing = false; });
    
    // Touch events
    canvas.addEventListener('touchstart', (e) => {
        e.preventDefault();
        drawIsDrawing = true;
        const rect = canvas.getBoundingClientRect();
        const scaleX = canvas.width / rect.width;
        const scaleY = canvas.height / rect.height;
        drawLastX = (e.touches[0].clientX - rect.left) * scaleX;
        drawLastY = (e.touches[0].clientY - rect.top) * scaleY;
    }, { passive: false });
    
    canvas.addEventListener('touchmove', (e) => {
        e.preventDefault();
        if (!drawIsDrawing) return;
        const rect = canvas.getBoundingClientRect();
        const scaleX = canvas.width / rect.width;
        const scaleY = canvas.height / rect.height;
        const x = (e.touches[0].clientX - rect.left) * scaleX;
        const y = (e.touches[0].clientY - rect.top) * scaleY;
        
        const ctx = canvas.getContext('2d');
        ctx.beginPath();
        ctx.moveTo(drawLastX, drawLastY);
        ctx.lineTo(x, y);
        if (drawTool === 'eraser') {
            ctx.globalCompositeOperation = 'destination-out';
            ctx.strokeStyle = 'rgba(0,0,0,1)';
            ctx.lineWidth = drawBrushSize * 4;
        } else {
            ctx.globalCompositeOperation = 'source-over';
            ctx.strokeStyle = drawColor;
            ctx.lineWidth = drawBrushSize;
        }
        ctx.stroke();
        drawLastX = x;
        drawLastY = y;
    }, { passive: false });
    
    canvas.addEventListener('touchend', () => { drawIsDrawing = false; });
    
    drawInitialized = true;
}

function setDrawTool(tool, btn) {
    drawTool = tool;
    document.querySelectorAll('.draw-tool-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const canvas = document.getElementById('deco-canvas-draw');
    if (canvas) canvas.style.cursor = tool === 'eraser' ? 'cell' : 'crosshair';
}

function setDrawColor(color, swatch) {
    drawColor = color;
    document.querySelectorAll('.draw-color-swatch').forEach(s => s.classList.remove('active'));
    swatch.classList.add('active');
    // Also switch to pen tool
    drawTool = 'pen';
    document.querySelectorAll('.draw-tool-btn').forEach(b => b.classList.remove('active'));
    document.querySelector('.draw-tool-btn')?.classList.add('active');
}

function clearDrawing() {
    const canvas = document.getElementById('deco-canvas-draw');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
}

function mergeDrawingAndDownload() {
    const lineartCanvas = document.getElementById('deco-canvas-lineart');
    const drawCanvas = document.getElementById('deco-canvas-draw');
    if (!lineartCanvas || !drawCanvas) return;
    
    // Create merged canvas
    const merged = document.createElement('canvas');
    merged.width = lineartCanvas.width;
    merged.height = lineartCanvas.height;
    const ctx = merged.getContext('2d');
    
    // Draw lineart first, then drawing on top
    ctx.drawImage(lineartCanvas, 0, 0);
    ctx.drawImage(drawCanvas, 0, 0);
    
    const link = document.createElement('a');
    link.download = `shardmind_annotated_${Date.now()}.png`;
    link.href = merged.toDataURL('image/png');
    link.click();
    toast(currentLang === 'de' ? 'Annotierte Zeichnung gespeichert!' : 'Annotated drawing saved!', 'success');
}

