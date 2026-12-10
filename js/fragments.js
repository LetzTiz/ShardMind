// ==================================================
// GALLERY & GROUPS RENDERING
// ==================================================
const CLUSTER_COLORS = ["#E74C3C","#3498DB","#2ECC71","#F39C12","#9B59B6","#1ABC9C","#E67E22","#34495E"];

// Vessel part definitions
const VESSEL_PARTS = [
    { value: '', label_de: '— Bereich —', label_en: '— Part —', icon: '' },
    { value: 'rand', label_de: 'Rand', label_en: 'Rim', icon: '🔘' },
    { value: 'hals', label_de: 'Hals', label_en: 'Neck', icon: '📏' },
    { value: 'schulter', label_de: 'Schulter', label_en: 'Shoulder', icon: '🔶' },
    { value: 'bauch', label_de: 'Bauch', label_en: 'Body', icon: '⭕' },
    { value: 'boden', label_de: 'Boden', label_en: 'Base', icon: '⬇️' },
    { value: 'standfuss', label_de: 'Standfuß', label_en: 'Foot', icon: '🔽' },
    { value: 'henkel', label_de: 'Henkel', label_en: 'Handle', icon: '🔗' },
    { value: 'knubbe', label_de: 'Knubbe', label_en: 'Lug/Knob', icon: '⚫' },
    { value: 'ausguss', label_de: 'Ausguss', label_en: 'Spout', icon: '💧' },
    { value: 'deckel', label_de: 'Deckel', label_en: 'Lid', icon: '🔝' },
];

// Detailed rim forms (shown when vessel_part = 'rand')
const RIM_FORMS = [
    { value: '', label_de: '— Randform —', label_en: '— Rim form —' },
    { value: 'gerade', label_de: 'Gerade / Aufrecht', label_en: 'Straight / Upright' },
    { value: 'eingebogen', label_de: 'Eingebogen / Einziehend', label_en: 'Inverted / Incurving' },
    { value: 'ausgebogen', label_de: 'Ausgebogen / Ausbiegend', label_en: 'Everted / Outcurving' },
    { value: 'abgestrichen', label_de: 'Abgestrichen', label_en: 'Cut/Wiped' },
    { value: 'verdickt_aussen', label_de: 'Außen verdickt', label_en: 'Externally thickened' },
    { value: 'verdickt_innen', label_de: 'Innen verdickt', label_en: 'Internally thickened' },
    { value: 'verdickt_beids', label_de: 'Beidseitig verdickt (T-Rand)', label_en: 'T-shaped rim' },
    { value: 'spitz', label_de: 'Spitz zulaufend', label_en: 'Tapered / Pointed' },
    { value: 'gerundet', label_de: 'Gerundet', label_en: 'Rounded' },
    { value: 'facettiert', label_de: 'Facettiert / Kantig', label_en: 'Faceted / Angular' },
    { value: 'lippe', label_de: 'Mit Lippe / Kragenrand', label_en: 'Lipped / Collared' },
];

// Profile completeness: which sections are present
const PROFILE_SECTIONS = [
    { value: 'rand', label_de: 'Rand', label_en: 'Rim' },
    { value: 'hals', label_de: 'Hals', label_en: 'Neck' },
    { value: 'schulter', label_de: 'Schulter', label_en: 'Shoulder' },
    { value: 'bauch', label_de: 'Bauchwölbung', label_en: 'Belly' },
    { value: 'uebergang', label_de: 'Übergang zum Boden', label_en: 'Base transition' },
    { value: 'boden', label_de: 'Boden', label_en: 'Base' },
];

function getRimFormLabel(val) {
    const r = RIM_FORMS.find(v => v.value === val);
    return r ? (currentLang === 'de' ? r.label_de : r.label_en) : '';
}

// Vessel form types (Gefäßform)
const VESSEL_FORMS = [
    { value: '', label_de: '— Gefäßform —', label_en: '— Vessel form —' },
    { value: 'kumpf', label_de: 'Kumpf', label_en: 'Kumpf (round pot)' },
    { value: 'topf', label_de: 'Topf', label_en: 'Pot / Jar' },
    { value: 'schuessel', label_de: 'Schüssel', label_en: 'Bowl (large)' },
    { value: 'schale', label_de: 'Schale', label_en: 'Bowl (shallow)' },
    { value: 'becher', label_de: 'Becher', label_en: 'Beaker / Cup' },
    { value: 'flasche', label_de: 'Flasche', label_en: 'Bottle / Flask' },
    { value: 'terrine', label_de: 'Terrine', label_en: 'Tureen' },
    { value: 'amphore', label_de: 'Amphore', label_en: 'Amphora' },
    { value: 'krug', label_de: 'Krug', label_en: 'Jug / Pitcher' },
    { value: 'teller', label_de: 'Teller', label_en: 'Plate' },
    { value: 'siebgefaess', label_de: 'Siebgefäß', label_en: 'Sieve vessel' },
    { value: 'vorratsgefaess', label_de: 'Vorratsgefäß', label_en: 'Storage vessel' },
    { value: 'miniaturgefaess', label_de: 'Miniaturgefäß', label_en: 'Miniature vessel' },
    { value: 'deckelgefaess', label_de: 'Deckelgefäß', label_en: 'Lidded vessel' },
    { value: 'sonstig', label_de: 'Sonstige', label_en: 'Other' },
];

// Firing atmosphere
const FIRING_ATMOSPHERES = [
    { value: '', label_de: '— Brandatmosphäre —', label_en: '— Firing atmosphere —' },
    { value: 'oxidierend', label_de: 'Oxidierend (hell)', label_en: 'Oxidizing (light)' },
    { value: 'reduzierend', label_de: 'Reduzierend (dunkel)', label_en: 'Reducing (dark)' },
    { value: 'wechselnd', label_de: 'Wechselnd / Uneinheitlich', label_en: 'Alternating / Mixed' },
    { value: 'sekundaer', label_de: 'Sekundär gebrannt', label_en: 'Secondary firing' },
    { value: 'unbestimmt', label_de: 'Unbestimmt', label_en: 'Undetermined' },
];

// Fracture structure (Bruchstruktur)
const FRACTURE_TYPES = [
    { value: '', label_de: '— Bruchstruktur —', label_en: '— Fracture structure —' },
    { value: 'glatt', label_de: 'Glatt / Dicht', label_en: 'Smooth / Dense' },
    { value: 'koernig', label_de: 'Körnig / Sandig', label_en: 'Granular / Sandy' },
    { value: 'porig', label_de: 'Porös / Blasig', label_en: 'Porous / Vesicular' },
    { value: 'feingeschichtet', label_de: 'Feingeschichtet / Plattig', label_en: 'Laminated / Platy' },
    { value: 'grob', label_de: 'Grob / Unregelmäßig', label_en: 'Coarse / Irregular' },
];

// Firing hardness (Brandhärte — Mohs scale simplified)
const FIRING_HARDNESS = [
    { value: '', label_de: '— Brandhärte —', label_en: '— Firing hardness —' },
    { value: 'weich', label_de: 'Weich (mit Fingernagel ritzbar)', label_en: 'Soft (scratchable w/ fingernail)' },
    { value: 'mittel', label_de: 'Mittel (mit Messer ritzbar)', label_en: 'Medium (scratchable w/ knife)' },
    { value: 'hart', label_de: 'Hart (klingt beim Anschlagen)', label_en: 'Hard (rings when struck)' },
    { value: 'gesintert', label_de: 'Gesintert / Steinzeugartig', label_en: 'Sintered / Stoneware-like' },
];

function getVesselFormLabel(val) {
    const v = VESSEL_FORMS.find(f => f.value === val);
    return v ? (currentLang === 'de' ? v.label_de : v.label_en) : val || '';
}

// Decoration type definitions
const DECO_TYPES = [
    { value: '', label_de: '— Dekor —', label_en: '— Decor —' },
    { value: 'keine', label_de: 'Keine Verzierung', label_en: 'No decoration' },
    { value: 'ritzlinien', label_de: 'Ritzlinien', label_en: 'Incised lines' },
    { value: 'stiche', label_de: 'Stiche / Einstiche', label_en: 'Stab marks' },
    { value: 'dellen', label_de: 'Dellen / Fingertupfen', label_en: 'Impressions' },
    { value: 'gurtfurchen', label_de: 'Gurtfurchen', label_en: 'Groove bands' },
    { value: 'kornstich', label_de: 'Kornstich', label_en: 'Grain impressions' },
    { value: 'bemalung', label_de: 'Bemalung', label_en: 'Painting' },
    { value: 'kammstrich', label_de: 'Kammstrich', label_en: 'Comb stroke' },
    { value: 'stempel', label_de: 'Stempel', label_en: 'Stamped' },
    { value: 'rollraedchen', label_de: 'Rollrädchen', label_en: 'Roulette' },
    { value: 'appliken', label_de: 'Appliken', label_en: 'Appliqué' },
    { value: 'glasur', label_de: 'Glasur (bemalt)', label_en: 'Painted glaze' },
    { value: 'engobe', label_de: 'Engobe / Überzug', label_en: 'Slip coating' },
    { value: 'leisten', label_de: 'Leisten / Rippen', label_en: 'Cordons / Ribs' },
    { value: 'schlickrauhung', label_de: 'Schlickrauhung', label_en: 'Roughcast' },
    { value: 'sonstiges', label_de: 'Sonstiges', label_en: 'Other' },
];

// Decoration TECHNIQUE — how the decoration was applied
const DECO_TECHNIQUES = [
    { value: '', label_de: '— Technik —', label_en: '— Technique —' },
    { value: 'spatel_einzinkig', label_de: 'Spatel, einzinkig', label_en: 'Spatula, single-tined' },
    { value: 'spatel_mehrzinkig', label_de: 'Spatel, mehrzinkig', label_en: 'Spatula, multi-tined' },
    { value: 'finger', label_de: 'Finger / Fingernagel', label_en: 'Finger / Fingernail' },
    { value: 'kamm', label_de: 'Kamm / Zahnspatel', label_en: 'Comb / Toothed spatula' },
    { value: 'schnur', label_de: 'Schnur / Textil', label_en: 'Cord / Textile' },
    { value: 'stempel_einzel', label_de: 'Einzelstempel', label_en: 'Single stamp' },
    { value: 'stempel_roll', label_de: 'Rollstempel', label_en: 'Rolling stamp' },
    { value: 'pinsel', label_de: 'Pinsel / Bemalung', label_en: 'Brush / Painting' },
    { value: 'ritzung', label_de: 'Ritzung (spitzes Werkzeug)', label_en: 'Incision (pointed tool)' },
    { value: 'schlick', label_de: 'Schlickauftrag', label_en: 'Slip application' },
    { value: 'polierung', label_de: 'Polierung / Glättung', label_en: 'Burnishing / Polishing' },
    { value: 'unbestimmt', label_de: 'Unbestimmt', label_en: 'Undetermined' },
];

// LBK (Linienbandkeramik) Band Types — for focused cultural analysis
// Based on: https://www.archaeologie-stiftung.de/de/wissenschaft/bandkeramik_online/
const LBK_BAND_TYPES = [
    { value: '', label_de: '— LBK-Bandtyp —', label_en: '— LBK Band Type —' },
    { value: 'einfachband', label_de: 'Einfachband', label_en: 'Simple band' },
    { value: 'doppelband', label_de: 'Doppelband', label_en: 'Double band' },
    { value: 'dreifachband', label_de: 'Dreifachband', label_en: 'Triple band' },
    { value: 'winkelband', label_de: 'Winkelband', label_en: 'Angular band' },
    { value: 'spiralband', label_de: 'Spiralband / Mäander', label_en: 'Spiral band / Meander' },
    { value: 'zickzackband', label_de: 'Zickzackband', label_en: 'Zigzag band' },
    { value: 'bogenband', label_de: 'Bogenband', label_en: 'Arc band' },
    { value: 'wellenband', label_de: 'Wellenband', label_en: 'Wave band' },
    { value: 'randband', label_de: 'Randband', label_en: 'Rim band' },
    { value: 'fuellung_stiche', label_de: 'Bandfüllung: Stiche', label_en: 'Band fill: stabs' },
    { value: 'fuellung_punkte', label_de: 'Bandfüllung: Punkte', label_en: 'Band fill: dots' },
    { value: 'fuellung_striche', label_de: 'Bandfüllung: Striche', label_en: 'Band fill: strokes' },
    { value: 'notenkopf', label_de: 'Notenkopfverzierung', label_en: 'Music-note decoration' },
    { value: 'sonstiges', label_de: 'Sonstiges', label_en: 'Other LBK' },
];

function getDecoTechLabel(val) {
    const t = DECO_TECHNIQUES.find(v => v.value === val);
    return t ? (currentLang === 'de' ? t.label_de : t.label_en) : '';
}
function getLBKLabel(val) {
    const l = LBK_BAND_TYPES.find(v => v.value === val);
    return l ? (currentLang === 'de' ? l.label_de : l.label_en) : '';
}

function getPartLabel(val) {
    const p = VESSEL_PARTS.find(v => v.value === val);
    return p ? (currentLang === 'de' ? p.label_de : p.label_en) : '';
}
function getDecoLabel(val) {
    const d = DECO_TYPES.find(v => v.value === val);
    return d ? (currentLang === 'de' ? d.label_de : d.label_en) : '';
}

function setVesselPart(pieceIdx, value) {
    if (activePieces[pieceIdx]) {
        activePieces[pieceIdx].vessel_part = value;
        // Show/hide rim form row
        const rimRow = document.querySelector(`[data-rimform-row="${pieceIdx}"]`);
        if (rimRow) rimRow.style.display = value === 'rand' ? '' : 'none';
        // Show/hide LBK row
        const lbkRow = document.querySelector(`[data-lbk-row="${pieceIdx}"]`);
        if (lbkRow) lbkRow.style.display = (value === 'rand' || activePieces[pieceIdx].deco_type === 'ritzlinien') ? '' : 'none';
    }
}
function setDecoType(pieceIdx, value) {
    if (activePieces[pieceIdx]) {
        activePieces[pieceIdx].deco_type = value;
    }
}
function setPieceField(pieceIdx, field, value) {
    if (activePieces[pieceIdx]) {
        activePieces[pieceIdx][field] = value;
    }
}

// Diagnostic vs. non-diagnostic classification
// Diagnostic sherds: have rim, base, handle, spout, lid, knob, or decoration
// Non-diagnostic: plain body/wall sherds without identifiable features
function isDiagnostic(piece) {
    // Vessel part is diagnostic?
    const diagParts = ['rand', 'boden', 'standfuss', 'henkel', 'knubbe', 'ausguss', 'deckel'];
    if (piece.vessel_part && diagParts.includes(piece.vessel_part)) return true;
    
    // Has decoration?
    if (piece.has_decoration) return true;
    if (piece.deco_type && piece.deco_type !== '' && piece.deco_type !== 'keine') return true;
    
    // Orientation hint suggests rim or base?
    if (piece.orientation_hint) {
        const h = piece.orientation_hint.hint.toLowerCase();
        if (h.includes('rand') || h.includes('rim') || h.includes('boden') || h.includes('base')) return true;
    }
    
    return false;
}

function renderGallery() {
    const container = document.getElementById('gallery-content');
    if (activePieces.length === 0) {
        container.innerHTML = `<div class="empty-state"><div class="icon">📷</div><p>${T('upload_first')}</p></div>`;
        return;
    }
    
    const partOpts = VESSEL_PARTS.map(p => 
        `<option value="${p.value}">${p.icon ? p.icon + ' ' : ''}${currentLang === 'de' ? p.label_de : p.label_en}</option>`
    ).join('');
    
    const decoOpts = DECO_TYPES.map(d => 
        `<option value="${d.value}">${currentLang === 'de' ? d.label_de : d.label_en}</option>`
    ).join('');
    
    const decoTechOpts = DECO_TECHNIQUES.map(t => 
        `<option value="${t.value}">${currentLang === 'de' ? t.label_de : t.label_en}</option>`
    ).join('');
    
    const lbkOpts = LBK_BAND_TYPES.map(l => 
        `<option value="${l.value}">${currentLang === 'de' ? l.label_de : l.label_en}</option>`
    ).join('');
    
    const rimFormOpts = RIM_FORMS.map(r => 
        `<option value="${r.value}">${currentLang === 'de' ? r.label_de : r.label_en}</option>`
    ).join('');
    
    let html = '';
    
    // Show toolbar if pieces exist
    const toolbar = document.getElementById('gallery-toolbar');
    if (toolbar) toolbar.style.display = activePieces.length > 0 ? 'flex' : 'none';
    
    html += '<div class="gallery-grid">';
    activePieces.forEach((p, idx) => {
        const cid = p.cluster ?? -1;
        const color = cid >= 0 ? CLUSTER_COLORS[cid % CLUSTER_COLORS.length] : '#B0B0B0';
        const colorMap = {'Blau':'#4488cc','Rot':'#cc4444','Grün':'#44aa66','Braun':'#a0774a','Orange':'#dd8833','Gelb':'#ccaa33','Weiß':'#e8e4de','Grau':'#888','Schwarz':'#444','Violett':'#8855aa'};
        
        // Diagnostic classification
        const isDiag = isDiagnostic(p);
        const diagLabel = isDiag 
            ? (currentLang === 'de' ? '🔍 Diagnostisch' : '🔍 Diagnostic')
            : (currentLang === 'de' ? '◻ Wandscherbe' : '◻ Body sherd');
        const diagColor = isDiag ? 'var(--accent)' : 'var(--text-muted)';
        const diagBg = isDiag ? 'rgba(99,102,241,0.1)' : 'transparent';
        
        html += `<div class="gallery-item" style="${isDiag ? 'border-color:var(--accent);' : ''}position:relative;">
            <label style="position:absolute;top:6px;left:6px;z-index:2;cursor:pointer;">
                <input type="checkbox" class="gallery-select-cb" data-idx="${idx}" onchange="updateSelectedCount()" style="width:16px;height:16px;cursor:pointer;">
            </label>
            <div class="gallery-item-border" style="background:${isDiag ? 'var(--accent)' : color};"></div>
            ${p.thumbnailDataUrl ? `<img class="gallery-thumb" src="${p.thumbnailDataUrl}" alt="${p.id}">` : '<div style="width:100%;aspect-ratio:1;background:var(--bg-secondary);"></div>'}
            <div class="gallery-info">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <div class="gallery-id">${p.id.substring(0, 11)}</div>
                    <span style="font-size:9px;padding:1px 6px;border-radius:8px;background:${diagBg};color:${diagColor};font-weight:600;">${diagLabel}</span>
                </div>
                <input type="text" value="${(p.name || '').replace(/"/g, '&quot;')}" 
                       onchange="setPieceField(${idx}, 'name', this.value)"
                       style="width:100%;font-size:12px;color:var(--text-secondary);background:transparent;border:none;border-bottom:1px dashed var(--border);padding:2px 0;margin-top:2px;"
                       title="${currentLang === 'de' ? 'Klicken zum Bearbeiten' : 'Click to edit'}">
            </div>
            <div class="gallery-tags">
                <span class="gallery-tag t-mat">${(MATERIAL_TYPES[p.material_type] || {}).icon || '🏺'} ${p.material || '?'}</span>
                <span class="gallery-tag t-color" style="border-left-color:${colorMap[p.color_name] || '#999'};" title="${p.munsell || ''}">${p.color_name || '?'}${p.munsell ? ' · ' + p.munsell : ''}</span>
                ${p.vessel_part ? `<span class="gallery-tag t-part">${getPartLabel(p.vessel_part)}</span>` : ''}
                ${p.deco_type && p.deco_type !== 'keine' ? `<span class="gallery-tag t-deco">${getDecoLabel(p.deco_type)}</span>` : ''}
                ${p.has_decoration && !p.deco_type ? `<span class="gallery-tag t-deco">Deko?</span>` : ''}
                ${p.orientation_hint ? `<span class="gallery-tag" style="border-left:3px solid #6b7280;font-style:italic;" title="${p.orientation_hint.confidence}">${p.orientation_hint.hint}</span>` : ''}
            </div>
            <div class="gallery-props">
                <div class="gallery-prop-row">
                    <label>🏺</label>
                    <select onchange="setVesselPart(${idx}, this.value)" title="${currentLang === 'de' ? 'Gefäßbereich' : 'Vessel part'}">
                        ${partOpts.replace(`value="${p.vessel_part || ''}"`, `value="${p.vessel_part || ''}" selected`)}
                    </select>
                </div>
                <div class="gallery-prop-row" style="${p.vessel_part === 'rand' ? '' : 'display:none;'}" data-rimform-row="${idx}">
                    <label style="font-size:9px;">↗️</label>
                    <select onchange="setPieceField(${idx}, 'rim_form', this.value)" title="${currentLang === 'de' ? 'Randform' : 'Rim form'}">
                        ${rimFormOpts}
                    </select>
                </div>
                <div class="gallery-prop-row">
                    <label>🎨</label>
                    <select onchange="setDecoType(${idx}, this.value)" title="${currentLang === 'de' ? 'Dekorationsart' : 'Decoration type'}">
                        ${decoOpts.replace(`value="${p.deco_type || ''}"`, `value="${p.deco_type || ''}" selected`)}
                    </select>
                </div>
                <div class="gallery-prop-row">
                    <label style="font-size:9px;">🔧</label>
                    <select onchange="setPieceField(${idx}, 'deco_technique', this.value)" title="${currentLang === 'de' ? 'Verzierungstechnik' : 'Decoration technique'}">
                        ${decoTechOpts}
                    </select>
                </div>
                <div class="gallery-prop-row" style="${p.deco_type === 'ritzlinien' || p.deco_type === 'gurtfurchen' || p._culture_key === 'lbk' ? '' : 'display:none;'}" data-lbk-row="${idx}">
                    <label style="font-size:9px;">〰️</label>
                    <select onchange="setPieceField(${idx}, 'lbk_band_type', this.value)" title="${currentLang === 'de' ? 'LBK-Bandtyp' : 'LBK Band Type'}">
                        ${lbkOpts}
                    </select>
                </div>
                <div class="gallery-prop-row">
                    <label style="font-size:9px;">📐</label>
                    <select onchange="setPieceField(${idx}, 'completeness', this.value)" title="${currentLang === 'de' ? 'Erhaltung / Vollständigkeit' : 'Preservation / Completeness'}">
                        <option value="">${currentLang === 'de' ? '— Erhaltung —' : '— Preservation —'}</option>
                        <option value="vollstaendig" ${p.completeness === 'vollstaendig' ? 'selected' : ''}>${currentLang === 'de' ? 'Vollständig / Ganz' : 'Complete'}</option>
                        <option value="grossfragment" ${p.completeness === 'grossfragment' ? 'selected' : ''}>${currentLang === 'de' ? 'Großfragment (>50%)' : 'Large fragment (>50%)'}</option>
                        <option value="fragment" ${p.completeness === 'fragment' ? 'selected' : ''}>${currentLang === 'de' ? 'Fragment (10-50%)' : 'Fragment (10-50%)'}</option>
                        <option value="kleinfragment" ${p.completeness === 'kleinfragment' ? 'selected' : ''}>${currentLang === 'de' ? 'Kleinfragment (<10%)' : 'Small fragment (<10%)'}</option>
                        <option value="splitter" ${p.completeness === 'splitter' ? 'selected' : ''}>${currentLang === 'de' ? 'Splitter' : 'Chip/Splinter'}</option>
                    </select>
                </div>
                <div class="gallery-prop-row">
                    <label style="font-size:9px;">⚖️</label>
                    <input type="number" step="0.1" min="0" placeholder="${currentLang === 'de' ? 'Gewicht (g)' : 'Weight (g)'}" 
                           value="${p.weight_g || ''}" onchange="setPieceField(${idx}, 'weight_g', parseFloat(this.value))"
                           style="flex:1;padding:4px 6px;font-size:11px;background:var(--bg-secondary);border:1px solid var(--border);border-radius:6px;color:var(--text-primary);width:60px;">
                </div>
                <div class="gallery-prop-row">
                    <label style="font-size:9px;">✋</label>
                    <select onchange="setPieceField(${idx}, 'haptics', this.value)" title="${currentLang === 'de' ? 'Haptik/Oberfläche' : 'Haptics/Surface'}">
                        <option value="">${currentLang === 'de' ? '— Haptik —' : '— Haptics —'}</option>
                        <option value="rau" ${p.haptics === 'rau' ? 'selected' : ''}>${currentLang === 'de' ? 'Rau / Sandig' : 'Rough / Sandy'}</option>
                        <option value="glatt" ${p.haptics === 'glatt' ? 'selected' : ''}>${currentLang === 'de' ? 'Glatt' : 'Smooth'}</option>
                        <option value="poliert" ${p.haptics === 'poliert' ? 'selected' : ''}>${currentLang === 'de' ? 'Poliert / Glänzend' : 'Polished / Glossy'}</option>
                        <option value="seifig" ${p.haptics === 'seifig' ? 'selected' : ''}>${currentLang === 'de' ? 'Seifig / Fettig' : 'Soapy / Greasy'}</option>
                        <option value="koernig" ${p.haptics === 'koernig' ? 'selected' : ''}>${currentLang === 'de' ? 'Körnig / Grob' : 'Gritty / Coarse'}</option>
                        <option value="mehlig" ${p.haptics === 'mehlig' ? 'selected' : ''}>${currentLang === 'de' ? 'Mehlig / Weich' : 'Chalky / Soft'}</option>
                        <option value="hart" ${p.haptics === 'hart' ? 'selected' : ''}>${currentLang === 'de' ? 'Hart / Gesintert' : 'Hard / Sintered'}</option>
                    </select>
                </div>
                <details style="margin-top:4px;cursor:pointer;">
                    <summary style="font-size:10px;color:var(--text-muted);padding:2px 0;">📏 Morphometrie & Herstellung</summary>
                    <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px;margin-top:4px;">
                        <input type="number" step="0.1" min="0" placeholder="${currentLang === 'de' ? '⌀ Durchm. (cm)' : '⌀ Diam. (cm)'}" 
                               value="${p.diameter_cm || ''}" onchange="setPieceField(${idx}, 'diameter_cm', parseFloat(this.value))"
                               title="${currentLang === 'de' ? 'Durchmesser in cm' : 'Diameter in cm'}"
                               style="padding:3px 5px;font-size:10px;background:var(--bg-secondary);border:1px solid var(--border);border-radius:4px;color:var(--text-primary);">
                        <input type="number" step="0.1" min="0" placeholder="${currentLang === 'de' ? 'Wandst. (mm)' : 'Wall th. (mm)'}" 
                               value="${p.wall_thickness_mm || ''}" onchange="setPieceField(${idx}, 'wall_thickness_mm', parseFloat(this.value))"
                               title="${currentLang === 'de' ? 'Wandstärke in mm' : 'Wall thickness in mm'}"
                               style="padding:3px 5px;font-size:10px;background:var(--bg-secondary);border:1px solid var(--border);border-radius:4px;color:var(--text-primary);">
                        <input type="number" step="0.1" min="0" placeholder="${currentLang === 'de' ? 'Randst. (mm)' : 'Rim th. (mm)'}" 
                               value="${p.rim_thickness_mm || ''}" onchange="setPieceField(${idx}, 'rim_thickness_mm', parseFloat(this.value))"
                               title="${currentLang === 'de' ? 'Randstärke in mm' : 'Rim thickness in mm'}"
                               style="padding:3px 5px;font-size:10px;background:var(--bg-secondary);border:1px solid var(--border);border-radius:4px;color:var(--text-primary);">
                        <input type="number" step="1" min="0" max="100" placeholder="${currentLang === 'de' ? 'Erhalt. (%)' : 'Preserv. (%)'}" 
                               value="${p.preservation_pct || ''}" onchange="setPieceField(${idx}, 'preservation_pct', parseInt(this.value))"
                               title="${currentLang === 'de' ? 'Erhaltung in % des Gefäßumfangs' : 'Preservation as % of vessel circumference'}"
                               style="padding:3px 5px;font-size:10px;background:var(--bg-secondary);border:1px solid var(--border);border-radius:4px;color:var(--text-primary);">
                        <input type="number" step="1" min="0" max="180" placeholder="${currentLang === 'de' ? 'Neigung (°)' : 'Inclin. (°)'}" 
                               value="${p.inclination_deg || ''}" onchange="setPieceField(${idx}, 'inclination_deg', parseInt(this.value))"
                               title="${currentLang === 'de' ? 'Wandneigung in Grad' : 'Wall inclination in degrees'}"
                               style="padding:3px 5px;font-size:10px;background:var(--bg-secondary);border:1px solid var(--border);border-radius:4px;color:var(--text-primary);">
                        <select onchange="setPieceField(${idx}, 'manufacturing', this.value)"
                                title="${currentLang === 'de' ? 'Herstellungstechnik' : 'Manufacturing technique'}"
                                style="padding:3px 5px;font-size:10px;background:var(--bg-secondary);border:1px solid var(--border);border-radius:4px;color:var(--text-primary);">
                            <option value="">${currentLang === 'de' ? 'Herstellung' : 'Manufacturing'}</option>
                            <option value="handgemacht" ${p.manufacturing === 'handgemacht' ? 'selected' : ''}>${currentLang === 'de' ? 'Handgemacht' : 'Handmade'}</option>
                            <option value="scheibe" ${p.manufacturing === 'scheibe' ? 'selected' : ''}>${currentLang === 'de' ? 'Scheibengedreht' : 'Wheel-thrown'}</option>
                            <option value="nachgedreht" ${p.manufacturing === 'nachgedreht' ? 'selected' : ''}>${currentLang === 'de' ? 'Nachgedreht' : 'Wheel-finished'}</option>
                            <option value="wulst" ${p.manufacturing === 'wulst' ? 'selected' : ''}>${currentLang === 'de' ? 'Wulsttechnik' : 'Coil-built'}</option>
                            <option value="platte" ${p.manufacturing === 'platte' ? 'selected' : ''}>${currentLang === 'de' ? 'Plattentechnik' : 'Slab-built'}</option>
                            <option value="form" ${p.manufacturing === 'form' ? 'selected' : ''}>${currentLang === 'de' ? 'Formgefertigt' : 'Mold-made'}</option>
                            <option value="unbestimmt" ${p.manufacturing === 'unbestimmt' ? 'selected' : ''}>${currentLang === 'de' ? 'Unbestimmt' : 'Undetermined'}</option>
                        </select>
                    </div>
                    <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px;margin-top:6px;">
                        <select onchange="setPieceField(${idx}, 'vessel_form', this.value)"
                                title="${currentLang === 'de' ? 'Gefäßform' : 'Vessel form'}"
                                style="padding:3px 5px;font-size:10px;background:var(--bg-secondary);border:1px solid var(--border);border-radius:4px;color:var(--text-primary);">
                            ${VESSEL_FORMS.map(v => `<option value="${v.value}" ${p.vessel_form === v.value ? 'selected' : ''}>${currentLang === 'de' ? v.label_de : v.label_en}</option>`).join('')}
                        </select>
                        <select onchange="setPieceField(${idx}, 'firing_atmosphere', this.value)"
                                title="${currentLang === 'de' ? 'Brandatmosphäre' : 'Firing atmosphere'}"
                                style="padding:3px 5px;font-size:10px;background:var(--bg-secondary);border:1px solid var(--border);border-radius:4px;color:var(--text-primary);">
                            ${FIRING_ATMOSPHERES.map(v => `<option value="${v.value}" ${p.firing_atmosphere === v.value ? 'selected' : ''}>${currentLang === 'de' ? v.label_de : v.label_en}</option>`).join('')}
                        </select>
                        <select onchange="setPieceField(${idx}, 'fracture_type', this.value)"
                                title="${currentLang === 'de' ? 'Bruchstruktur' : 'Fracture structure'}"
                                style="padding:3px 5px;font-size:10px;background:var(--bg-secondary);border:1px solid var(--border);border-radius:4px;color:var(--text-primary);">
                            ${FRACTURE_TYPES.map(v => `<option value="${v.value}" ${p.fracture_type === v.value ? 'selected' : ''}>${currentLang === 'de' ? v.label_de : v.label_en}</option>`).join('')}
                        </select>
                        <select onchange="setPieceField(${idx}, 'firing_hardness', this.value)"
                                title="${currentLang === 'de' ? 'Brandhärte' : 'Firing hardness'}"
                                style="padding:3px 5px;font-size:10px;background:var(--bg-secondary);border:1px solid var(--border);border-radius:4px;color:var(--text-primary);">
                            ${FIRING_HARDNESS.map(v => `<option value="${v.value}" ${p.firing_hardness === v.value ? 'selected' : ''}>${currentLang === 'de' ? v.label_de : v.label_en}</option>`).join('')}
                        </select>
                    </div>
                </details>
            </div>
            <details style="margin-top:4px;padding:0 8px;cursor:pointer;">
                <summary style="font-size:10px;color:var(--text-muted);padding:2px 0;">📚 ${currentLang === 'de' ? 'Quellenangaben & Literatur' : 'Source Citations & References'}</summary>
                <div style="margin-top:4px;">
                    <textarea placeholder="${currentLang === 'de' ? 'z.B. Meier-Arendt 1966, Taf. 12,3; Lüning 1967, Typ 4b' : 'e.g. Meier-Arendt 1966, Pl. 12,3'}"
                              style="width:100%;padding:4px 6px;font-size:10px;background:var(--bg-secondary);border:1px solid var(--border);border-radius:4px;color:var(--text-primary);resize:vertical;min-height:36px;"
                              onchange="setPieceField(${idx}, 'source_citation', this.value)">${(p.source_citation || '').replace(/</g, '&lt;')}</textarea>
                    <input type="text" placeholder="${currentLang === 'de' ? 'Formenklassifizierung (z.B. Lüning 1967)' : 'Form classification (e.g. Lüning 1967)'}"
                           value="${(p.form_classification || '').replace(/"/g, '&quot;')}"
                           onchange="setPieceField(${idx}, 'form_classification', this.value)"
                           style="width:100%;padding:3px 5px;font-size:10px;background:var(--bg-secondary);border:1px solid var(--border);border-radius:4px;color:var(--text-primary);margin-top:4px;">
                    <input type="text" placeholder="${currentLang === 'de' ? 'Vergleichsfunde (Ort, Publikation)' : 'Comparable finds (site, publication)'}"
                           value="${(p.comparable_finds || '').replace(/"/g, '&quot;')}"
                           onchange="setPieceField(${idx}, 'comparable_finds', this.value)"
                           style="width:100%;padding:3px 5px;font-size:10px;background:var(--bg-secondary);border:1px solid var(--border);border-radius:4px;color:var(--text-primary);margin-top:4px;">
                </div>
            </details>
            <div style="display:flex;gap:4px;margin-top:6px;padding:0 8px 8px;">
                <button onclick="removePiece(${idx})" class="btn btn-sm" style="flex:1;font-size:10px;padding:4px 8px;background:transparent;color:#ef4444;border:1px solid #ef4444;border-radius:6px;" title="${currentLang === 'de' ? 'Fragment entfernen' : 'Remove fragment'}">🗑️ ${currentLang === 'de' ? 'Entfernen' : 'Remove'}</button>
                <button onclick="savePieceToDB(${idx})" class="btn btn-sm" style="flex:1;font-size:10px;padding:4px 8px;background:transparent;color:var(--accent);border:1px solid var(--accent);border-radius:6px;" title="${currentLang === 'de' ? 'In Sammlung speichern' : 'Save to collection'}">💾 ${currentLang === 'de' ? 'Speichern' : 'Save'}</button>
            </div>
        </div>`;
    });
    html += '</div>';
    container.innerHTML = html;
    
    // Fix: set correct selected values after innerHTML (replace trick doesn't always work)
    setTimeout(() => {
        activePieces.forEach((p, idx) => {
            const item = container.querySelectorAll('.gallery-item')[idx];
            if (!item) return;
            const selects = item.querySelectorAll('select');
            if (selects[0] && p.vessel_part) selects[0].value = p.vessel_part;
            if (selects[1] && p.deco_type) selects[1].value = p.deco_type;
            if (selects[2] && p.deco_technique) selects[2].value = p.deco_technique;
            if (selects[3] && p.lbk_band_type) selects[3].value = p.lbk_band_type;
            // completeness is at index 4, haptics at 5 — but completeness uses inline selected
        });
    }, 50);
}

function removePiece(idx) {
    if (idx < 0 || idx >= activePieces.length) return;
    const piece = activePieces[idx];
    const confirmMsg = currentLang === 'de' 
        ? `Fragment "${piece.name || piece.id}" entfernen?`
        : `Remove fragment "${piece.name || piece.id}"?`;
    if (!confirm(confirmMsg)) return;
    activePieces.splice(idx, 1);
    if (activePieces.length > 0 && typeof cluster_pieces === 'function') {
        try { cluster_pieces(activePieces); } catch(e) {}
    }
    renderGallery();
    renderGroups();
    toast(currentLang === 'de' ? '🗑️ Fragment entfernt' : '🗑️ Fragment removed', 'info');
}

function toggleSelectAll(checked) {
    document.querySelectorAll('.gallery-select-cb').forEach(cb => cb.checked = checked);
    updateSelectedCount();
}

function updateSelectedCount() {
    const cbs = document.querySelectorAll('.gallery-select-cb:checked');
    const label = document.getElementById('gallery-selected-count');
    if (label) label.textContent = `${cbs.length} ${currentLang === 'de' ? 'ausgewählt' : 'selected'}`;
    const selectAll = document.getElementById('gallery-select-all');
    if (selectAll) selectAll.checked = cbs.length === activePieces.length && cbs.length > 0;
}

function getSelectedIndices() {
    return [...document.querySelectorAll('.gallery-select-cb:checked')].map(cb => parseInt(cb.dataset.idx));
}

// Publishes the fragments ticked in the gallery (checkboxes .gallery-select-cb).
// The publish panel in the cloud tab has its own publishSelected() in cloud.js.
async function publishGallerySelection() {
    const indices = getSelectedIndices();
    if (indices.length === 0) {
        toast(currentLang === 'de' ? 'Keine Fragmente ausgewählt' : 'No fragments selected', 'info');
        return;
    }
    const confirmMsg = currentLang === 'de'
        ? `${indices.length} ausgewählte Fragmente veröffentlichen?`
        : `Publish ${indices.length} selected fragments?`;
    if (!confirm(confirmMsg)) return;
    
    if (!sb) initSupabase();

    if (sb && await hasSupabaseSession()) {
        await ensureSupabaseUserId();
        try {
            const rows = indices.map(i => {
                const row = _pieceToRow(activePieces[i]);
                if (row.thumbnail_url && row.thumbnail_url.length > 500000) row.thumbnail_url = null;
                return row;
            });
            const { error } = await sb.from('fragments').upsert(rows, { onConflict: 'id' });
            if (error) throw error;
            toast(currentLang === 'de' ? `☁️ ${indices.length} Fragmente veröffentlicht!` : `☁️ ${indices.length} fragments published!`, 'success');
            return;
        } catch(e) {
            toast(currentLang === 'de' ? `Cloud-Fehler: ${e.message}` : `Cloud error: ${e.message}`, 'error');
        }
    }
    // Fallback: localStorage
    const cloud = JSON.parse(localStorage.getItem('shardmind_cloud_db') || '{}');
    indices.forEach(i => {
        const p = activePieces[i];
        cloud[p.id] = { ...p, published_by: displayName || currentUser || 'Anonym', published_at: new Date().toISOString() };
        delete cloud[p.id].thumbnailDataUrl_full;
    });
    localStorage.setItem('shardmind_cloud_db', JSON.stringify(cloud));
    toast(currentLang === 'de' ? `☁️ ${indices.length} lokal gespeichert` : `☁️ ${indices.length} saved locally`, 'success');
}

function removeSelected() {
    const indices = getSelectedIndices().sort((a, b) => b - a); // reverse order
    if (indices.length === 0) {
        toast(currentLang === 'de' ? 'Keine Fragmente ausgewählt' : 'No fragments selected', 'info');
        return;
    }
    if (!confirm(currentLang === 'de' ? `${indices.length} Fragmente entfernen?` : `Remove ${indices.length} fragments?`)) return;
    indices.forEach(i => activePieces.splice(i, 1));
    renderGallery();
    renderGroups();
    toast(currentLang === 'de' ? `🗑️ ${indices.length} entfernt` : `🗑️ ${indices.length} removed`, 'info');
}

