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

// Which fragment cards have their edit section open (kept across re-renders)
const _openFragEdits = new Set();

function _galleryEmptyState() {
    const de = currentLang === 'de';
    return `<div class="empty-state">
        <svg class="icon icon-xl" aria-hidden="true"><use href="#i-layout-grid"/></svg>
        <p>${de ? 'Noch keine Fragmente. Lade ein Foto hoch und starte die Analyse.' : 'No fragments yet. Upload a photo and run the analysis.'}</p>
        <button class="btn btn-secondary btn-sm" onclick="switchTab('start')">${de ? 'Fotos analysieren' : 'Analyze photos'}</button>
    </div>`;
}

function toggleAllFragmentEdits() {
    const cards = [...document.querySelectorAll('#gallery-content .frag-edit')];
    const open = cards.some(d => !d.open);
    cards.forEach(d => { d.open = open; });
    const btn = document.getElementById('gallery-expand-label');
    if (btn) btn.textContent = open ? T('collapse_all') : T('expand_all');
}

function renderGallery() {
    const container = document.getElementById('gallery-content');
    const toolbar = document.getElementById('gallery-toolbar');
    if (activePieces.length === 0) {
        if (toolbar) toolbar.style.display = 'none';
        container.innerHTML = _galleryEmptyState();
        return;
    }
    if (toolbar) toolbar.style.display = 'flex';

    const de = currentLang === 'de';
    const L = (o) => de ? o.label_de : o.label_en;
    const esc = (v) => String(v ?? '').replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;');
    const opts = (list) => list.map(o => `<option value="${o.value}">${L(o)}</option>`).join('');
    const partOpts = opts(VESSEL_PARTS);
    const decoOpts = opts(DECO_TYPES);
    const decoTechOpts = opts(DECO_TECHNIQUES);
    const lbkOpts = opts(LBK_BAND_TYPES);
    const rimFormOpts = opts(RIM_FORMS);
    const colorMap = {'Blau':'#4488cc','Rot':'#cc4444','Grün':'#44aa66','Braun':'#a0774a','Orange':'#dd8833','Gelb':'#ccaa33','Weiß':'#e8e4de','Grau':'#888','Schwarz':'#444','Violett':'#8855aa'};
    const chevron = '<svg class="icon chevron" aria-hidden="true"><use href="#i-chevron-down"/></svg>';
    const sel = (cur, value) => cur === value ? ' selected' : '';
    const field = (label, control, attrs = '') => `<label class="frag-field"${attrs}><span>${label}</span>${control}</label>`;

    let html = '<div class="gallery-grid">';
    activePieces.forEach((p, idx) => {
        const cid = p.cluster ?? -1;
        const groupColor = cid >= 0 ? CLUSTER_COLORS[cid % CLUSTER_COLORS.length] : null;
        const isDiag = isDiagnostic(p);
        const diagLabel = isDiag ? (de ? 'Diagnostisch' : 'Diagnostic') : (de ? 'Wandscherbe' : 'Body sherd');
        const showRim = p.vessel_part === 'rand';
        const showLbk = p.deco_type === 'ritzlinien' || p.deco_type === 'gurtfurchen' || p._culture_key === 'lbk';
        const open = _openFragEdits.has(p.id) ? ' open' : '';

        html += `<article class="gallery-item${isDiag ? ' is-diagnostic' : ''}" data-idx="${idx}">
            <div class="frag-media">
                <label class="frag-select" title="${de ? 'Auswählen' : 'Select'}">
                    <input type="checkbox" class="gallery-select-cb" data-idx="${idx}" onchange="updateSelectedCount()" aria-label="${esc(p.id)} ${de ? 'auswählen' : 'select'}">
                </label>
                ${groupColor ? `<span class="frag-group" style="--c:${groupColor}"><i></i>${de ? 'Gruppe' : 'Group'} ${cid + 1}</span>` : ''}
                ${p.thumbnailDataUrl ? `<img src="${p.thumbnailDataUrl}" alt="${esc(p.id)}" loading="lazy">` : '<div class="frag-placeholder"></div>'}
            </div>
            <div class="frag-body">
                <div class="frag-head">
                    <code class="frag-id">${esc(p.id)}</code>
                    <span class="frag-diag${isDiag ? ' is-diag' : ''}">${diagLabel}</span>
                </div>
                <input type="text" class="frag-name" value="${esc(p.name || '')}" placeholder="${de ? 'Name' : 'Name'}"
                       onchange="setPieceField(${idx}, 'name', this.value)" aria-label="${de ? 'Name des Fragments' : 'Fragment name'}">
                <div class="gallery-tags">
                    <span class="gallery-tag">${esc(p.material || '?')}</span>
                    <span class="gallery-tag" title="${esc(p.munsell || '')}"><i class="swatch" style="--c:${colorMap[p.color_name] || '#999'}"></i>${esc(p.color_name || '?')}${p.munsell ? ` <span class="munsell">${esc(p.munsell)}</span>` : ''}</span>
                    ${p.vessel_part && getPartLabel(p.vessel_part) ? `<span class="gallery-tag">${getPartLabel(p.vessel_part)}</span>` : ''}
                    ${p.deco_type && p.deco_type !== 'keine' && getDecoLabel(p.deco_type) ? `<span class="gallery-tag">${getDecoLabel(p.deco_type)}</span>` : ''}
                    ${p.has_decoration && !p.deco_type ? `<span class="gallery-tag">${de ? 'Verzierung?' : 'Decoration?'}</span>` : ''}
                    ${p.orientation_hint ? `<span class="gallery-tag" title="${esc(p.orientation_hint.confidence)}"><em>${esc(p.orientation_hint.hint)}</em></span>` : ''}
                </div>
                <details class="frag-edit" data-frag-id="${esc(p.id)}"${open} ontoggle="this.open ? _openFragEdits.add(this.dataset.fragId) : _openFragEdits.delete(this.dataset.fragId)">
                    <summary>${T('edit_fragment')}${chevron}</summary>
                    <div class="frag-fields">
                        ${field(de ? 'Gefäßbereich' : 'Vessel part', `<select data-field="vessel_part" onchange="setVesselPart(${idx}, this.value)">${partOpts}</select>`)}
                        ${field(de ? 'Randform' : 'Rim form', `<select data-field="rim_form" onchange="setPieceField(${idx}, 'rim_form', this.value)">${rimFormOpts}</select>`, ` data-rimform-row="${idx}" style="${showRim ? '' : 'display:none;'}"`)}
                        ${field(de ? 'Verzierung' : 'Decoration', `<select data-field="deco_type" onchange="setDecoType(${idx}, this.value)">${decoOpts}</select>`)}
                        ${field(de ? 'Technik' : 'Technique', `<select data-field="deco_technique" onchange="setPieceField(${idx}, 'deco_technique', this.value)">${decoTechOpts}</select>`)}
                        ${field(de ? 'LBK-Bandtyp' : 'LBK band', `<select data-field="lbk_band_type" onchange="setPieceField(${idx}, 'lbk_band_type', this.value)">${lbkOpts}</select>`, ` data-lbk-row="${idx}" style="${showLbk ? '' : 'display:none;'}"`)}
                        ${field(de ? 'Erhaltung' : 'Preservation', `<select data-field="completeness" onchange="setPieceField(${idx}, 'completeness', this.value)">
                            <option value="">—</option>
                            <option value="vollstaendig"${sel(p.completeness, 'vollstaendig')}>${de ? 'Vollständig / Ganz' : 'Complete'}</option>
                            <option value="grossfragment"${sel(p.completeness, 'grossfragment')}>${de ? 'Großfragment (>50%)' : 'Large fragment (>50%)'}</option>
                            <option value="fragment"${sel(p.completeness, 'fragment')}>Fragment (10–50%)</option>
                            <option value="kleinfragment"${sel(p.completeness, 'kleinfragment')}>${de ? 'Kleinfragment (<10%)' : 'Small fragment (<10%)'}</option>
                            <option value="splitter"${sel(p.completeness, 'splitter')}>${de ? 'Splitter' : 'Chip/Splinter'}</option>
                        </select>`)}
                        ${field(de ? 'Gewicht (g)' : 'Weight (g)', `<input type="number" step="0.1" min="0" value="${p.weight_g || ''}" onchange="setPieceField(${idx}, 'weight_g', parseFloat(this.value))">`)}
                        ${field(de ? 'Haptik' : 'Surface', `<select data-field="haptics" onchange="setPieceField(${idx}, 'haptics', this.value)">
                            <option value="">—</option>
                            <option value="rau"${sel(p.haptics, 'rau')}>${de ? 'Rau / Sandig' : 'Rough / Sandy'}</option>
                            <option value="glatt"${sel(p.haptics, 'glatt')}>${de ? 'Glatt' : 'Smooth'}</option>
                            <option value="poliert"${sel(p.haptics, 'poliert')}>${de ? 'Poliert / Glänzend' : 'Polished / Glossy'}</option>
                            <option value="seifig"${sel(p.haptics, 'seifig')}>${de ? 'Seifig / Fettig' : 'Soapy / Greasy'}</option>
                            <option value="koernig"${sel(p.haptics, 'koernig')}>${de ? 'Körnig / Grob' : 'Gritty / Coarse'}</option>
                            <option value="mehlig"${sel(p.haptics, 'mehlig')}>${de ? 'Mehlig / Weich' : 'Chalky / Soft'}</option>
                            <option value="hart"${sel(p.haptics, 'hart')}>${de ? 'Hart / Gesintert' : 'Hard / Sintered'}</option>
                        </select>`)}
                        <details class="frag-more">
                            <summary>${de ? 'Morphometrie und Herstellung' : 'Morphometry and manufacturing'}${chevron}</summary>
                            <div class="frag-more-grid">
                                <input type="number" step="0.1" min="0" placeholder="${de ? '⌀ Durchm. (cm)' : '⌀ Diam. (cm)'}" value="${p.diameter_cm || ''}" onchange="setPieceField(${idx}, 'diameter_cm', parseFloat(this.value))" title="${de ? 'Durchmesser in cm' : 'Diameter in cm'}">
                                <input type="number" step="0.1" min="0" placeholder="${de ? 'Wandst. (mm)' : 'Wall th. (mm)'}" value="${p.wall_thickness_mm || ''}" onchange="setPieceField(${idx}, 'wall_thickness_mm', parseFloat(this.value))" title="${de ? 'Wandstärke in mm' : 'Wall thickness in mm'}">
                                <input type="number" step="0.1" min="0" placeholder="${de ? 'Randst. (mm)' : 'Rim th. (mm)'}" value="${p.rim_thickness_mm || ''}" onchange="setPieceField(${idx}, 'rim_thickness_mm', parseFloat(this.value))" title="${de ? 'Randstärke in mm' : 'Rim thickness in mm'}">
                                <input type="number" step="1" min="0" max="100" placeholder="${de ? 'Erhalt. (%)' : 'Preserv. (%)'}" value="${p.preservation_pct || ''}" onchange="setPieceField(${idx}, 'preservation_pct', parseInt(this.value))" title="${de ? 'Erhaltung in % des Gefäßumfangs' : 'Preservation as % of vessel circumference'}">
                                <input type="number" step="1" min="0" max="180" placeholder="${de ? 'Neigung (°)' : 'Inclin. (°)'}" value="${p.inclination_deg || ''}" onchange="setPieceField(${idx}, 'inclination_deg', parseInt(this.value))" title="${de ? 'Wandneigung in Grad' : 'Wall inclination in degrees'}">
                                <select onchange="setPieceField(${idx}, 'manufacturing', this.value)" title="${de ? 'Herstellungstechnik' : 'Manufacturing technique'}">
                                    <option value="">${de ? 'Herstellung' : 'Manufacturing'}</option>
                                    <option value="handgemacht"${sel(p.manufacturing, 'handgemacht')}>${de ? 'Handgemacht' : 'Handmade'}</option>
                                    <option value="scheibe"${sel(p.manufacturing, 'scheibe')}>${de ? 'Scheibengedreht' : 'Wheel-thrown'}</option>
                                    <option value="nachgedreht"${sel(p.manufacturing, 'nachgedreht')}>${de ? 'Nachgedreht' : 'Wheel-finished'}</option>
                                    <option value="wulst"${sel(p.manufacturing, 'wulst')}>${de ? 'Wulsttechnik' : 'Coil-built'}</option>
                                    <option value="platte"${sel(p.manufacturing, 'platte')}>${de ? 'Plattentechnik' : 'Slab-built'}</option>
                                    <option value="form"${sel(p.manufacturing, 'form')}>${de ? 'Formgefertigt' : 'Mold-made'}</option>
                                    <option value="unbestimmt"${sel(p.manufacturing, 'unbestimmt')}>${de ? 'Unbestimmt' : 'Undetermined'}</option>
                                </select>
                                <select onchange="setPieceField(${idx}, 'vessel_form', this.value)" title="${de ? 'Gefäßform' : 'Vessel form'}">
                                    ${VESSEL_FORMS.map(v => `<option value="${v.value}"${sel(p.vessel_form, v.value)}>${L(v)}</option>`).join('')}
                                </select>
                                <select onchange="setPieceField(${idx}, 'firing_atmosphere', this.value)" title="${de ? 'Brandatmosphäre' : 'Firing atmosphere'}">
                                    ${FIRING_ATMOSPHERES.map(v => `<option value="${v.value}"${sel(p.firing_atmosphere, v.value)}>${L(v)}</option>`).join('')}
                                </select>
                                <select onchange="setPieceField(${idx}, 'fracture_type', this.value)" title="${de ? 'Bruchstruktur' : 'Fracture structure'}">
                                    ${FRACTURE_TYPES.map(v => `<option value="${v.value}"${sel(p.fracture_type, v.value)}>${L(v)}</option>`).join('')}
                                </select>
                                <select onchange="setPieceField(${idx}, 'firing_hardness', this.value)" title="${de ? 'Brandhärte' : 'Firing hardness'}">
                                    ${FIRING_HARDNESS.map(v => `<option value="${v.value}"${sel(p.firing_hardness, v.value)}>${L(v)}</option>`).join('')}
                                </select>
                            </div>
                        </details>
                        <details class="frag-more">
                            <summary>${de ? 'Quellen und Literatur' : 'Sources and references'}${chevron}</summary>
                            <div class="frag-more-grid single">
                                <textarea rows="2" placeholder="${de ? 'z.B. Meier-Arendt 1966, Taf. 12,3; Lüning 1967, Typ 4b' : 'e.g. Meier-Arendt 1966, Pl. 12,3'}" onchange="setPieceField(${idx}, 'source_citation', this.value)">${esc(p.source_citation || '')}</textarea>
                                <input type="text" placeholder="${de ? 'Formenklassifizierung (z.B. Lüning 1967)' : 'Form classification (e.g. Lüning 1967)'}" value="${esc(p.form_classification || '')}" onchange="setPieceField(${idx}, 'form_classification', this.value)">
                                <input type="text" placeholder="${de ? 'Vergleichsfunde (Ort, Publikation)' : 'Comparable finds (site, publication)'}" value="${esc(p.comparable_finds || '')}" onchange="setPieceField(${idx}, 'comparable_finds', this.value)">
                            </div>
                        </details>
                    </div>
                </details>
            </div>
            <div class="frag-actions">
                <button onclick="savePieceToDB(${idx})" class="btn btn-secondary btn-sm"><svg class="icon" aria-hidden="true"><use href="#i-save"/></svg>${de ? 'Speichern' : 'Save'}</button>
                <button onclick="removePiece(${idx})" class="btn btn-ghost btn-sm btn-remove" title="${de ? 'Fragment entfernen' : 'Remove fragment'}"><svg class="icon" aria-hidden="true"><use href="#i-trash"/></svg>${de ? 'Entfernen' : 'Remove'}</button>
            </div>
        </article>`;
    });
    html += '</div>';
    container.innerHTML = html;

    // Set the stored values by field name. (The old version matched selects
    // by position, which put values into the wrong dropdowns.)
    container.querySelectorAll('.gallery-item').forEach(item => {
        const p = activePieces[Number(item.dataset.idx)];
        if (!p) return;
        item.querySelectorAll('select[data-field]').forEach(selectEl => {
            const value = p[selectEl.dataset.field];
            if (value !== undefined && value !== null && value !== '') selectEl.value = value;
        });
    });
    const expandLabel = document.getElementById('gallery-expand-label');
    if (expandLabel) expandLabel.textContent = T('expand_all');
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

