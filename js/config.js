// ==================================================
// STATE & CONFIG
// ==================================================
const APP_VERSION = "2.8";

// Library availability checks (defer-loaded, may not be ready immediately)
function checkLib(name) {
    const libs = { 'jsPDF': () => window.jspdf, 'QRCode': () => window.QRCode, 'THREE': () => window.THREE };
    const check = libs[name];
    if (check && check()) return true;
    toast(currentLang === 'de' 
        ? `⏳ ${name} lädt noch — bitte in wenigen Sekunden erneut versuchen` 
        : `⏳ ${name} still loading — please retry in a few seconds`, 'info');
    return false;
}

// Sync version displays everywhere
// Version sync - runs directly (DOM elements are above this script)
document.querySelectorAll('.app-version-display').forEach(el => {
    el.textContent = `v${APP_VERSION}`;
});
document.title = `ShardMind v${APP_VERSION} — Archaeological Fragment Analysis`;
const BASE_URL = "https://letztiz.github.io/ShardMind/";

// Supabase Cloud Backend
const SUPABASE_URL = 'https://mytznsnsxggirmakpdwx.supabase.co';
const SUPABASE_KEY = 'sb_publishable_X8v-Ae6-KsCw0cp9EMjscQ_K0pfP__v';
let sb = null; // initialized when SDK loads
function initSupabase() {
    if (window.supabase && !sb) {
        sb = window.supabase.createClient(SUPABASE_URL, SUPABASE_KEY);
        console.log('[ShardMind] Supabase connected');
    }
}
// Retry until SDK loads
const _sbInterval = setInterval(() => {
    if (window.supabase) { initSupabase(); clearInterval(_sbInterval); }
}, 500);
setTimeout(() => clearInterval(_sbInterval), 30000);

let currentLang = 'de';
let currentUser = null;
let displayName = null; // shown in UI and cloud DB
let activePieces = [];
let selectedMaterialType = 'keramik';

// Material type definitions with specific features per material
const MATERIAL_TYPES = {
    keramik: { 
        name_de: 'Keramik', name_en: 'Pottery', icon: '🏺',
        features_de: 'Ton, Magerung, Brand, Glasur, Engobe, Dekor',
        features_en: 'Clay, temper, firing, glaze, slip, decoration',
        has_culture: true, has_reconstruction: true, has_decoration: true,
    },
    glas: {
        name_de: 'Glas', name_en: 'Glass', icon: '🪟',
        features_de: 'Farbe, Transparenz, Blasen, Irisierung, Patina',
        features_en: 'Color, transparency, bubbles, iridescence, patina',
        has_culture: true, has_reconstruction: true, has_decoration: true,
    },
    stein: {
        name_de: 'Stein / Lithik', name_en: 'Stone / Lithics', icon: '🪨',
        features_de: 'Gesteinsart, Bearbeitungsspuren, Retuschen, Schliff',
        features_en: 'Rock type, tool marks, retouching, polish',
        has_culture: true, has_reconstruction: false, has_decoration: false,
    },
    metall: {
        name_de: 'Metall', name_en: 'Metal', icon: '⚙️',
        features_de: 'Legierung, Korrosion, Patina, Herstellungstechnik',
        features_en: 'Alloy, corrosion, patina, manufacturing technique',
        has_culture: true, has_reconstruction: false, has_decoration: true,
    },
    knochen: {
        name_de: 'Knochen / Zähne', name_en: 'Bone / Teeth', icon: '🦴',
        features_de: 'Tierart, Skelett-Element, Fragmentierung, Schnittspuren, Verbiss, Brandspuren, Gewicht',
        features_en: 'Species, skeletal element, fragmentation, cut marks, gnaw marks, burning, weight',
        has_culture: false, has_reconstruction: false, has_decoration: false,
        note_de: 'Zweitgrößte Fundgruppe auf europäischen Ausgrabungen. Bei Notbergungen oft nur pro Befund/Schicht gewogen.',
        // Bone-specific vessel parts / categories
        bone_parts: [
            { value: 'langknochen', label_de: 'Langknochen', label_en: 'Long bone' },
            { value: 'platter_knochen', label_de: 'Platter Knochen', label_en: 'Flat bone' },
            { value: 'wirbel', label_de: 'Wirbel', label_en: 'Vertebra' },
            { value: 'rippe', label_de: 'Rippe', label_en: 'Rib' },
            { value: 'schaedel', label_de: 'Schädelfragment', label_en: 'Cranial fragment' },
            { value: 'zahn', label_de: 'Zahn', label_en: 'Tooth' },
            { value: 'gelenk', label_de: 'Gelenkende', label_en: 'Articular end' },
            { value: 'becken', label_de: 'Becken', label_en: 'Pelvis' },
            { value: 'schulterblatt', label_de: 'Schulterblatt', label_en: 'Scapula' },
            { value: 'metapodium', label_de: 'Metapodium', label_en: 'Metapodial' },
            { value: 'phalanx', label_de: 'Phalanx', label_en: 'Phalanx' },
            { value: 'unbestimmt', label_de: 'Unbestimmt', label_en: 'Unidentified' },
        ],
    },
    holz: {
        name_de: 'Holz', name_en: 'Wood', icon: '🪵',
        features_de: 'Holzart, Bearbeitungsspuren, Erhaltungszustand',
        features_en: 'Wood type, tool marks, preservation state',
        has_culture: false, has_reconstruction: false, has_decoration: false,
    },
    sonstiges: {
        name_de: 'Sonstiges', name_en: 'Other', icon: '📦',
        features_de: 'Form, Farbe, Textur',
        features_en: 'Shape, color, texture',
        has_culture: false, has_reconstruction: true, has_decoration: false,
    },
};

function setMaterialType(type) {
    selectedMaterialType = type;
    const mat = MATERIAL_TYPES[type];
    if (mat) {
        const msg = currentLang === 'de' 
            ? `${mat.icon} ${mat.name_de} — Analysierbare Merkmale: ${mat.features_de}`
            : `${mat.icon} ${mat.name_en} — Features: ${mat.features_en}`;
        toast(msg, 'info');
    }
}

// Mode hint updater
function updateModeHint() {
    const hints_de = {
        porcelain: '🏺 Optimiert für gereinigte Scherben auf hellem Labor-Hintergrund',
        auto: '🔄 Probiert mehrere Methoden und wählt die beste',
        light_bg: '⬜ Dunkle Objekte auf hellem Untergrund',
        dark_bg: '⬛ Helle Objekte auf dunklem Untergrund',
        high_contrast: '🎯 Starke Konturenerkennung für schwierige Bilder',
        aerial: '🛩️ NEU: Erkennt Oberflächenfunde auf Drohnen-/Luftbildern — sucht Farbanomalien gegen natürlichen Boden',
        field_survey: '🥾 NEU: Für Feldbegehungen — erkennt Scherben auf Erdboden durch Farb- und Textur-Kontrast',
    };
    const hints_en = {
        porcelain: '🏺 Optimized for cleaned sherds on light lab background',
        auto: '🔄 Tries multiple methods and picks best',
        light_bg: '⬜ Dark objects on light surface',
        dark_bg: '⬛ Light objects on dark surface',
        high_contrast: '🎯 Strong contour detection for difficult images',
        aerial: '🛩️ NEW: Detects surface finds on drone/aerial images — looks for color anomalies against natural ground',
        field_survey: '🥾 NEW: For field walking — detects sherds on soil via color + texture contrast',
    };
    const sel = document.getElementById('select-mode');
    const hint = document.getElementById('mode-hint');
    if (sel && hint) {
        const h = currentLang === 'de' ? hints_de : hints_en;
        hint.textContent = h[sel.value] || '';
    }
}
// Mode selector - runs directly (element at line 1318 is above this script)
{
    const sel = document.getElementById('select-mode');
    if (sel) sel.addEventListener('change', updateModeHint);
}
let clusterLabels = [];
let clusterNames = {};
let customLabels = [];
let uploadedFiles = [];
let reconImage = null;
let reconMatches = [];
let pyReady = false;

