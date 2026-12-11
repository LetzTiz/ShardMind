// ==================================================
// GUIDED WIZARD
// ==================================================
let wizardStep = 1;
function wizardGoTo(step) {
    wizardStep = Math.max(1, Math.min(5, step));
    document.querySelectorAll('.wizard-step').forEach(s => s.classList.remove('active'));
    document.querySelectorAll('.wizard-progress-dot').forEach(d => { d.classList.remove('active'); d.classList.remove('done'); });
    const el = document.getElementById(`wiz-step-${wizardStep}`);
    if (el) el.classList.add('active');
    for (let i = 1; i <= 5; i++) {
        const dot = document.getElementById(`wiz-dot-${i}`);
        if (i < wizardStep) dot.classList.add('done');
        if (i === wizardStep) dot.classList.add('active');
    }
    const ind = document.getElementById('wizard-step-indicator');
    if (ind) ind.textContent = `Schritt ${wizardStep} / 5`;
}
function wizardNext() { wizardGoTo(wizardStep + 1); }
function wizardPrev() { wizardGoTo(wizardStep - 1); }

// ==================================================
// NAVIGATION
// ==================================================
function showLoginTab(tab) {
    document.querySelectorAll('.login-tab').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.login-form').forEach(f => f.classList.remove('active'));
    document.querySelector(`#${tab}-form`).classList.add('active');
    event.target.classList.add('active');
}

function switchTab(name) {
    const panel = document.getElementById(`tab-${name}`);
    if (!panel) return;
    // Mark the nav entry by its data-tab, so switchTab() also works when it
    // is called from other buttons (wizard) or from code
    document.querySelectorAll('.tab-btn').forEach(b => {
        const on = b.dataset.tab === name;
        b.classList.toggle('active', on);
        if (on) b.setAttribute('aria-current', 'page');
        else b.removeAttribute('aria-current');
    });
    document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
    panel.classList.add('active');
    toggleMobileSidebar(false);
    document.querySelector('.main-content')?.scrollTo?.({ top: 0 });
    window.scrollTo?.({ top: 0 });
    
    // Initialize tab-specific features
    if (name === 'profile') {
        initProfileCanvas();
        updateProfileFragmentSelect();
    }
    if (name === 'context') {
        loadContextFromDB();
    }
    if (name === 'database') {
        renderDatabase();
        renderSharedCollections();
    }
    if (name === 'clouddb') {
        renderCloudDB();
    }
    if (name === 'reconstruction' && typeof renderAssemblyScope === 'function') {
        renderAssemblyScope();
    }
}

function toggleMobileSidebar(open) {
    const sidebar = document.getElementById('sidebar');
    if (!sidebar) return;
    const next = typeof open === 'boolean' ? open : !sidebar.classList.contains('mobile-open');
    sidebar.classList.toggle('mobile-open', next);
    document.body.classList.toggle('nav-open', next);
}

// ==================================================
// LANGUAGE
// ==================================================
function setLanguage(lang) {
    currentLang = lang;
    localStorage.setItem('shardmind_lang', lang);
    
    document.querySelectorAll('.lang-btn').forEach(b => b.classList.remove('active'));
    document.getElementById(`lang-${lang}-btn`)?.classList.add('active');
    document.getElementById(`app-lang-${lang}`)?.classList.add('active');
    
    updateAllTranslations();
}

function updateAllTranslations() {
    // Update tab labels
    document.querySelectorAll('.tab-label').forEach(el => {
        const key = el.dataset.key;
        if (key) {
            const trans = (TRANSLATIONS[currentLang] || TRANSLATIONS.de)[key];
            if (trans) el.textContent = trans;
        }
    });
    
    // Update specific elements
    const updates = {
        'login-tagline': T('login_tagline'),
        'start-tagline': T('app_tagline'),
        'start-title': T('start_title'),
        'txt-advanced': T('advanced_settings'),
        'upload-sub': T('upload_sub'),
        'txt-share-link': T('share_link'),
        'lbl-material-type': T('material'),
        'upload-label': T('upload_label'),
        'sidebar-upload-title': T('upload_title'),
        'lbl-min-size': T('min_size'),
        'lbl-cluster-sens': T('cluster_sens'),
        'lbl-separation': T('separation'),
        'lbl-detection-mode': T('detection_mode'),
        'lbl-project': T('project'),
        'txt-analyze': T('analyze'),
        'txt-clear': T('clear'),
        'gallery-header': T('gallery_header'),
        'groups-header': T('groups_header'),
        'recon-header': T('reconstruction_header'),
        'database-header': T('database_header'),
        'labels-header': T('labels_header'),
        'changelog-header-text': T('changelog_title'),
        'privacy-header-text': T('privacy_title'),
        'help-header-text': T('help_title'),
        'gallery-empty-text': T('upload_first'),
        'search-title': T('search_title'),
        'demo-title': T('demo_title'),
        'demo-hint': T('demo_hint'),
        'demo-pottery-title': T('demo_pottery'),
        'demo-plate-title': T('demo_plate'),
        'lbl-opt-session': T('label_session'),
        'lbl-opt-database': T('label_database'),
        'lbl-opt-custom': T('label_custom'),
        'txt-create-pdf': T('create_pdf'),
        'txt-save-cookies': T('save_cookies'),
        'txt-export': T('export_data'),
        'txt-delete': T('delete_account'),
        'txt-add-custom': T('add_custom'),
        'btn-accept-all': T('accept_all'),
        'btn-accept-necessary': T('accept_necessary'),
        'cookie-title': T('cookie_banner_title'),
        'cookie-text': T('cookie_banner_text'),
        'lbl-cookie-necessary': T('cookie_necessary'),
        'lbl-cookie-functional': T('cookie_functional'),
        'tab-login-btn': T('login_btn'),
        'tab-register-btn': T('register_btn'),
        'lbl-username': T('username'),
        'lbl-password': T('password'),
        'lbl-reg-username': T('username'),
        'lbl-reg-password': T('password'),
        'lbl-reg-confirm': T('password_confirm'),
        'btn-login': T('login_btn'),
        'btn-register': T('register_btn'),
        'btn-guest': T('guest_btn'),
        'guest-hint': T('guest_hint'),
        'account-info-text': T('account_info'),
        'progress-text': T('analyzing'),
        'cookie-settings-title': T('cookie_settings'),
        'priv-necessary-title': T('cookie_necessary'),
        'priv-functional-title': T('cookie_functional'),
        'priv-necessary-desc': T('necessary_desc'),
        'priv-functional-desc': T('functional_desc'),
        'priv-settings-title': T('privacy_settings'),
        // Decoration & Culture
        'deco-header-text': T('deco_header'),
        'deco-explain-text': T('deco_explain'),
        'deco-select-title': T('deco_select'),
        'txt-extract-deco': T('deco_extract'),
        'deco-original-title': T('deco_original'),
        'deco-line-title': T('deco_lineart'),
        'deco-overlay-title': T('deco_overlay'),
        'deco-empty-text': T('deco_empty'),
        'lbl-line-thickness': T('line_thickness'),
        'lbl-detail-level': T('detail_level'),
        'lbl-edge-sensitivity': T('edge_sensitivity'),
        'lbl-deco-type': T('deco_type'),
        'txt-dl-lineart': T('dl_lineart'),
        'txt-dl-overlay': T('dl_overlay'),
        'txt-dl-svg': T('dl_svg'),
        'culture-header-text': T('culture_header'),
        'culture-explain-text': T('culture_explain'),
        'culture-manual-label': T('culture_manual'),
        'txt-classify': T('culture_classify'),
        'culture-empty-text': T('culture_empty'),
        'culture-kb-title': T('culture_kb_title'),
        'culture-kb-desc': T('culture_kb_desc'),
    };
    
    Object.entries(updates).forEach(([id, text]) => {
        const el = document.getElementById(id);
        if (el) el.textContent = text;
    });
    if (typeof updateThemeToggle === 'function') updateThemeToggle();
    
    // Update mode select options
    const modeSelect = document.getElementById('select-mode');
    if (modeSelect) {
        const modes = { porcelain: T('porcelain'), auto: T('auto'), light_bg: T('light_bg'), dark_bg: T('dark_bg'), high_contrast: T('high_contrast'), aerial: T('aerial'), field_survey: T('field_survey') };
        [...modeSelect.options].forEach(opt => { if (modes[opt.value]) opt.textContent = modes[opt.value]; });
    }
    
    // Update privacy and help content
    document.getElementById('privacy-policy-content').innerHTML = currentLang === 'de' ? PRIVACY_DE : PRIVACY_EN;
    document.getElementById('help-content-area').innerHTML = currentLang === 'de' ? HELP_DE : HELP_EN;
}

// ==================================================
// COOKIE CONSENT
// ==================================================
function checkCookieConsent() {
    const consent = localStorage.getItem('shardmind_cookie_consent');
    if (!consent) {
        document.getElementById('cookie-banner').classList.add('show');
    }
}
function acceptAllCookies() {
    localStorage.setItem('shardmind_cookie_consent', JSON.stringify({ necessary: true, functional: true }));
    document.getElementById('cookie-banner').classList.remove('show');
}
function acceptNecessaryCookies() {
    localStorage.setItem('shardmind_cookie_consent', JSON.stringify({ necessary: true, functional: false }));
    document.getElementById('cookie-banner').classList.remove('show');
}
function saveCookieSettings() {
    const func = document.getElementById('priv-func-checkbox').checked;
    localStorage.setItem('shardmind_cookie_consent', JSON.stringify({ necessary: true, functional: func }));
    toast(T('saved'), 'success');
}

// ==================================================
// FILE UPLOAD
// ==================================================
const fileInput = document.getElementById('file-input');
const uploadArea = document.getElementById('upload-area');

fileInput?.addEventListener('change', (e) => {
    uploadedFiles = [...e.target.files];
    renderUploadedFiles();
});

uploadArea?.addEventListener('dragover', (e) => { e.preventDefault(); uploadArea.classList.add('dragover'); });
uploadArea?.addEventListener('dragleave', () => { uploadArea.classList.remove('dragover'); });
uploadArea?.addEventListener('drop', (e) => {
    e.preventDefault(); uploadArea.classList.remove('dragover');
    uploadedFiles = [...e.dataTransfer.files].filter(f => f.type.startsWith('image/'));
    const dt = new DataTransfer();
    uploadedFiles.forEach(f => dt.items.add(f));
    fileInput.files = dt.files;
    renderUploadedFiles();
});

function renderUploadedFiles() {
    const list = document.getElementById('upload-files-list');
    list.innerHTML = uploadedFiles.map(f =>
        `<div class="upload-file-item"><span>${f.name}</span><span>${(f.size/1024).toFixed(0)}KB</span></div>`
    ).join('');
}

// ==================================================
// DEMO IMAGES
// ==================================================
function drawDemoPottery() {
    const canvas = document.getElementById('demo-canvas-pottery');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const w = canvas.width, h = canvas.height;
    ctx.fillStyle = '#e6e6e1';
    ctx.fillRect(0, 0, w, h);
    
    const cx = w/2, cy = h/2, r = 150;
    const colors = ['#374B82','#3C5087','#32467D','#41558C','#2D4178','#465A91'];
    const num = 6;
    const angles = [];
    for (let i = 0; i < num; i++) angles.push(i * 2*Math.PI/num + (Math.random()-0.5)*0.3);
    angles.sort((a,b) => a-b);
    
    for (let i = 0; i < num; i++) {
        const a1 = angles[i];
        let a2 = angles[(i+1)%num];
        if (a2 < a1) a2 += 2*Math.PI;
        const mid = (a1+a2)/2;
        const ox = 80*Math.cos(mid) + (Math.random()-0.5)*40;
        const oy = 80*Math.sin(mid) + (Math.random()-0.5)*40;
        
        ctx.beginPath();
        ctx.moveTo(cx+ox, cy+oy);
        for (let a = a1; a <= a2; a += 0.05) {
            ctx.lineTo(cx+ox+(r+5)*Math.cos(a), cy+oy+(r+5)*Math.sin(a));
        }
        ctx.closePath();
        
        // Clip to circle
        ctx.save();
        ctx.clip();
        ctx.beginPath();
        ctx.arc(cx+ox, cy+oy, r+10, 0, 2*Math.PI);
        ctx.fillStyle = colors[i];
        ctx.fill();
        ctx.restore();
        
        // Draw piece
        ctx.beginPath();
        ctx.moveTo(cx+ox, cy+oy);
        for (let a = a1; a <= a2; a += 0.05) {
            const pr = r - 3 + Math.sin(a*5)*2;
            ctx.lineTo(cx+ox+pr*Math.cos(a), cy+oy+pr*Math.sin(a));
        }
        ctx.closePath();
        ctx.fillStyle = colors[i];
        ctx.fill();
        ctx.strokeStyle = '#2a3560';
        ctx.lineWidth = 2;
        ctx.stroke();
    }
}

function drawDemoPlate() {
    const canvas = document.getElementById('demo-canvas-plate');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const w = canvas.width, h = canvas.height;
    ctx.fillStyle = '#e1e1dc';
    ctx.fillRect(0, 0, w, h);
    
    const cx = w/2, cy = h/2, outerR = 160, innerR = 30;
    const num = 5;
    const angles = [];
    for (let i = 0; i < num; i++) angles.push(i * 2*Math.PI/num + (Math.random()-0.5)*0.2);
    angles.sort((a,b) => a-b);
    
    for (let i = 0; i < num; i++) {
        const a1 = angles[i];
        let a2 = angles[(i+1)%num];
        if (a2 < a1) a2 += 2*Math.PI;
        const mid = (a1+a2)/2;
        const ox = 60*Math.cos(mid) + (Math.random()-0.5)*30;
        const oy = 60*Math.sin(mid) + (Math.random()-0.5)*30;
        
        ctx.beginPath();
        for (let a = a1; a <= a2; a += 0.04) {
            ctx.lineTo(cx+ox+innerR*Math.cos(a), cy+oy+innerR*Math.sin(a));
        }
        for (let a = a2; a >= a1; a -= 0.04) {
            ctx.lineTo(cx+ox+outerR*Math.cos(a), cy+oy+outerR*Math.sin(a));
        }
        ctx.closePath();
        ctx.fillStyle = '#FAF8F5';
        ctx.fill();
        ctx.strokeStyle = '#C8C3BE';
        ctx.lineWidth = 2;
        ctx.stroke();
        
        // Rim dots
        for (let a = a1; a <= a2; a += (a2-a1)/6) {
            ctx.beginPath();
            ctx.arc(cx+ox+(outerR-15)*Math.cos(a), cy+oy+(outerR-15)*Math.sin(a), 3, 0, 2*Math.PI);
            ctx.fillStyle = '#A59B8C';
            ctx.fill();
        }
    }
}

function downloadDemoImage(type) {
    const canvas = document.getElementById(`demo-canvas-${type}`);
    if (!canvas) return;
    const link = document.createElement('a');
    link.download = `demo_${type}.png`;
    link.href = canvas.toDataURL('image/png');
    link.click();
}

// ==================================================
// SHOW APP
// ==================================================
function showApp() {
    document.getElementById('login-page').style.display = 'none';
    document.getElementById('app-page').classList.add('active');
    document.getElementById('sidebar-username').textContent = displayName || currentUser || '?';
    const avatar = document.getElementById('sidebar-avatar');
    if (avatar) avatar.textContent = String(displayName || currentUser || '?').trim().charAt(0).toUpperCase() || '?';
    
    updateAllTranslations();
    updateDBMetrics();
    renderChangelog();
    renderCultureKnowledgeBase();
    drawDemoPottery();
    drawDemoPlate();
    
    // Try to sync personal DB from cloud (in background)
    setTimeout(async () => {
        const cloudData = await loadUserDataFromCloud();
        if (cloudData && cloudData.data) {
            const localData = getUserData();
            const localCount = Object.keys(localData.pieces || {}).length;
            const cloudCount = Object.keys(cloudData.data.pieces || {}).length;
            // If cloud has more data, offer to merge
            if (cloudCount > localCount && cloudCount > 0) {
                const merge = confirm(currentLang === 'de'
                    ? `Cloud-Datenbank hat ${cloudCount} Fragmente (lokal: ${localCount}). Cloud-Daten laden?`
                    : `Cloud database has ${cloudCount} fragments (local: ${localCount}). Load cloud data?`);
                if (merge) {
                    const merged = { ...localData };
                    merged.pieces = { ...merged.pieces, ...cloudData.data.pieces };
                    merged.clusters = { ...merged.clusters, ...(cloudData.data.clusters || {}) };
                    saveUserData(merged);
                    updateDBMetrics();
                    toast(currentLang === 'de' ? '☁️ Cloud-Daten geladen!' : '☁️ Cloud data loaded!', 'success');
                }
            }
        }
        // Also sync current data up to cloud
        syncUserDataToCloud(getUserData());
    }, 2000);
}

function updateDBMetrics() {
    const data = getUserData();
    const pc = Object.keys(data.pieces || {}).length;
    const gc = Object.keys(data.clusters || {}).length;
    const fragEl = document.getElementById('db-fragments-count');
    if (fragEl) fragEl.textContent = pc;
    const groupEl = document.getElementById('db-groups-count');
    if (groupEl) groupEl.textContent = gc;
}

// ==================================================
// SEARCH
// ==================================================
function searchFragment() {
    const id = document.getElementById('search-input').value.trim().toUpperCase();
    if (!id) return;
    
    const result = document.getElementById('search-result');
    
    // Search in active pieces
    let found = activePieces.find(p => p.id === id);
    
    // Search in database
    if (!found) {
        const data = getUserData();
        found = data.pieces?.[id];
    }
    
    if (found) {
        result.innerHTML = `<div style="padding:12px;background:rgba(74,222,128,0.08);border:1px solid rgba(74,222,128,0.2);border-radius:var(--radius);margin-top:8px;">
            <strong style="color:var(--success);">${T('search_found')}</strong><br>
            <span style="font-family:'JetBrains Mono',monospace;color:var(--accent);">${found.id}</span><br>
            <span style="color:var(--text-secondary);">${found.name || 'Fragment'} | ${found.material || '-'}</span>
            ${found.thumbnailDataUrl ? `<br><img src="${found.thumbnailDataUrl}" style="width:80px;margin-top:8px;border-radius:6px;">` : ''}
        </div>`;
    } else {
        result.innerHTML = `<div style="padding:12px;background:rgba(248,113,113,0.08);border:1px solid rgba(248,113,113,0.2);border-radius:var(--radius);margin-top:8px;">
            <strong style="color:var(--error);">${T('search_not_found')}: ${id}</strong>
        </div>`;
    }
}

// ==================================================
// LABEL SOURCE SELECTION
// ==================================================
function selectLabelSource(source) {
    document.querySelectorAll('.label-option').forEach(o => o.classList.remove('active'));
    event.target.classList.add('active');
    
    document.getElementById('label-session-content').style.display = source === 'session' ? '' : 'none';
    document.getElementById('label-database-content').style.display = source === 'database' ? '' : 'none';
    document.getElementById('label-custom-content').style.display = source === 'custom' ? '' : 'none';
}

function addCustomLabel() {
    const id = document.getElementById('custom-label-id').value || genId();
    const name = document.getElementById('custom-label-name').value || 'Custom';
    const desc = document.getElementById('custom-label-desc').value;
    const proj = document.getElementById('custom-label-proj').value;
    
    customLabels.push({ id, name, description: desc, excavation: proj, material: '', created: new Date().toISOString() });
    renderCustomLabels();
    toast(T('saved'), 'success');
}

function renderCustomLabels() {
    const list = document.getElementById('custom-labels-list');
    if (customLabels.length === 0) { list.innerHTML = ''; return; }
    
    list.innerHTML = customLabels.map((l, i) =>
        `<div class="custom-label-item">
            <span><strong>${l.id}</strong> — ${l.name}</span>
            <button class="btn btn-sm btn-secondary" onclick="customLabels.splice(${i},1);renderCustomLabels();">✕</button>
        </div>`
    ).join('') + `<button class="btn btn-sm btn-danger" style="margin-top:8px;" onclick="customLabels=[];renderCustomLabels();">🗑️ ${T('clear_custom')}</button>`;
}

