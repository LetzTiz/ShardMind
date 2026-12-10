// ==================================================
// INIT
// ==================================================
function init() {
    // Clear emergency fallback timer — init() is running properly
    if (window.__smLoadingTimer) clearTimeout(window.__smLoadingTimer);
    
    try {
        currentLang = localStorage.getItem('shardmind_lang') || 'de';
    } catch(e) { currentLang = 'de'; }
    
    try { setLanguage(currentLang); } catch(e) { console.error('[ShardMind] setLanguage failed:', e); }
    try { checkCookieConsent(); } catch(e) { console.error('[ShardMind] checkCookieConsent failed:', e); }
    
    // Hide loading screen (CSS animation handles this too as fallback)
    try {
        const ls = document.getElementById('loading-screen');
        if (ls) {
            ls.style.display = 'none';
            ls.classList.add('hidden');
        }
    } catch(e) {}
    
    // Auto-login: check Supabase session, then localStorage fallback
    try {
        const savedUser = localStorage.getItem('shardmind_user');
        const savedName = localStorage.getItem('shardmind_display_name');
        if (savedUser) {
            currentUser = savedUser;
            displayName = savedName || savedUser.split('@')[0];
            // Ensure local DB entry exists
            const db = getDB();
            if (!db[savedUser]) {
                db[savedUser] = { pw_hash: '', display_name: displayName, created: new Date().toISOString(), data: { pieces: {}, clusters: {} } };
                saveDB(db);
            }
            showApp();
        } else {
            document.getElementById('login-page').style.display = '';
        }
        
        // Also try Supabase session restore (async, might override)
        setTimeout(async () => {
            if (!sb) initSupabase();
            if (sb) {
                try {
                    const { data: { session } } = await sb.auth.getSession();
                    if (session && session.user) {
                        const email = session.user.email;
                        const name = session.user.user_metadata?.display_name;
                        _supabaseUserId = session.user.id;
                        if (currentUser !== email) {
                            currentUser = email;
                            displayName = name || email.split('@')[0];
                            localStorage.setItem('shardmind_user', email);
                            localStorage.setItem('shardmind_display_name', displayName);
                            migrateLocalData(email);
                            showApp();
                        } else if (name && displayName !== name) {
                            displayName = name;
                            localStorage.setItem('shardmind_display_name', name);
                            document.getElementById('sidebar-username').textContent = name;
                        }
                    }
                } catch(e) { console.warn('[ShardMind] Supabase session check failed:', e); }
            }
        }, 1000);
    } catch(e) { 
        console.error('[ShardMind] Login check failed:', e);
        try { document.getElementById('login-page').style.display = ''; } catch(e2) {}
    }
    
    // Start monitoring Python environment
    try { monitorPythonLoading(); } catch(e) { console.error('[ShardMind] monitorPythonLoading failed:', e); }
    
    // Offline detection
    try {
        updateOfflineStatus();
        window.addEventListener('online', updateOfflineStatus);
        window.addEventListener('offline', updateOfflineStatus);
    } catch(e) {}
    
    console.log('[ShardMind] init() completed successfully');
}

function updateOfflineStatus() {
    const indicator = document.getElementById('offline-indicator');
    if (indicator) {
        if (!navigator.onLine) {
            indicator.style.display = '';
            indicator.innerHTML = currentLang === 'de' 
                ? '📡 Offline — Nach dem ersten Laden funktioniert die Analyse lokal ohne Internet'
                : '📡 Offline — After initial load, analysis runs locally without internet';
        } else {
            indicator.style.display = 'none';
        }
    }
}

// ==================================================
// SHARE FUNCTIONS
// ==================================================
function copyShareLink() {
    const url = BASE_URL;
    const text = `ShardMind — Bildanalyse und Dokumentation archäologischer Fundfragmente\n${url}\n\nBrowser-basiert, offline-fähig, kostenlos. Feedback willkommen!`;
    if (navigator.clipboard) {
        navigator.clipboard.writeText(text).then(() => {
            toast(currentLang === 'de' ? '🔗 Link kopiert!' : '🔗 Link copied!', 'success');
        }).catch(() => {
            fallbackCopy(text);
        });
    } else {
        fallbackCopy(text);
    }
}

function fallbackCopy(text) {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.left = '-999px';
    document.body.appendChild(ta);
    ta.select();
    document.execCommand('copy');
    document.body.removeChild(ta);
    toast(currentLang === 'de' ? '🔗 Link kopiert!' : '🔗 Link copied!', 'success');
}

function shareViaEmail() {
    const subject = encodeURIComponent('ShardMind — Bildanalyse für archäologische Fundfragmente');
    const body = encodeURIComponent(
        `Hallo,\n\nich möchte dir ShardMind zeigen — ein browser-basiertes Tool zur automatischen Analyse und Dokumentation archäologischer Fundfragmente (Keramik, Glas, Knochen u.a.).\n\n` +
        `→ ${BASE_URL}\n\n` +
        `Features: Segmentierung, Munsell-Farbbestimmung, Gruppierung, Kulturzuweisung, Inventarliste, Luftbild-Erkennung.\n` +
        `Alles läuft im Browser, kein Server, offline-fähig.\n\n` +
        `Das Team freut sich über Feedback von Fachleuten!\n\nViele Grüße`
    );
    window.open(`mailto:?subject=${subject}&body=${body}`);
}

// ==================================================
// PYTHON ENVIRONMENT MONITORING
// ==================================================

let pyLoadStartTime = Date.now();
let pyLoadTimeout = null;
let pyMonitorInterval = null;
const PY_TIMEOUT_MS = 120000; // 120 seconds

function monitorPythonLoading() {
    pyLoadStartTime = Date.now();
    
    // Poll for pyReady every 500ms
    pyMonitorInterval = setInterval(() => {
        const elapsed = Date.now() - pyLoadStartTime;
        const elapsedSec = Math.round(elapsed / 1000);
        
        if (pyReady || window.py_analyze) {
            // Python is ready!
            pyReady = true;
            clearInterval(pyMonitorInterval);
            setPyStatus('ready', currentLang === 'de' ? '✓ Python-Engine bereit' : '✓ Python engine ready');
            return;
        }
        
        if (elapsed > PY_TIMEOUT_MS) {
            // Timeout
            clearInterval(pyMonitorInterval);
            setPyStatus('error', currentLang === 'de' 
                ? `Zeitüberschreitung (${elapsedSec}s). Pakete konnten nicht geladen werden.`
                : `Timeout (${elapsedSec}s). Packages could not be loaded.`);
            return;
        }
        
        // Still loading - update status with elapsed time
        const statusText = currentLang === 'de'
            ? `Python-Engine lädt... (${elapsedSec}s)`
            : `Python engine loading... (${elapsedSec}s)`;
        
        const statusEl = document.getElementById('py-status-text');
        if (statusEl) statusEl.textContent = statusText;
        
        // Also update loading screen text if still visible
        const loadingPkg = document.getElementById('loading-packages');
        if (loadingPkg) loadingPkg.textContent = statusText;
        
    }, 500);
    
    // Listen for PyScript errors
    window.addEventListener('error', (e) => {
        if (e.message && (e.message.includes('pyodide') || e.message.includes('pyscript') || e.message.includes('micropip'))) {
            clearInterval(pyMonitorInterval);
            setPyStatus('error', currentLang === 'de' 
                ? `Fehler beim Laden: ${e.message.substring(0, 80)}`
                : `Load error: ${e.message.substring(0, 80)}`);
        }
        // General crash recovery — hide progress bar, show toast
        if (e.message && (e.message.includes('memory') || e.message.includes('OOM') || e.message.includes('allocation'))) {
            const progress = document.getElementById('analysis-progress');
            if (progress) progress.style.display = 'none';
            toast(currentLang === 'de' 
                ? '⚠️ Speicherfehler — Bild zu groß. Bitte ein kleineres Bild verwenden (max. ~10 MP empfohlen).'
                : '⚠️ Memory error — image too large. Please use a smaller image (max ~10 MP recommended).', 'error');
        }
    });
    
    // Listen for unhandled promise rejections (common with PyScript)
    window.addEventListener('unhandledrejection', (e) => {
        const reason = e.reason ? String(e.reason).substring(0, 100) : 'Unknown error';
        if (reason.includes('pyodide') || reason.includes('pyscript') || reason.includes('micropip') || reason.includes('Package')) {
            clearInterval(pyMonitorInterval);
            console.error('PyScript load error:', reason);
            setPyStatus('error', currentLang === 'de'
                ? `Paket-Fehler: ${reason.substring(0, 60)}`
                : `Package error: ${reason.substring(0, 60)}`);
        }
    });
}

function setPyStatus(state, text) {
    const bar = document.getElementById('py-status-bar');
    const textEl = document.getElementById('py-status-text');
    const retryBtn = document.getElementById('py-retry-btn');
    
    if (!bar) return;
    
    bar.className = 'py-status-bar ' + state;
    if (textEl) textEl.textContent = text;
    
    if (state === 'error') {
        retryBtn.style.display = '';
    } else if (state === 'ready') {
        retryBtn.style.display = 'none';
        // Auto-hide after 5 seconds on success
        setTimeout(() => {
            bar.style.transition = 'opacity 0.5s, max-height 0.5s';
            bar.style.opacity = '0';
            bar.style.maxHeight = '0';
            bar.style.padding = '0';
            bar.style.margin = '0';
            bar.style.overflow = 'hidden';
        }, 5000);
    } else {
        retryBtn.style.display = 'none';
    }
}

function retryPyLoad() {
    setPyStatus('loading', currentLang === 'de' ? 'Neustart...' : 'Restarting...');
    toast(currentLang === 'de' ? 'Seite wird neu geladen...' : 'Reloading page...', 'info');
    setTimeout(() => location.reload(), 800);
}

// Don't wait for DOMContentLoaded — script is at end of body, DOM is ready
try {
    init();
} catch(e) {
    console.error('[ShardMind] CRITICAL: init() crashed:', e);
    // Emergency: force show login page
    try {
        document.getElementById('loading-screen').style.display = 'none';
        document.getElementById('login-page').style.display = '';
    } catch(e2) {}
}
