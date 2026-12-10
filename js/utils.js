// ==================================================
// UTILITY FUNCTIONS
// ==================================================
function toast(msg, type='info') {
    const c = document.getElementById('toast-container');
    const t = document.createElement('div');
    t.className = `toast ${type}`;
    t.textContent = msg;
    c.appendChild(t);
    setTimeout(() => { t.style.opacity = '0'; setTimeout(() => t.remove(), 300); }, 3000);
}

// ---- Local password hashes (offline accounts in localStorage) ----
// Supabase Auth handles the real accounts. The local copy only exists for
// offline login, and is stored as salted PBKDF2-SHA256:
//   pbkdf2$<iterations>$<salt base64>$<hash base64>
// Older entries used a 32-bit "smhash_" hash; they are still accepted and
// replaced with PBKDF2 on the next successful login.
const PBKDF2_ITERATIONS = 150000;

function legacyHashPassword(pw) {
    let hash = 0;
    for (let i = 0; i < pw.length; i++) {
        const c = pw.charCodeAt(i);
        hash = ((hash << 5) - hash) + c;
        hash |= 0;
    }
    return 'smhash_' + Math.abs(hash).toString(36);
}

function _hasWebCrypto() {
    return !!(window.crypto && window.crypto.subtle);
}
function _toB64(bytes) { return btoa(String.fromCharCode(...bytes)); }
function _fromB64(str) { return Uint8Array.from(atob(str), c => c.charCodeAt(0)); }

async function _pbkdf2(pw, salt, iterations) {
    const key = await crypto.subtle.importKey('raw', new TextEncoder().encode(pw), 'PBKDF2', false, ['deriveBits']);
    const bits = await crypto.subtle.deriveBits({ name: 'PBKDF2', hash: 'SHA-256', salt, iterations }, key, 256);
    return new Uint8Array(bits);
}

async function hashPassword(pw) {
    // Without Web Crypto (e.g. plain http on a LAN) fall back to the old hash
    if (!_hasWebCrypto()) return legacyHashPassword(pw);
    const salt = crypto.getRandomValues(new Uint8Array(16));
    const hash = await _pbkdf2(pw, salt, PBKDF2_ITERATIONS);
    return `pbkdf2$${PBKDF2_ITERATIONS}$${_toB64(salt)}$${_toB64(hash)}`;
}

async function verifyPassword(pw, stored) {
    if (!stored) return false;
    if (stored.startsWith('pbkdf2$')) {
        if (!_hasWebCrypto()) return false;
        const [, iterations, saltB64, hashB64] = stored.split('$');
        const actual = await _pbkdf2(pw, _fromB64(saltB64), parseInt(iterations, 10));
        const expected = _fromB64(hashB64);
        if (actual.length !== expected.length) return false;
        let diff = 0;
        for (let i = 0; i < actual.length; i++) diff |= actual[i] ^ expected[i];
        return diff === 0;
    }
    return stored === legacyHashPassword(pw);
}

// Replace an old "smhash_" entry with PBKDF2 once we know the password is right
async function upgradeLegacyPasswordHash(key, pw) {
    try {
        const db = getDB();
        const stored = db[key]?.pw_hash;
        if (!stored || stored.startsWith('pbkdf2$') || !_hasWebCrypto()) return;
        if (stored !== legacyHashPassword(pw)) return;
        db[key].pw_hash = await hashPassword(pw);
        saveDB(db);
    } catch (e) {
        console.warn('[ShardMind] Could not upgrade local password hash:', e);
    }
}

function genId() {
    if (crypto && crypto.randomUUID) {
        return `SM-${crypto.randomUUID().replace(/-/g, '').substring(0, 12).toUpperCase()}`;
    }
    const arr = new Uint8Array(6);
    (crypto || window.crypto).getRandomValues(arr);
    return `SM-${Array.from(arr, b => b.toString(16).padStart(2, '0')).join('').toUpperCase()}`;
}

// Convert any ShardMind ID (e.g. "SM-A1B2C3D4") to a valid UUID v5-style deterministic hash.
// Same SM-ID always produces the same UUID, so upsert/onConflict works correctly.
function smIdToUUID(smId) {
    const str = String(smId);
    // Simple deterministic hash → UUID format
    let h1 = 0x811c9dc5, h2 = 0x811c9dc5, h3 = 0x811c9dc5, h4 = 0x811c9dc5;
    for (let i = 0; i < str.length; i++) {
        const c = str.charCodeAt(i);
        h1 = Math.imul(h1 ^ c, 0x01000193);
        h2 = Math.imul(h2 ^ (c + 1), 0x01000193);
        h3 = Math.imul(h3 ^ (c + 2), 0x01000193);
        h4 = Math.imul(h4 ^ (c + 3), 0x01000193);
    }
    const hex = (v) => (v >>> 0).toString(16).padStart(8, '0');
    const h = hex(h1) + hex(h2) + hex(h3) + hex(h4);
    // Format as UUID: 8-4-4-4-12, set version nibble to 5
    return h.substring(0, 8) + '-' + h.substring(8, 12) + '-5' + h.substring(13, 16) + '-' +
           ((parseInt(h[16], 16) & 0x3 | 0x8).toString(16)) + h.substring(17, 20) + '-' + h.substring(20, 32);
}

function getDB() {
    try { return JSON.parse(localStorage.getItem('shardmind_db') || '{}'); } catch { return {}; }
}
function saveDB(db) { 
    try {
        const json = JSON.stringify(db);
        localStorage.setItem('shardmind_db', json);
        console.log(`[ShardMind] Saved DB (${(json.length / 1024).toFixed(1)} KB)`);
    } catch (e) {
        console.error('localStorage save error:', e);
        toast(currentLang === 'de' 
            ? `Speicherfehler: ${e.message || 'Speicher voll?'}. Versuche weniger Daten zu speichern.`
            : `Save error: ${e.message || 'Storage full?'}. Try saving less data.`, 'error');
        throw e;
    }
}

// Check localStorage availability at startup
function checkLocalStorage() {
    try {
        localStorage.setItem('_sm_test', '1');
        localStorage.removeItem('_sm_test');
        return true;
    } catch {
        console.error('localStorage not available');
        return false;
    }
}

function getUserData() {
    const db = getDB();
    if (!currentUser || !db[currentUser]) return { pieces: {}, clusters: {} };
    return db[currentUser].data || { pieces: {}, clusters: {} };
}

// Debounced cloud sync
let _syncTimer = null;
function saveUserData(data) {
    const db = getDB();
    if (currentUser && db[currentUser]) {
        db[currentUser].data = data;
        saveDB(db);
    } else if (currentUser) {
        db[currentUser] = { pw_hash: '', created: new Date().toISOString(), data: data };
        saveDB(db);
    }
    // Debounced sync to Supabase (save after 3s of no changes)
    clearTimeout(_syncTimer);
    _syncTimer = setTimeout(() => syncUserDataToCloud(data), 3000);
}

async function syncUserDataToCloud(data) {
    if (!sb || !currentUser) return;
    // Only sync if user has a valid Supabase auth session (not local-only accounts)
    try {
        const { data: { session } } = await sb.auth.getSession();
        if (!session) return;
    } catch(e) { return; }
    try {
        // Remove thumbnail data URLs to save space (they're huge base64 strings)
        const cleanData = JSON.parse(JSON.stringify(data));
        for (const key of Object.keys(cleanData.pieces || {})) {
            const p = cleanData.pieces[key];
            if (p.thumbnailDataUrl && p.thumbnailDataUrl.length > 5000) {
                p.thumbnailDataUrl = p.thumbnailDataUrl.substring(0, 200) + '...truncated';
            }
            delete p.thumbnailDataUrl_full;
        }
        const { error } = await sb.from('user_collections').upsert({
            user_email: currentUser,
            display_name: displayName || currentUser,
            data: cleanData,
            updated_at: new Date().toISOString()
        }, { onConflict: 'user_email' });
        if (error) console.warn('[ShardMind] Cloud sync failed:', error.message);
        else console.log('[ShardMind] Cloud sync OK');
    } catch(e) { console.warn('[ShardMind] Cloud sync error:', e); }
}

async function loadUserDataFromCloud() {
    if (!sb || !currentUser) return null;
    // Only load if user has a valid Supabase auth session
    try {
        const { data: { session } } = await sb.auth.getSession();
        if (!session) return null;
    } catch(e) { return null; }
    try {
        const { data, error } = await sb.from('user_collections').select('data, updated_at').eq('user_email', currentUser).single();
        if (!error && data) return data;
    } catch(e) {}
    return null;
}

async function shareCollectionWith(targetUsername) {
    if (!sb || !currentUser) { toast('Nicht eingeloggt', 'error'); return; }
    // Require valid Supabase session for sharing
    try {
        const { data: { session } } = await sb.auth.getSession();
        if (!session) { toast(currentLang === 'de' ? 'Bitte mit E-Mail registrieren für Cloud-Funktionen' : 'Please register with email for cloud features', 'warning'); return; }
    } catch(e) { toast('Auth-Fehler', 'error'); return; }
    try {
        // Look up target email from user_collections by display_name
        const { data: target } = await sb.from('user_collections').select('user_email').ilike('display_name', targetUsername).single();
        if (!target) {
            toast(currentLang === 'de' ? `Nutzer "${targetUsername}" nicht gefunden` : `User "${targetUsername}" not found`, 'error');
            return;
        }
        // Add share record
        const { error } = await sb.from('collection_shares').upsert({
            owner_email: currentUser,
            owner_name: displayName || currentUser,
            shared_with_email: target.user_email,
            shared_at: new Date().toISOString()
        }, { onConflict: 'owner_email,shared_with_email' });
        if (error) throw error;
        toast(currentLang === 'de' ? `✓ Sammlung mit ${targetUsername} geteilt!` : `✓ Collection shared with ${targetUsername}!`, 'success');
        renderSharedCollections();
    } catch(e) {
        toast(currentLang === 'de' ? `Fehler: ${e.message}` : `Error: ${e.message}`, 'error');
    }
}

async function revokeShare(sharedWithEmail) {
    if (!sb) return;
    try {
        await sb.from('collection_shares').delete().eq('owner_email', currentUser).eq('shared_with_email', sharedWithEmail);
        toast(currentLang === 'de' ? '✓ Zugriff widerrufen' : '✓ Access revoked', 'info');
        renderSharedCollections();
    } catch(e) {}
}

async function renderSharedCollections() {
    const container = document.getElementById('shared-collections');
    if (!container || !sb) return;
    
    // Collections I shared with others
    let myShares = [];
    try {
        const { data } = await sb.from('collection_shares').select('*').eq('owner_email', currentUser);
        if (data) myShares = data;
    } catch(e) {}
    
    // Collections shared with me
    let sharedWithMe = [];
    try {
        const { data } = await sb.from('collection_shares').select('owner_email, owner_name, shared_at').eq('shared_with_email', currentUser);
        if (data) sharedWithMe = data;
    } catch(e) {}
    
    let html = '';
    
    // My shares
    if (myShares.length > 0) {
        html += `<div style="margin-bottom:12px;"><strong style="font-size:12px;">📤 Du teilst mit:</strong></div>`;
        myShares.forEach(s => {
            html += `<div style="display:flex;justify-content:space-between;align-items:center;padding:6px 10px;background:var(--bg-secondary);border-radius:6px;margin-bottom:4px;font-size:12px;">
                <span>👤 ${s.shared_with_email}</span>
                <button onclick="revokeShare('${s.shared_with_email}')" class="btn btn-sm" style="font-size:10px;padding:2px 8px;color:#ef4444;border:1px solid #ef4444;background:transparent;border-radius:4px;">✕</button>
            </div>`;
        });
    }
    
    // Shared with me
    if (sharedWithMe.length > 0) {
        html += `<div style="margin-top:12px;margin-bottom:8px;"><strong style="font-size:12px;">📥 Geteilt mit dir:</strong></div>`;
        sharedWithMe.forEach(s => {
            html += `<div style="display:flex;justify-content:space-between;align-items:center;padding:6px 10px;background:rgba(99,102,241,0.08);border-radius:6px;margin-bottom:4px;font-size:12px;">
                <span>👤 ${s.owner_name || s.owner_email}</span>
                <button onclick="viewSharedCollection('${s.owner_email}')" class="btn btn-sm" style="font-size:10px;padding:2px 8px;background:var(--accent);color:white;border:none;border-radius:4px;">📂 Ansehen</button>
            </div>`;
        });
    }
    
    if (!html) {
        html = `<div style="font-size:12px;color:var(--text-muted);">${currentLang === 'de' ? 'Noch niemand geteilt.' : 'Not shared with anyone yet.'}</div>`;
    }
    
    container.innerHTML = html;
}

async function viewSharedCollection(ownerEmail) {
    if (!sb) return;
    try {
        const { data, error } = await sb.from('user_collections').select('data, display_name').eq('user_email', ownerEmail).single();
        if (error || !data) { toast('Sammlung nicht gefunden', 'error'); return; }
        
        const pieces = Object.values(data.data?.pieces || {});
        if (pieces.length === 0) { toast('Sammlung ist leer', 'info'); return; }
        
        const addCount = pieces.filter(p => !activePieces.find(ap => ap.id === p.id)).length;
        if (!confirm(currentLang === 'de'
            ? `${pieces.length} Fragmente von ${data.display_name} laden? (${addCount} neu)`
            : `Load ${pieces.length} fragments from ${data.display_name}? (${addCount} new)`)) return;
        
        pieces.forEach(p => {
            if (!activePieces.find(ap => ap.id === p.id)) {
                activePieces.push({...p});
            }
        });
        renderGallery();
        renderGroups();
        toast(currentLang === 'de' ? `📂 ${addCount} Fragmente geladen` : `📂 ${addCount} fragments loaded`, 'success');
    } catch(e) {
        toast('Fehler: ' + e.message, 'error');
    }
}

