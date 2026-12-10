// ==================================================
// AUTH (Supabase with localStorage fallback)
// ==================================================
// Username → Email mapping (stored locally, populated at registration)
function getUserMap() {
    try { return JSON.parse(localStorage.getItem('shardmind_user_map') || '{}'); } catch { return {}; }
}
function saveUserMap(map) {
    localStorage.setItem('shardmind_user_map', JSON.stringify(map));
}

// supabase-js reports network and server problems (e.g. a paused free
// project) as an error object instead of throwing. Those should behave like
// being offline, so login and registration fall back to local accounts.
function isCloudUnavailable(error) {
    if (!error) return false;
    if (error.name === 'AuthRetryableFetchError') return true;
    return !error.status || error.status >= 500;
}

// Try the app without an account: data stays in this browser only
function startGuestSession() {
    currentUser = 'gast@shardmind.local';
    displayName = currentLang === 'de' ? 'Gast' : 'Guest';
    const db = getDB();
    if (!db[currentUser]) {
        db[currentUser] = { pw_hash: '', display_name: displayName, created: new Date().toISOString(), data: { pieces: {}, clusters: {} } };
        saveDB(db);
    }
    localStorage.setItem('shardmind_user', currentUser);
    localStorage.setItem('shardmind_display_name', displayName);
    showApp();
}

async function handleLogin(e) {
    e.preventDefault();
    const username = document.getElementById('login-username').value.trim();
    const pw = document.getElementById('login-password').value;
    const err = document.getElementById('login-error');
    err.style.display = 'none';
    
    // Look up email from username mapping
    const userMap = getUserMap();
    const email = userMap[username.toLowerCase()];
    
    // Try Supabase with email lookup
    if (sb && email) {
        try {
            const { data, error } = await sb.auth.signInWithPassword({ email, password: pw });
            if (!error && data.user) {
                currentUser = email;
                displayName = data.user.user_metadata?.display_name || username;
                _supabaseUserId = data.user.id;
                localStorage.setItem('shardmind_user', currentUser);
                localStorage.setItem('shardmind_display_name', displayName);
                await upgradeLegacyPasswordHash(currentUser, pw);
                migrateLocalData(currentUser);
                showApp();
                return false;
            }
            if (error && isCloudUnavailable(error)) {
                console.warn('[ShardMind] Cloud not reachable, trying local login:', error.message);
            } else if (error) {
                let msg = error.message;
                if (msg.includes('Invalid login')) msg = currentLang === 'de' ? 'Benutzername oder Passwort falsch' : 'Invalid username or password';
                err.textContent = msg;
                err.style.display = 'block';
                return false;
            }
        } catch(ex) {
            console.warn('[ShardMind] Supabase login failed, trying local:', ex);
        }
    }
    
    // Try Supabase with username as email (in case user enters email directly)
    if (sb && !email && username.includes('@')) {
        try {
            const { data, error } = await sb.auth.signInWithPassword({ email: username, password: pw });
            if (!error && data.user) {
                currentUser = data.user.email;
                displayName = data.user.user_metadata?.display_name || username.split('@')[0];
                _supabaseUserId = data.user.id;
                localStorage.setItem('shardmind_user', currentUser);
                localStorage.setItem('shardmind_display_name', displayName);
                // Save mapping for next time
                const map = getUserMap();
                map[displayName.toLowerCase()] = currentUser;
                saveUserMap(map);
                await upgradeLegacyPasswordHash(currentUser, pw);
                migrateLocalData(currentUser);
                showApp();
                return false;
            }
        } catch(ex) {}
    }
    
    // Fallback: local auth (try username as key, then email lookup)
    const db = getDB();
    const localEmail = email || Object.keys(db).find(k => db[k].display_name?.toLowerCase() === username.toLowerCase());
    if (localEmail && db[localEmail] && await verifyPassword(pw, db[localEmail].pw_hash)) {
        await upgradeLegacyPasswordHash(localEmail, pw);
        currentUser = localEmail;
        displayName = db[localEmail].display_name || username;
        localStorage.setItem('shardmind_user', currentUser);
        localStorage.setItem('shardmind_display_name', displayName);
        showApp();
        return false;
    }
    
    // Also try username directly as key (old accounts)
    if (db[username] && await verifyPassword(pw, db[username].pw_hash)) {
        await upgradeLegacyPasswordHash(username, pw);
        currentUser = username;
        displayName = db[username].display_name || username;
        localStorage.setItem('shardmind_user', currentUser);
        localStorage.setItem('shardmind_display_name', displayName);
        showApp();
        return false;
    }
    
    err.textContent = currentLang === 'de' 
        ? (email ? 'Passwort falsch' : 'Benutzername nicht gefunden — hast du dich schon registriert?')
        : (email ? 'Wrong password' : 'Username not found — have you registered?');
    err.style.display = 'block';
    return false;
}

async function handleRegister(e) {
    e.preventDefault();
    const name = document.getElementById('reg-displayname').value.trim();
    const email = document.getElementById('reg-username').value.trim();
    const pw = document.getElementById('reg-password').value;
    const confirm = document.getElementById('reg-confirm').value;
    const msg = document.getElementById('register-msg');
    
    if (!name || name.length < 2) {
        msg.textContent = currentLang === 'de' ? 'Benutzername muss mindestens 2 Zeichen haben' : 'Username must be at least 2 characters';
        msg.style.color = 'var(--error)';
        msg.style.display = 'block'; return false;
    }
    
    // Check if username is already taken
    const userMap = getUserMap();
    if (userMap[name.toLowerCase()]) {
        msg.textContent = currentLang === 'de' ? 'Dieser Benutzername ist bereits vergeben' : 'This username is already taken';
        msg.style.color = 'var(--error)';
        msg.style.display = 'block'; return false;
    }
    
    if (pw !== confirm) {
        msg.textContent = T('register_error_password');
        msg.style.color = 'var(--error)';
        msg.style.display = 'block'; return false;
    }
    if (pw.length < 6) {
        msg.textContent = currentLang === 'de' ? 'Passwort muss mindestens 6 Zeichen lang sein' : 'Password must be at least 6 characters';
        msg.style.color = 'var(--error)';
        msg.style.display = 'block'; return false;
    }
    
    // Try Supabase
    let cloudDown = false;
    if (sb) {
        try {
            const { data, error } = await sb.auth.signUp({ 
                email, 
                password: pw,
                options: {
                    data: { display_name: name }
                }
            });
            if (!error) {
                // Save username → email mapping for login
                const map = getUserMap();
                map[name.toLowerCase()] = email;
                saveUserMap(map);
                // Also create local entry for offline use
                const db = getDB();
                if (!db[email]) {
                    db[email] = { pw_hash: await hashPassword(pw), display_name: name, created: new Date().toISOString(), data: { pieces: {}, clusters: {} } };
                    saveDB(db);
                }
                msg.textContent = currentLang === 'de' ? `✓ Willkommen, ${name}! Du kannst dich jetzt anmelden.` : `✓ Welcome, ${name}! You can now log in.`;
                msg.style.color = 'var(--success)';
                msg.style.display = 'block';
                return false;
            }
            if (isCloudUnavailable(error)) {
                // Cloud not reachable (e.g. paused project): register locally below
                console.warn('[ShardMind] Cloud not reachable, registering locally:', error.message);
                cloudDown = true;
            } else {
                // Translate common errors
                let errMsg = error.message;
                if (errMsg.includes('already registered')) errMsg = currentLang === 'de' ? 'Diese E-Mail ist bereits registriert' : 'This email is already registered';
                msg.textContent = errMsg;
                msg.style.color = 'var(--error)';
                msg.style.display = 'block';
                return false;
            }
        } catch(ex) {
            cloudDown = true;
            console.warn('[ShardMind] Supabase register failed, using local:', ex);
        }
    }
    
    // Fallback: local registration
    const db = getDB();
    if (db[email]) {
        msg.textContent = T('register_error_exists');
        msg.style.color = 'var(--error)';
        msg.style.display = 'block'; return false;
    }
    db[email] = { pw_hash: await hashPassword(pw), display_name: name, created: new Date().toISOString(), data: { pieces: {}, clusters: {} } };
    saveDB(db);
    // Save username → email mapping
    const map2 = getUserMap();
    map2[name.toLowerCase()] = email;
    saveUserMap(map2);
    msg.textContent = currentLang === 'de' ? `✓ Willkommen, ${name}! Du kannst dich jetzt anmelden.` : `✓ Welcome, ${name}! You can now log in.`;
    if (cloudDown) {
        msg.textContent += currentLang === 'de'
            ? ' (Cloud gerade nicht erreichbar – das Konto ist nur auf diesem Gerät gespeichert.)'
            : ' (Cloud not reachable right now – this account is stored on this device only.)';
    }
    msg.style.color = 'var(--success)';
    msg.style.display = 'block';
    return false;
}

async function handleLogout() {
    if (sb) { try { await sb.auth.signOut(); } catch(e) {} }
    currentUser = null;
    displayName = null;
    activePieces = [];
    clusterLabels = [];
    reconImage = null;
    localStorage.removeItem('shardmind_user');
    localStorage.removeItem('shardmind_display_name');
    document.getElementById('app-page').classList.remove('active');
    document.getElementById('login-page').classList.remove('hidden');
    document.getElementById('login-page').style.display = '';
}

function migrateLocalData(email) {
    // If user had data under old username format, keep it accessible
    const db = getDB();
    if (!db[email]) {
        db[email] = { pw_hash: '', created: new Date().toISOString(), data: { pieces: {}, clusters: {} } };
        saveDB(db);
    }
}

