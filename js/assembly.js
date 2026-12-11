// ==================================================
// ASSEMBLY: put fragments back together by their break edges
// (the matching itself runs in Python: py_assemble in py/analysis.py)
// ==================================================
const ASSEMBLY_MAX_PIECES = 30;

function _assemblyPieces() {
    // contour_global only exists for fragments of the current analysis
    return activePieces.filter(p => Array.isArray(p.contour_global) && p.contour_global.length > 4 && p.thumbnailDataUrl);
}

function _escHtml(v) {
    return String(v ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function renderAssemblyScope() {
    const sel = document.getElementById('assemble-scope');
    if (!sel) return;
    const de = currentLang === 'de';
    const pieces = _assemblyPieces();
    const previous = sel.value;
    let html = `<option value="all">${de ? 'Alle Fragmente' : 'All fragments'} (${pieces.length})</option>`;
    const clusterIds = [...new Set(pieces.map(p => p.cluster ?? -1))].filter(c => c >= 0).sort((a, b) => a - b);
    clusterIds.forEach(cid => {
        const n = pieces.filter(p => p.cluster === cid).length;
        if (n < 2) return;
        const name = clusterNames[cid] || `${de ? 'Gruppe' : 'Group'} ${cid + 1}`;
        html += `<option value="${cid}">${_escHtml(name)} (${n})</option>`;
    });
    sel.innerHTML = html;
    if ([...sel.options].some(o => o.value === previous)) sel.value = previous;
    const btn = document.getElementById('btn-assemble');
    if (btn) btn.disabled = pieces.length < 2;
}

async function runAssembly() {
    const de = currentLang === 'de';
    const status = document.getElementById('assemble-status');
    const scope = document.getElementById('assemble-scope')?.value || 'all';
    let pieces = _assemblyPieces();
    if (scope !== 'all') pieces = pieces.filter(p => String(p.cluster) === scope);

    if (pieces.length < 2) {
        toast(de ? 'Dafür brauchst du mindestens zwei Scherben aus einer Analyse.' : 'You need at least two fragments from an analysis.', 'error');
        return;
    }
    if (pieces.length > ASSEMBLY_MAX_PIECES) {
        toast(de ? `Bitte wähle eine Gruppe aus (höchstens ${ASSEMBLY_MAX_PIECES} Scherben auf einmal).`
                 : `Please choose a group (at most ${ASSEMBLY_MAX_PIECES} fragments at once).`, 'info');
        return;
    }
    if (!window.py_assemble) {
        toast(de ? 'Die Python-Engine lädt noch. Versuch es gleich noch einmal.' : 'The Python engine is still loading. Try again in a moment.', 'info');
        return;
    }

    const btn = document.getElementById('btn-assemble');
    if (btn) btn.disabled = true;
    status.classList.add('busy');
    status.innerHTML = `<div class="scale-progress" aria-hidden="true"><span></span></div>
        <span>${de ? `Vergleiche die Kanten von ${pieces.length} Scherben. Das kann bis zu einer Minute dauern, so lange reagiert die Seite nicht.`
                   : `Comparing the edges of ${pieces.length} fragments. This can take up to a minute; the page will not respond meanwhile.`}</span>`;
    // let the browser draw the status before Python blocks the page
    await new Promise(resolve => requestAnimationFrame(() => setTimeout(resolve, 60)));

    const result = await callPyAssembly(pieces);
    if (btn) btn.disabled = false;
    status.classList.remove('busy');
    if (!result || result.error) {
        status.textContent = de ? 'Beim Zusammensetzen ist ein Fehler aufgetreten. Details stehen in der Browser-Konsole.'
                                : 'Something went wrong while assembling. Details are in the browser console.';
        if (result && result.error) console.error('[ShardMind] Assembly:', result.error);
        return;
    }
    renderAssemblyResult(result, pieces);
}

function renderAssemblyResult(result, pieces) {
    const de = currentLang === 'de';
    const status = document.getElementById('assemble-status');
    const container = document.getElementById('assemble-results');
    const byId = Object.fromEntries(pieces.map(p => [p.id, p]));
    const label = id => _escHtml(byId[id]?.name || id);
    const groups = result.groups || [];
    const placed = groups.reduce((n, g) => n + g.members.length, 0);

    if (groups.length === 0) {
        status.textContent = de ? `Fertig nach ${result.seconds} s.` : `Done after ${result.seconds} s.`;
        container.innerHTML = `<div class="empty-state">
            <svg class="icon icon-xl" aria-hidden="true"><use href="#i-puzzle"/></svg>
            <p>${de ? 'Keine Verbindung war sicher genug. Das passiert, wenn die Scherben nicht zusammengehören, Zwischenstücke fehlen oder die Kanten stark abgenutzt sind.'
                    : 'No join was confident enough. This happens when fragments do not belong together, pieces in between are missing, or edges are heavily worn.'}</p>
        </div>`;
        return;
    }

    status.textContent = de
        ? `Fertig nach ${result.seconds} s: ${placed} von ${result.n} Scherben in ${groups.length} ${groups.length === 1 ? 'Gruppe' : 'Gruppen'} zusammengesetzt.`
        : `Done after ${result.seconds} s: ${placed} of ${result.n} fragments assembled into ${groups.length} ${groups.length === 1 ? 'group' : 'groups'}.`;

    let html = groups.map((g, k) => `
        <article class="panel assemble-group">
            <div class="assemble-group-head">
                <div>
                    <h3 class="panel-title">${de ? 'Vorschlag' : 'Proposal'} ${k + 1}</h3>
                    <span class="hint">${g.members.length} ${de ? 'Scherben' : 'fragments'}, ${g.joins.length} ${de ? 'Verbindungen' : 'joins'}</span>
                </div>
                <a class="btn btn-ghost btn-sm" download="shardmind-zusammengesetzt-${k + 1}.png" href="${g.imageDataUrl}">
                    <svg class="icon" aria-hidden="true"><use href="#i-download"/></svg>${de ? 'Bild speichern' : 'Save image'}
                </a>
            </div>
            <img class="assemble-img" src="${g.imageDataUrl}" alt="${de ? 'Zusammengesetzte Scherben' : 'Assembled fragments'} ${k + 1}">
            <details class="assemble-joins">
                <summary>${de ? 'Verbindungen anzeigen' : 'Show joins'}</summary>
                <ul>${g.joins.map(j => `<li><span>${label(j.a)} ↔ ${label(j.b)}</span><span class="assemble-fit" title="${de ? 'Passung laut Kantenvergleich' : 'Fit from edge comparison'}">${Math.round(j.p * 100)} %</span></li>`).join('')}</ul>
            </details>
        </article>`).join('');
    if (result.unplaced && result.unplaced.length) {
        html += `<p class="hint">${de ? 'Ohne sichere Verbindung' : 'No confident join'}: ${result.unplaced.map(label).join(', ')}</p>`;
    }
    container.innerHTML = html;
}
