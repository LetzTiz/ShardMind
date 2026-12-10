// ==================================================
// CHANGELOG RENDERING
// ==================================================
function renderChangelog() {
    const container = document.getElementById('changelog-content');
    let html = '';
    
    const sorted = Object.entries(CHANGELOG).sort((a, b) => b[0].localeCompare(a[0]));
    sorted.forEach(([version, data]) => {
        const isCurrent = version === APP_VERSION;
        html += `<div class="changelog-version ${isCurrent ? 'current' : ''}">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <span class="changelog-tag">v${version} — ${data.title} ${isCurrent ? `(${T('changelog_current')})` : ''}</span>
                <span class="changelog-date">📅 ${data.date}</span>
            </div>`;
        if (data.features?.length) {
            html += `<p style="color:var(--text-secondary);font-size:13px;margin-top:8px;font-weight:600;">${T('changelog_features')}:</p><ul class="changelog-list">`;
            data.features.forEach(f => html += `<li>${f}</li>`);
            html += '</ul>';
        }
        if (data.fixes?.length) {
            html += `<p style="color:var(--text-secondary);font-size:13px;margin-top:8px;font-weight:600;">${T('changelog_fixes')}:</p><ul class="changelog-list">`;
            data.fixes.forEach(f => html += `<li>${f}</li>`);
            html += '</ul>';
        }
        html += '</div>';
    });
    
    container.innerHTML = html;
}

// ==================================================
// EXPORT & DELETE ACCOUNT
// ==================================================
function exportUserData() {
    const data = getUserData();
    const db = getDB();
    const user = db[currentUser];
    const exported = {
        username: currentUser,
        created: user?.created,
        pieces_count: Object.keys(data.pieces || {}).length,
        clusters_count: Object.keys(data.clusters || {}).length,
        pieces: Object.keys(data.pieces || {}),
        clusters: Object.keys(data.clusters || {}),
    };
    document.getElementById('export-data-output').innerHTML =
        `<pre style="background:var(--bg-secondary);padding:16px;border-radius:var(--radius);font-size:12px;overflow:auto;max-height:300px;color:var(--text-secondary);font-family:'JetBrains Mono',monospace;">${JSON.stringify(exported, null, 2)}</pre>`;
}

function showDeleteAccountModal() { document.getElementById('delete-modal').classList.add('show'); }
function hideDeleteAccountModal() { document.getElementById('delete-modal').classList.remove('show'); }

function confirmDeleteAccount() {
    const db = getDB();
    delete db[currentUser];
    saveDB(db);
    localStorage.removeItem('shardmind_cookie_consent');
    hideDeleteAccountModal();
    handleLogout();
    toast('Account deleted', 'info');
}

// ==================================================
// PDF LABELS (using jsPDF)
// ==================================================
function createLabelsPDF() {
    // Determine which pieces to label
    const activeSource = document.querySelector('.label-option.active')?.textContent;
    let pieces = [];
    
    if (activeSource?.includes(T('label_session')) || activeSource?.includes('session') || activeSource?.includes('Aktuelle')) {
        pieces = activePieces;
    } else if (activeSource?.includes(T('label_database')) || activeSource?.includes('Datenbank') || activeSource?.includes('Database')) {
        const data = getUserData();
        pieces = Object.values(data.pieces || {});
    } else {
        pieces = customLabels;
    }
    
    if (pieces.length === 0) {
        toast(T('upload_first'), 'error');
        return;
    }
    
    if (!checkLib('jsPDF')) return;
    const { jsPDF } = window.jspdf;
    const doc = new jsPDF('p', 'mm', 'a4');
    const pageW = 210, pageH = 297;
    const marginL = 12, marginT = 18, marginR = 12, marginB = 12;
    const cols = 3, rows = 4;
    const cellW = (pageW - marginL - marginR) / cols;
    const cellH = (pageH - marginT - marginB) / rows;
    const qrSize = 22;
    const padding = 4;
    const itemsPerPage = cols * rows;
    
    pieces.forEach((piece, idx) => {
        if (idx > 0 && idx % itemsPerPage === 0) doc.addPage();
        
        const pageIdx = idx % itemsPerPage;
        const col = pageIdx % cols;
        const row = Math.floor(pageIdx / cols);
        const cellX = marginL + col * cellW;
        const cellY = marginT + row * cellH;
        
        // Header on each new page
        if (pageIdx === 0) {
            doc.setFillColor(51, 76, 127);
            doc.rect(marginL, 4, pageW - marginL - marginR, 10, 'F');
            doc.setTextColor(255, 255, 255);
            doc.setFontSize(11);
            doc.text(`🏺 ShardMind - ${currentUser}`, marginL + 3, 11);
            doc.setFontSize(9);
            const dateStr = new Date().toLocaleDateString('de-DE');
            doc.text(`${dateStr} | ${pieces.length} Labels`, pageW - marginR - 3, 11, { align: 'right' });
        }
        
        // Cell background
        doc.setFillColor((col + row) % 2 === 0 ? 250 : 255, (col + row) % 2 === 0 ? 250 : 255, (col + row) % 2 === 0 ? 250 : 255);
        doc.rect(cellX, cellY, cellW, cellH, 'F');
        
        // Cell border
        doc.setDrawColor(190, 190, 190);
        doc.setLineWidth(0.3);
        doc.rect(cellX, cellY, cellW, cellH, 'S');
        
        // QR Code — include inventory number if set
        const pieceId = piece.id || genId();
        const excavationPrefix = document.getElementById('label-prefix-excavation')?.value || '';
        const inventoryPrefix = document.getElementById('label-prefix-inventory')?.value || '';
        const startNum = parseInt(document.getElementById('label-start-number')?.value || '1');
        const inventoryNr = inventoryPrefix ? `${inventoryPrefix}${String(startNum + idx).padStart(4, '0')}` : '';
        const qrData = inventoryNr 
            ? `${BASE_URL}/?piece=${pieceId}&inv=${encodeURIComponent(inventoryNr)}${excavationPrefix ? '&exc=' + encodeURIComponent(excavationPrefix) : ''}`
            : `${BASE_URL}/?piece=${pieceId}`;
        
        try {
            const qrDiv = document.createElement('div');
            qrDiv.style.position = 'absolute';
            qrDiv.style.left = '-9999px';
            document.body.appendChild(qrDiv);
            
            if (typeof QRCode !== 'undefined') {
                const qrCode = new QRCode(qrDiv, { text: qrData, width: 128, height: 128, correctLevel: QRCode.CorrectLevel.M });
            } else {
                qrDiv.innerHTML = '<span style="font-size:10px;color:var(--text-muted);">QR: ' + qrData.substring(0, 30) + '…</span>';
            }
            
            setTimeout(() => {
                const qrCanvas = qrDiv.querySelector('canvas');
                if (qrCanvas) {
                    const qrData = qrCanvas.toDataURL('image/png');
                    const qrX = cellX + (cellW - qrSize) / 2;
                    doc.addImage(qrData, 'PNG', qrX, cellY + padding, qrSize, qrSize);
                }
                document.body.removeChild(qrDiv);
            }, 50);
        } catch (e) {
            // QR code fallback - draw a simple placeholder
            doc.setDrawColor(200, 200, 200);
            const qrX = cellX + (cellW - qrSize) / 2;
            doc.rect(qrX, cellY + padding, qrSize, qrSize, 'S');
        }
        
        // Text
        let textY = cellY + padding + qrSize + 6;
        
        doc.setTextColor(30, 30, 30);
        doc.setFontSize(9);
        doc.setFont('helvetica', 'bold');
        doc.text(pieceId, cellX + cellW / 2, textY, { align: 'center' });
        
        // Inventory number line
        if (inventoryNr || excavationPrefix) {
            textY += 3.5;
            doc.setFontSize(7.5);
            doc.setFont('helvetica', 'bold');
            doc.setTextColor(51, 76, 127);
            const invLine = [excavationPrefix, inventoryNr].filter(Boolean).join(' / ');
            doc.text(invLine.substring(0, 30), cellX + cellW / 2, textY, { align: 'center' });
        }
        
        textY += 4;
        doc.setFontSize(7);
        doc.setFont('helvetica', 'normal');
        doc.setTextColor(80, 80, 80);
        doc.text((piece.name || 'Fragment').substring(0, 28), cellX + cellW / 2, textY, { align: 'center' });
        
        if (piece.material) {
            textY += 3.5;
            doc.text(`Material: ${piece.material.substring(0, 20)}`, cellX + cellW / 2, textY, { align: 'center' });
        }
        
        if (piece.vessel_part) {
            textY += 3.5;
            doc.text(`Bereich: ${getPartLabel(piece.vessel_part).substring(0, 20)}`, cellX + cellW / 2, textY, { align: 'center' });
        }
        
        if (piece.deco_type && piece.deco_type !== 'keine') {
            textY += 3.5;
            doc.text(`Dekor: ${getDecoLabel(piece.deco_type).substring(0, 20)}`, cellX + cellW / 2, textY, { align: 'center' });
        }
        
        if (piece.excavation) {
            textY += 3.5;
            doc.setFontSize(6);
            doc.setTextColor(130, 130, 130);
            doc.text(`📍 ${piece.excavation.substring(0, 25)}`, cellX + cellW / 2, textY, { align: 'center' });
        }
        
        textY += 3;
        doc.setFontSize(5);
        doc.text(new Date().toLocaleDateString('de-DE'), cellX + cellW / 2, textY, { align: 'center' });
    });
    
    // Footer
    doc.setFontSize(6);
    doc.setTextColor(130, 130, 130);
    doc.text(`ShardMind v${APP_VERSION} | ${BASE_URL}`, marginL, pageH - 6);
    
    // Small delay to allow QR codes to render, then save
    setTimeout(() => {
        doc.save(`labels_${new Date().toISOString().slice(0,10)}.pdf`);
        toast('PDF created!', 'success');
    }, 200);
}

