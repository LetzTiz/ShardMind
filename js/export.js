// ==================================================
// INVENTORY LIST GENERATOR
// ==================================================
function generateInventoryList(source) {
    let pieces = [];
    let title = '';
    const de = currentLang === 'de';

    if (source === 'gallery') {
        pieces = [...activePieces];
        title = de ? 'Inventarliste — Aktuelle Galerie' : 'Inventory — Current Gallery';
    } else if (source === 'cloud') {
        pieces = _cloudCache || [];
        title = de ? 'Inventarliste — Veröffentlichte Funde' : 'Inventory — Published Finds';
    } else {
        const data = getUserData();
        pieces = Object.values(data.pieces || {});
        title = de ? 'Inventarliste — Gespeicherte Sammlung' : 'Inventory — Saved Collection';
    }

    if (pieces.length === 0) {
        toast(de ? 'Keine Fragmente vorhanden' : 'No fragments available', 'error');
        return;
    }

    // Group by material
    const byMaterial = {};
    pieces.forEach(p => {
        const mat = p.material || (de ? 'Unbestimmt' : 'Unknown');
        if (!byMaterial[mat]) byMaterial[mat] = [];
        byMaterial[mat].push(p);
    });

    // Count diagnostics
    const diagCount = pieces.filter(p => {
        try { return isDiagnostic(p); } catch { return false; }
    }).length;

    // Build print-friendly HTML
    const now = new Date().toLocaleDateString('de-DE', { year: 'numeric', month: 'long', day: 'numeric' });

    let tableRows = '';
    let nr = 1;
    pieces.forEach(p => {
        const meta = p.metadata || {};
        const ctx = p.context || meta.context || {};
        const id = meta.sm_id || p.id || '?';
        const diag = (() => { try { return isDiagnostic(p); } catch { return false; } })();
        tableRows += `<tr style="${nr % 2 === 0 ? 'background:#f8f7f5;' : ''}">
            <td style="padding:4px 8px;border:1px solid #ddd;font-size:11px;text-align:center;">${nr}</td>
            <td style="padding:4px 8px;border:1px solid #ddd;font-size:11px;font-family:monospace;">${id.substring(0,14)}</td>
            <td style="padding:4px 8px;border:1px solid #ddd;font-size:11px;">${p.name || p.material || '-'}</td>
            <td style="padding:4px 8px;border:1px solid #ddd;font-size:11px;">${p.material || '-'}</td>
            <td style="padding:4px 8px;border:1px solid #ddd;font-size:11px;">${p.color_name || '-'}${p.munsell ? ' (' + p.munsell + ')' : ''}</td>
            <td style="padding:4px 8px;border:1px solid #ddd;font-size:11px;">${p.vessel_part ? getPartLabel(p.vessel_part) : '-'}</td>
            <td style="padding:4px 8px;border:1px solid #ddd;font-size:11px;">${p.vessel_form ? getVesselFormLabel(p.vessel_form) : '-'}</td>
            <td style="padding:4px 8px;border:1px solid #ddd;font-size:11px;">${p.deco_type && p.deco_type !== 'keine' ? getDecoLabel(p.deco_type) : '-'}</td>
            <td style="padding:4px 8px;border:1px solid #ddd;font-size:11px;">${p.manufacturing || meta.manufacturing || ctx.technique || '-'}</td>
            <td style="padding:4px 8px;border:1px solid #ddd;font-size:11px;">${p.weight_g || meta.weight || p.weight || '-'}</td>
            <td style="padding:4px 8px;border:1px solid #ddd;font-size:11px;">${p.excavation || ctx.site || '-'}</td>
            <td style="padding:4px 8px;border:1px solid #ddd;font-size:11px;text-align:center;">${diag ? '✓' : ''}</td>
        </tr>`;
        nr++;
    });

    // Material summary
    let matSummary = '';
    Object.entries(byMaterial).sort((a,b) => b[1].length - a[1].length).forEach(([mat, arr]) => {
        matSummary += `<tr><td style="padding:3px 8px;border:1px solid #ddd;font-size:11px;">${mat}</td><td style="padding:3px 8px;border:1px solid #ddd;font-size:11px;text-align:center;">${arr.length}</td><td style="padding:3px 8px;border:1px solid #ddd;font-size:11px;text-align:center;">${(arr.length / pieces.length * 100).toFixed(1)}%</td></tr>`;
    });

    const inventoryHtml = `<!DOCTYPE html>
<html><head><meta charset="UTF-8"><title>${title}</title>
<style>
    body { font-family: 'Segoe UI', Arial, sans-serif; color: #333; max-width: 1100px; margin: 0 auto; padding: 20px; }
    h1 { font-family: Georgia, serif; color: #8B7355; border-bottom: 2px solid #C19A6B; padding-bottom: 8px; font-size: 22px; }
    h2 { color: #8B7355; font-size: 16px; margin-top: 24px; }
    .stats { display: flex; gap: 24px; margin: 16px 0; flex-wrap: wrap; }
    .stat { background: #f5f0eb; border-radius: 8px; padding: 12px 18px; text-align: center; }
    .stat-num { font-size: 28px; font-weight: bold; color: #C19A6B; }
    .stat-label { font-size: 11px; color: #888; text-transform: uppercase; }
    table { border-collapse: collapse; width: 100%; margin-top: 8px; }
    th { background: #C19A6B; color: white; padding: 6px 8px; font-size: 11px; text-align: left; border: 1px solid #b08a5b; }
    @media print { body { max-width: 100%; } .no-print { display: none; } }
</style></head><body>
<div class="no-print" style="margin-bottom:16px;display:flex;gap:8px;">
    <button onclick="window.print()" style="padding:8px 16px;background:#C19A6B;color:white;border:none;border-radius:6px;cursor:pointer;font-size:13px;">🖨️ ${de ? 'Drucken' : 'Print'}</button>
    <button onclick="window.close()" style="padding:8px 16px;background:#eee;color:#333;border:1px solid #ccc;border-radius:6px;cursor:pointer;font-size:13px;">${de ? 'Schließen' : 'Close'}</button>
</div>
<h1>📋 ${title}</h1>
<p style="font-size:12px;color:#888;">${de ? 'Erstellt am' : 'Generated on'} ${now} · ShardMind v${APP_VERSION}</p>

<div class="stats">
    <div class="stat"><div class="stat-num">${pieces.length}</div><div class="stat-label">${de ? 'Fragmente gesamt' : 'Total fragments'}</div></div>
    <div class="stat"><div class="stat-num">${diagCount}</div><div class="stat-label">${de ? 'Diagnostisch' : 'Diagnostic'}</div></div>
    <div class="stat"><div class="stat-num">${Object.keys(byMaterial).length}</div><div class="stat-label">${de ? 'Materialien' : 'Materials'}</div></div>
    <div class="stat"><div class="stat-num">${[...new Set(pieces.map(p => p.excavation || (p.context||{}).site).filter(Boolean))].length}</div><div class="stat-label">${de ? 'Fundorte' : 'Sites'}</div></div>
</div>

<h2>${de ? 'Materialverteilung' : 'Material Distribution'}</h2>
<table style="max-width:400px;">
    <tr><th>${de ? 'Material' : 'Material'}</th><th style="text-align:center;">${de ? 'Anzahl' : 'Count'}</th><th style="text-align:center;">${de ? 'Anteil' : 'Share'}</th></tr>
    ${matSummary}
</table>

<h2>${de ? 'Inventarliste' : 'Inventory List'}</h2>
<table>
    <tr>
        <th>Nr.</th><th>ID</th><th>${de ? 'Name' : 'Name'}</th><th>${de ? 'Material' : 'Material'}</th>
        <th>${de ? 'Farbe' : 'Color'}</th><th>${de ? 'Gefäßbereich' : 'Vessel part'}</th>
        <th>${de ? 'Gefäßform' : 'Vessel form'}</th><th>${de ? 'Dekor' : 'Decoration'}</th>
        <th>${de ? 'Herstellung' : 'Manufacturing'}</th><th>${de ? 'Gewicht' : 'Weight'}</th>
        <th>${de ? 'Fundort' : 'Site'}</th><th>${de ? 'Diag.' : 'Diag.'}</th>
    </tr>
    ${tableRows}
</table>

<div style="margin-top:24px;padding-top:12px;border-top:1px solid #ddd;font-size:10px;color:#aaa;">
    ${de ? 'Generiert mit' : 'Generated with'} ShardMind v${APP_VERSION} — ${de ? 'Archäologische Keramikanalyse' : 'Archaeological Ceramic Analysis'}
</div>
</body></html>`;

    const w = window.open('', '_blank');
    if (w) {
        w.document.write(inventoryHtml);
        w.document.close();
    } else {
        toast(de ? 'Popup blockiert — bitte Popups erlauben' : 'Popup blocked — please allow popups', 'error');
    }
}

// ==================================================
// DATABASE EXPORT (CSV / JSON / EXCEL)
// ==================================================
function _getExportPieces(source) {
    if (source === 'gallery') {
        if (activePieces.length === 0) {
            toast(currentLang === 'de' ? 'Galerie ist leer' : 'Gallery is empty', 'error');
            return null;
        }
        return { pieces: [...activePieces], label: 'galerie', clusters: null };
    }
    if (source === 'cloud') {
        const cloudPieces = _cloudCache || Object.values(JSON.parse(localStorage.getItem('shardmind_cloud_db') || '{}'));
        if (cloudPieces.length === 0) {
            toast(currentLang === 'de' ? 'Keine veröffentlichten Funde' : 'No published finds', 'error');
            return null;
        }
        // Normalize cloud format: map Supabase columns to piece-style fields
        const normalized = cloudPieces.map(p => {
            const meta = p.metadata || {};
            return { ...p, ...meta, id: meta.sm_id || p.id, weight: p.weight_g || meta.weight, thumbnailDataUrl: p.thumbnail_url || p.thumbnailDataUrl };
        });
        return { pieces: normalized, label: 'cloud', clusters: null };
    }
    const data = getUserData();
    const p = Object.values(data.pieces || {});
    if (p.length === 0) {
        toast(currentLang === 'de' ? 'Datenbank leer' : 'Database empty', 'error');
        return null;
    }
    return { pieces: p, label: 'datenbank', clusters: data.clusters || {} };
}

function showGalleryExportMenu(btn) {
    // Remove existing menu if any
    const existing = document.getElementById('gallery-export-menu');
    if (existing) { existing.remove(); return; }

    const menu = document.createElement('div');
    menu.id = 'gallery-export-menu';
    menu.style.cssText = 'position:absolute;top:100%;right:0;margin-top:4px;background:var(--bg-card);border:1px solid var(--border);border-radius:8px;box-shadow:0 8px 24px rgba(0,0,0,0.3);z-index:100;min-width:160px;overflow:hidden;';
    menu.innerHTML = `
        <button onclick="generateInventoryList('gallery');this.parentElement.remove();" style="display:block;width:100%;padding:8px 14px;border:none;background:none;color:var(--text-primary);font-size:12px;text-align:left;cursor:pointer;" onmouseenter="this.style.background='var(--bg-secondary)'" onmouseleave="this.style.background='none'">📋 Inventarliste</button>
        <button onclick="exportDatabaseExcel('gallery');this.parentElement.remove();" style="display:block;width:100%;padding:8px 14px;border:none;background:none;color:var(--text-primary);font-size:12px;text-align:left;cursor:pointer;" onmouseenter="this.style.background='var(--bg-secondary)'" onmouseleave="this.style.background='none'">📗 Excel Export</button>
        <button onclick="exportDatabaseCSV('gallery');this.parentElement.remove();" style="display:block;width:100%;padding:8px 14px;border:none;background:none;color:var(--text-primary);font-size:12px;text-align:left;cursor:pointer;" onmouseenter="this.style.background='var(--bg-secondary)'" onmouseleave="this.style.background='none'">📊 CSV Export</button>
        <button onclick="exportDatabaseJSON('gallery');this.parentElement.remove();" style="display:block;width:100%;padding:8px 14px;border:none;background:none;color:var(--text-primary);font-size:12px;text-align:left;cursor:pointer;" onmouseenter="this.style.background='var(--bg-secondary)'" onmouseleave="this.style.background='none'">{ } JSON Export</button>
    `;
    btn.style.position = 'relative';
    btn.appendChild(menu);
    // Close on outside click
    setTimeout(() => {
        const close = (e) => { if (!menu.contains(e.target) && e.target !== btn) { menu.remove(); document.removeEventListener('click', close); } };
        document.addEventListener('click', close);
    }, 10);
}

function exportDatabaseCSV(source) {
    const exp = _getExportPieces(source || 'db');
    if (!exp) return;
    const pieces = exp.pieces;

    const headers = ['ID','Name','Material','Material_Typ','Farbe','Munsell','Gefaessbereich','Randform','Gefaessform','Dekortyp','Verzierungstechnik','LBK_Bandtyp','Gewicht_g','Haptik','Diagnostisch','Vollstaendigkeit','Herstellung','Brandatmosphaere','Bruchstruktur','Brandhaerte','Durchmesser_cm','Wandstaerke_mm','Randstaerke_mm','Erhaltung_pct','Neigung_deg','Flaeche_px','Kruemmung','Soliditaet','Zirkularitaet','Grabung','Befund','Stratum','Fundnummer','Datum','Finder','Assoziierte_Funde','Notizen','Tonart','Magerung','Brand','Oberflaeche','Datierungsquelle','Formklassifikation','Vergleichsfunde','Literatur','Quellenangabe','Gruppe'];

    const esc = (v) => {
        const s = String(v ?? '');
        return s.includes(',') || s.includes('"') || s.includes('\n') ? '"' + s.replace(/"/g, '""') + '"' : s;
    };

    const rows = pieces.map(p => {
        const ctx = p.context || {};
        let groupName = '';
        if (exp.clusters) {
            for (const [key, cl] of Object.entries(exp.clusters)) {
                if (cl.piece_ids && cl.piece_ids.includes(p.id)) { groupName = cl.name || key; break; }
            }
        }

        return [
            p.id || '',
            p.name || '',
            p.material || '',
            p.material_type || '',
            p.color_name || '',
            p.munsell || '',
            p.vessel_part ? getPartLabel(p.vessel_part) : '',
            p.rim_form ? getRimFormLabel(p.rim_form) : '',
            p.vessel_form ? getVesselFormLabel(p.vessel_form) : '',
            p.deco_type ? getDecoLabel(p.deco_type) : '',
            p.deco_technique ? getDecoTechLabel(p.deco_technique) : '',
            p.lbk_band_type ? getLBKLabel(p.lbk_band_type) : '',
            p.weight_g || p.weight || '',
            p.haptics || '',
            isDiagnostic(p) ? 'ja' : 'nein',
            p.completeness || '',
            p.manufacturing || ctx.technique || '',
            p.firing_atmosphere || ctx.firing || '',
            p.fracture_type || '',
            p.firing_hardness || '',
            p.diameter_cm || '',
            p.wall_thickness_mm || ctx.wallthick || '',
            p.rim_thickness_mm || '',
            p.preservation_pct || '',
            p.inclination_deg || p.tilt_deg || '',
            p.area || '',
            p.curvature || '',
            p.solidity || '',
            p.circularity || '',
            ctx.site || p.excavation || '',
            ctx.befund || p.site || '',
            ctx.stratum || '',
            ctx.fundnr || '',
            ctx.date || '',
            ctx.finder || '',
            ctx.associated || '',
            ctx.notes || '',
            ctx.clay || '',
            ctx.temper || '',
            ctx.firing || '',
            ctx.surface || '',
            ctx.dating_source || p.dating_source || '',
            ctx.form_classification || p.form_classification || '',
            ctx.comparable_finds || p.comparable_finds || '',
            ctx.literature || p.literature || '',
            p.source_citation || '',
            groupName,
        ].map(esc).join(',');
    });

    const csv = headers.join(',') + '\n' + rows.join('\n');
    const blob = new Blob(['\ufeff' + csv], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = `shardmind_${exp.label}_${new Date().toISOString().slice(0,10)}.csv`;
    a.click(); URL.revokeObjectURL(url);
    toast(currentLang === 'de' ? `CSV exportiert (${pieces.length} Fragmente)!` : `CSV exported (${pieces.length} fragments)!`, 'success');
}

function exportDatabaseExcel(source) {
    const exp = _getExportPieces(source || 'db');
    if (!exp) return;
    const pieces = exp.pieces;

    const headers = ['ID','Name','Material','Materialtyp','Farbe','Munsell','Gefäßbereich','Randform','Gefäßform','Dekortyp','Verzierungstechnik','LBK-Bandtyp','Gewicht (g)','Haptik','Diagnostisch','Vollständigkeit','Herstellung','Brandatmosphäre','Bruchstruktur','Brandhärte','Durchmesser (cm)','Wandstärke (mm)','Randstärke (mm)','Erhaltung (%)','Neigung (°)','Fläche (px²)','Krümmung','Solidität','Zirkularität','Grabung/Fundort','Befund','Stratum','Fundnummer','Datum','Finder/in','Assoziierte Funde','Notizen','Tonart','Magerung','Brand','Oberfläche','Datierungsquelle','Formklassifikation','Vergleichsfunde','Literatur','Quellenangabe','Gruppe'];

    const xmlEsc = (v) => String(v ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');

    const rowsXml = pieces.map(p => {
        const ctx = p.context || {};
        let groupName = '';
        if (exp.clusters) {
            for (const [key, cl] of Object.entries(exp.clusters)) {
                if (cl.piece_ids && cl.piece_ids.includes(p.id)) { groupName = cl.name || key; break; }
            }
        }
        const vals = [
            p.id || '', p.name || '', p.material || '', p.material_type || '',
            p.color_name || '', p.munsell || '',
            p.vessel_part ? getPartLabel(p.vessel_part) : '',
            p.rim_form ? getRimFormLabel(p.rim_form) : '',
            p.vessel_form ? getVesselFormLabel(p.vessel_form) : '',
            p.deco_type ? getDecoLabel(p.deco_type) : '',
            p.deco_technique ? getDecoTechLabel(p.deco_technique) : '',
            p.lbk_band_type ? getLBKLabel(p.lbk_band_type) : '',
            p.weight_g || p.weight || '', p.haptics || '',
            isDiagnostic(p) ? 'ja' : 'nein', p.completeness || '',
            p.manufacturing || ctx.technique || '',
            p.firing_atmosphere || ctx.firing || '',
            p.fracture_type || '', p.firing_hardness || '',
            p.diameter_cm || '', p.wall_thickness_mm || ctx.wallthick || '',
            p.rim_thickness_mm || '', p.preservation_pct || '',
            p.inclination_deg || p.tilt_deg || '', p.area || '',
            p.curvature || '', p.solidity || '', p.circularity || '',
            ctx.site || p.excavation || '', ctx.befund || p.site || '',
            ctx.stratum || '', ctx.fundnr || '', ctx.date || '',
            ctx.finder || '', ctx.associated || '', ctx.notes || '',
            ctx.clay || '', ctx.temper || '', ctx.firing || '', ctx.surface || '',
            ctx.dating_source || p.dating_source || '',
            ctx.form_classification || p.form_classification || '',
            ctx.comparable_finds || p.comparable_finds || '',
            ctx.literature || p.literature || '',
            p.source_citation || '', groupName
        ];
        const cells = vals.map(v => {
            const s = String(v ?? '');
            const isNum = s !== '' && !isNaN(s) && s.trim() !== '';
            return isNum
                ? `<Cell><Data ss:Type="Number">${s}</Data></Cell>`
                : `<Cell><Data ss:Type="String">${xmlEsc(s)}</Data></Cell>`;
        }).join('');
        return `<Row>${cells}</Row>`;
    });

    const headerCells = headers.map(h =>
        `<Cell ss:StyleID="header"><Data ss:Type="String">${xmlEsc(h)}</Data></Cell>`
    ).join('');

    const xml = `<?xml version="1.0" encoding="UTF-8"?>
<?mso-application progid="Excel.Sheet"?>
<Workbook xmlns="urn:schemas-microsoft-com:office:spreadsheet"
 xmlns:ss="urn:schemas-microsoft-com:office:spreadsheet">
<Styles>
 <Style ss:ID="Default"><Font ss:FontName="Calibri" ss:Size="11"/></Style>
 <Style ss:ID="header">
  <Font ss:FontName="Calibri" ss:Size="11" ss:Bold="1" ss:Color="#FFFFFF"/>
  <Interior ss:Color="#C19A6B" ss:Pattern="Solid"/>
  <Alignment ss:Horizontal="Center"/>
 </Style>
</Styles>
<Worksheet ss:Name="ShardMind Inventar">
<Table>
${headers.map(() => '<Column ss:AutoFitWidth="1"/>').join('')}
<Row>${headerCells}</Row>
${rowsXml.join('\n')}
</Table>
</Worksheet>
</Workbook>`;

    const blob = new Blob([xml], { type: 'application/vnd.ms-excel;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = `shardmind_${exp.label}_${new Date().toISOString().slice(0,10)}.xls`;
    a.click(); URL.revokeObjectURL(url);
    toast(currentLang === 'de' ? `Excel exportiert (${pieces.length} Fragmente)!` : `Excel exported (${pieces.length} fragments)!`, 'success');
}

function exportDatabaseJSON(source) {
    const exp = _getExportPieces(source || 'db');
    if (!exp) return;
    const pieces = exp.pieces;

    // Clean export without thumbnails (too large)
    const exportData = {
        export_date: new Date().toISOString(),
        software: `ShardMind v${APP_VERSION}`,
        source: source === 'gallery' ? 'Aktuelle Galerie' : 'Gespeicherte Datenbank',
        total_pieces: pieces.length,
        context: { ...contextData },
        pieces: pieces.map(p => {
            const { thumbnailDataUrl, color_features, contour_global, imageData, ...clean } = p;
            return clean;
        }),
        clusters: exp.clusters || {},
    };

    const json = JSON.stringify(exportData, null, 2);
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = `shardmind_${exp.label}_${new Date().toISOString().slice(0,10)}.json`;
    a.click(); URL.revokeObjectURL(url);
    toast(currentLang === 'de' ? `JSON exportiert (${pieces.length} Fragmente)!` : `JSON exported (${pieces.length} fragments)!`, 'success');
}

// Database search/filter
let dbFilterState = { search: '', material: '', diag: '' };
function filterDatabase() {
    dbFilterState.search = (document.getElementById('db-search')?.value || '').toLowerCase();
    dbFilterState.material = document.getElementById('db-filter-material')?.value || '';
    dbFilterState.diag = document.getElementById('db-filter-diag')?.value || '';
    renderDatabase();
}

// Share package export (for inter-institutional sharing)
function exportSharePackage() {
    const data = getUserData();
    const pieces = Object.values(data.pieces || {});
    if (pieces.length === 0) { toast(currentLang === 'de' ? 'Datenbank leer' : 'Database empty', 'error'); return; }
    
    const pkg = {
        _shardmind_package: true,
        version: APP_VERSION,
        export_date: new Date().toISOString(),
        exported_by: currentUser || 'anonymous',
        context: { ...contextData },
        total_pieces: pieces.length,
        pieces: pieces.map(p => {
            const { color_features, contour_global, ...clean } = p;
            return clean; // Keep thumbnails for visual reference
        }),
        clusters: data.clusters || {},
        readme: 'ShardMind Fundpaket — kann in jeder ShardMind-Instanz über "Fundpaket importieren" geladen werden.',
    };
    
    const json = JSON.stringify(pkg);
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `shardmind_fundpaket_${contextData.excavation || 'export'}_${new Date().toISOString().slice(0,10)}.json`.replace(/\s+/g, '_');
    a.click(); URL.revokeObjectURL(url);
    toast(currentLang === 'de' ? '☁️ Fundpaket exportiert — kann an Kolleg:innen weitergegeben werden' : '☁️ Package exported', 'success');
}

// Import share package
function importSharePackage(file) {
    const reader = new FileReader();
    reader.onload = (e) => {
        try {
            const pkg = JSON.parse(e.target.result);
            if (!pkg._shardmind_package) {
                toast(currentLang === 'de' ? 'Keine gültige ShardMind-Datei' : 'Not a valid ShardMind file', 'error');
                return;
            }
            const data = getUserData();
            if (!data.pieces) data.pieces = {};
            if (!data.clusters) data.clusters = {};
            
            let imported = 0;
            (pkg.pieces || []).forEach(p => {
                if (!data.pieces[p.id]) {
                    data.pieces[p.id] = p;
                    imported++;
                }
            });
            Object.entries(pkg.clusters || {}).forEach(([key, cl]) => {
                if (!data.clusters[key]) data.clusters[key] = cl;
            });
            
            saveUserData(data);
            renderDatabase();
            toast(`${imported} Fragmente importiert (${pkg.exported_by || '?'}, ${pkg.export_date?.slice(0,10) || '?'})`, 'success');
        } catch (err) {
            toast('Import-Fehler: ' + err.message, 'error');
        }
    };
    reader.readAsText(file);
}

// ==================================================
// INVENTARLISTE (Inventory List Generation)
// ==================================================
let _inventoryPieces = []; // cached for PDF/CSV export

function _getInventoryPieces() {
    const source = document.getElementById('inv-source')?.value || 'gallery';
    if (source === 'db') {
        const data = getUserData();
        return Object.values(data.pieces || {});
    } else if (source === 'cloud') {
        const cloudPieces = _cloudCache || Object.values(JSON.parse(localStorage.getItem('shardmind_cloud_db') || '{}'));
        // Normalize cloud format
        return cloudPieces.map(p => {
            const meta = p.metadata || {};
            return { ...p, ...meta, id: meta.sm_id || p.id, weight_g: p.weight_g || meta.weight_g || meta.weight };
        });
    }
    return [...activePieces];
}

function generateInventory() {
    const pieces = _getInventoryPieces();
    if (pieces.length === 0) {
        const source = document.getElementById('inv-source')?.value || 'gallery';
        const msg = source === 'gallery' ? 'Galerie ist leer — zuerst Fotos hochladen'
            : source === 'db' ? 'Private Datenbank ist leer — zuerst Fragmente speichern'
            : 'Keine veröffentlichten Funde vorhanden';
        toast(msg, 'error');
        return;
    }
    _inventoryPieces = pieces;

    const container = document.getElementById('inventory-content');
    const actions = document.getElementById('inventory-actions');
    const befund = document.getElementById('inv-befund')?.value || '';
    const schicht = document.getElementById('inv-schicht')?.value || '';
    const fundnr = document.getElementById('inv-fundnr')?.value || '';

    // Count by vessel part
    const partCounts = {};
    const matCounts = {};
    const typeCounts = {};
    const decoCounts = {};
    let totalWeight = 0;
    let diagCount = 0;

    pieces.forEach(p => {
        // Part
        const part = p.vessel_part || 'unbestimmt';
        const partLabel = p.vessel_part ? getPartLabel(p.vessel_part) : (currentLang === 'de' ? 'Wandscherbe (unbest.)' : 'Body sherd (undet.)');
        if (!partCounts[part]) partCounts[part] = { label: partLabel, count: 0, weight: 0 };
        partCounts[part].count++;
        if (p.weight_g) partCounts[part].weight += p.weight_g;
        
        // Material
        const mat = p.material || '?';
        matCounts[mat] = (matCounts[mat] || 0) + 1;
        
        // Culture/type from classification
        if (p._culture_key) {
            const c = CULTURE_DB[p._culture_key];
            const name = c ? (currentLang === 'de' ? c.name_de : c.name_en) : p._culture_key;
            typeCounts[name] = (typeCounts[name] || 0) + 1;
        }
        
        // Decoration
        if (p.deco_type && p.deco_type !== '' && p.deco_type !== 'keine') {
            const dl = getDecoLabel(p.deco_type);
            decoCounts[dl] = (decoCounts[dl] || 0) + 1;
        }
        
        if (p.weight_g) totalWeight += p.weight_g;
        if (isDiagnostic(p)) diagCount++;
    });
    
    const lang = currentLang;
    let html = '';
    
    // Header info
    if (befund || schicht || fundnr) {
        html += `<div style="background:var(--bg-secondary);border-radius:var(--radius);padding:12px 16px;margin-bottom:16px;border-left:4px solid var(--accent);">
            <div style="font-size:11px;color:var(--text-muted);font-weight:600;letter-spacing:0.5px;text-transform:uppercase;margin-bottom:4px;">📦 Fundbeutel</div>
            <div style="font-size:14px;color:var(--text-primary);">
                ${befund ? `<strong>Befund:</strong> ${befund} · ` : ''}
                ${schicht ? `<strong>Schicht:</strong> ${schicht} · ` : ''}
                ${fundnr ? `<strong>Fundnr.:</strong> ${fundnr}` : ''}
            </div>
        </div>`;
    }
    
    // Summary bar
    html += `<div style="display:flex;gap:20px;flex-wrap:wrap;margin-bottom:20px;padding:14px;background:var(--bg-card);border:1px solid var(--border);border-radius:var(--radius-lg);">
        <div style="text-align:center;"><div style="font-size:28px;font-weight:800;color:var(--accent);">${pieces.length}</div><div style="font-size:10px;color:var(--text-muted);">Gesamt</div></div>
        <div style="text-align:center;"><div style="font-size:28px;font-weight:800;color:var(--accent);">${diagCount}</div><div style="font-size:10px;color:var(--text-muted);">Diagnostisch</div></div>
        <div style="text-align:center;"><div style="font-size:28px;font-weight:800;color:var(--text-muted);">${pieces.length - diagCount}</div><div style="font-size:10px;color:var(--text-muted);">Wandscherben</div></div>
        ${totalWeight > 0 ? `<div style="text-align:center;"><div style="font-size:28px;font-weight:800;color:var(--accent);">${totalWeight.toFixed(0)}g</div><div style="font-size:10px;color:var(--text-muted);">Gesamtgewicht</div></div>` : ''}
    </div>`;
    
    // Table: Count by vessel part
    html += `<h4 style="font-size:14px;margin-bottom:8px;">🏺 Nach Gefäßbereich</h4>`;
    html += `<table style="width:100%;border-collapse:collapse;margin-bottom:20px;font-size:13px;">
        <thead><tr style="background:var(--bg-secondary);text-align:left;">
            <th style="padding:8px 12px;border-bottom:2px solid var(--border);">Bereich</th>
            <th style="padding:8px 12px;border-bottom:2px solid var(--border);text-align:right;">Anzahl</th>
            <th style="padding:8px 12px;border-bottom:2px solid var(--border);text-align:right;">%</th>
            ${totalWeight > 0 ? `<th style="padding:8px 12px;border-bottom:2px solid var(--border);text-align:right;">Gewicht (g)</th>` : ''}
        </tr></thead><tbody>`;
    Object.entries(partCounts).sort((a,b) => b[1].count - a[1].count).forEach(([key, val]) => {
        const pct = (val.count / pieces.length * 100).toFixed(1);
        html += `<tr style="border-bottom:1px solid var(--border);">
            <td style="padding:6px 12px;">${val.label}</td>
            <td style="padding:6px 12px;text-align:right;font-weight:600;">${val.count}</td>
            <td style="padding:6px 12px;text-align:right;color:var(--text-muted);">${pct}%</td>
            ${totalWeight > 0 ? `<td style="padding:6px 12px;text-align:right;">${val.weight > 0 ? val.weight.toFixed(1) : '-'}</td>` : ''}
        </tr>`;
    });
    html += `</tbody></table>`;
    
    // Table: Count by material
    html += `<h4 style="font-size:14px;margin-bottom:8px;">🧱 Nach Material</h4>`;
    html += `<table style="width:100%;border-collapse:collapse;margin-bottom:20px;font-size:13px;">
        <thead><tr style="background:var(--bg-secondary);text-align:left;">
            <th style="padding:8px 12px;border-bottom:2px solid var(--border);">Material</th>
            <th style="padding:8px 12px;border-bottom:2px solid var(--border);text-align:right;">Anzahl</th>
            <th style="padding:8px 12px;border-bottom:2px solid var(--border);text-align:right;">%</th>
        </tr></thead><tbody>`;
    Object.entries(matCounts).sort((a,b) => b[1] - a[1]).forEach(([mat, count]) => {
        html += `<tr style="border-bottom:1px solid var(--border);">
            <td style="padding:6px 12px;">${mat}</td>
            <td style="padding:6px 12px;text-align:right;font-weight:600;">${count}</td>
            <td style="padding:6px 12px;text-align:right;color:var(--text-muted);">${(count/pieces.length*100).toFixed(1)}%</td>
        </tr>`;
    });
    html += `</tbody></table>`;
    
    // Table: Count by culture/type (if classified)
    if (Object.keys(typeCounts).length > 0) {
        html += `<h4 style="font-size:14px;margin-bottom:8px;">🏛️ Nach Typ / Kultur</h4>`;
        html += `<table style="width:100%;border-collapse:collapse;margin-bottom:20px;font-size:13px;">
            <thead><tr style="background:var(--bg-secondary);text-align:left;">
                <th style="padding:8px 12px;border-bottom:2px solid var(--border);">Typ</th>
                <th style="padding:8px 12px;border-bottom:2px solid var(--border);text-align:right;">Anzahl</th>
                <th style="padding:8px 12px;border-bottom:2px solid var(--border);text-align:right;">%</th>
            </tr></thead><tbody>`;
        Object.entries(typeCounts).sort((a,b) => b[1] - a[1]).forEach(([typ, count]) => {
            html += `<tr style="border-bottom:1px solid var(--border);">
                <td style="padding:6px 12px;">${typ}</td>
                <td style="padding:6px 12px;text-align:right;font-weight:600;">${count}</td>
                <td style="padding:6px 12px;text-align:right;color:var(--text-muted);">${(count/pieces.length*100).toFixed(1)}%</td>
            </tr>`;
        });
        html += `</tbody></table>`;
    }
    
    // Decoration summary
    if (Object.keys(decoCounts).length > 0) {
        html += `<h4 style="font-size:14px;margin-bottom:8px;">🎨 Dekorarten</h4>`;
        html += `<div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:20px;">`;
        Object.entries(decoCounts).sort((a,b) => b[1] - a[1]).forEach(([deco, count]) => {
            html += `<span style="padding:4px 12px;border-radius:12px;background:var(--bg-secondary);border:1px solid var(--border);font-size:12px;">${deco}: <strong>${count}</strong></span>`;
        });
        html += `</div>`;
    }
    
    // Morphometric statistics (if any measurements present)
    const morphFields = [
        { key: 'diameter_cm', label_de: 'Durchmesser (cm)', label_en: 'Diameter (cm)' },
        { key: 'wall_thickness_mm', label_de: 'Wandstärke (mm)', label_en: 'Wall thickness (mm)' },
        { key: 'rim_thickness_mm', label_de: 'Randstärke (mm)', label_en: 'Rim thickness (mm)' },
        { key: 'weight_g', label_de: 'Gewicht (g)', label_en: 'Weight (g)' },
        { key: 'preservation_pct', label_de: 'Erhaltung (%)', label_en: 'Preservation (%)' },
        { key: 'inclination_deg', label_de: 'Wandneigung (°)', label_en: 'Wall inclination (°)' },
    ];
    
    const morphRows = morphFields.map(f => {
        const vals = pieces.map(p => p[f.key]).filter(v => v && !isNaN(v));
        if (vals.length < 2) return null;
        const stats = calcStats(vals);
        return { ...f, stats };
    }).filter(Boolean);
    
    if (morphRows.length > 0) {
        html += `<h4 style="font-size:14px;margin:20px 0 8px;">📏 Morphometrische Statistik</h4>`;
        html += `<p style="font-size:11px;color:var(--text-muted);margin-bottom:8px;">Variationskoeffizient (CV): Maß für Standardisierung — niedrig (&lt;10%) = hohe Standardisierung, hoch (&gt;25%) = geringe Standardisierung</p>`;
        html += `<table style="width:100%;border-collapse:collapse;font-size:12px;margin-bottom:20px;">
            <tr style="background:var(--bg-secondary);font-weight:600;">
                <td style="padding:6px 8px;">Merkmal</td>
                <td style="padding:6px 8px;text-align:center;">n</td>
                <td style="padding:6px 8px;text-align:center;">Mittel</td>
                <td style="padding:6px 8px;text-align:center;">SD</td>
                <td style="padding:6px 8px;text-align:center;">CV (%)</td>
                <td style="padding:6px 8px;text-align:center;">Min</td>
                <td style="padding:6px 8px;text-align:center;">Max</td>
            </tr>`;
        morphRows.forEach(r => {
            const cvColor = parseFloat(r.stats.cv) < 10 ? 'var(--success)' : parseFloat(r.stats.cv) > 25 ? 'var(--warning)' : 'var(--text-primary)';
            html += `<tr style="border-bottom:1px solid var(--border);">
                <td style="padding:5px 8px;">${currentLang === 'de' ? r.label_de : r.label_en}</td>
                <td style="padding:5px 8px;text-align:center;">${r.stats.n}</td>
                <td style="padding:5px 8px;text-align:center;">${r.stats.mean}</td>
                <td style="padding:5px 8px;text-align:center;">${r.stats.sd}</td>
                <td style="padding:5px 8px;text-align:center;font-weight:700;color:${cvColor};">${r.stats.cv}%</td>
                <td style="padding:5px 8px;text-align:center;">${r.stats.min}</td>
                <td style="padding:5px 8px;text-align:center;">${r.stats.max}</td>
            </tr>`;
        });
        html += `</table>`;
    }
    
    container.innerHTML = html;
    
    // Show action buttons
    actions.style.display = 'flex';
    actions.innerHTML = `
        <button class="btn btn-primary" onclick="exportInventoryPDF()">📄 Inventarliste als PDF</button>
        <button class="btn btn-secondary" onclick="exportInventoryCSV()">📊 Inventarliste als CSV</button>
    `;
}

function exportInventoryPDF() {
    if (!checkLib('jsPDF')) return;
    const { jsPDF } = window.jspdf;
    const doc = new jsPDF('p', 'mm', 'a4');
    const marginL = 18, marginR = 18, pageW = 210, contentW = pageW - marginL - marginR;
    let y = 20;
    
    const befund = document.getElementById('inv-befund')?.value || '';
    const schicht = document.getElementById('inv-schicht')?.value || '';
    const fundnr = document.getElementById('inv-fundnr')?.value || '';
    
    // Title
    doc.setFontSize(16);
    doc.setFont('helvetica', 'bold');
    doc.text('Inventarliste / Fundaufnahme', marginL, y);
    y += 7;
    doc.setFontSize(9);
    doc.setFont('helvetica', 'normal');
    doc.setTextColor(100, 100, 100);
    const pieces = _inventoryPieces.length > 0 ? _inventoryPieces : activePieces;
    doc.text(`ShardMind v${APP_VERSION} | ${new Date().toLocaleDateString('de-DE')} | ${pieces.length} Objekte`, marginL, y);
    y += 6;
    
    // Context
    if (befund || schicht || fundnr) {
        doc.setTextColor(30, 30, 30);
        doc.setFontSize(10);
        doc.setFont('helvetica', 'bold');
        if (befund) { doc.text(`Befund: ${befund}`, marginL, y); y += 4.5; }
        if (schicht) { doc.text(`Schicht: ${schicht}`, marginL, y); y += 4.5; }
        if (fundnr) { doc.text(`Fundnr.: ${fundnr}`, marginL, y); y += 4.5; }
        y += 3;
    }
    
    // Summary
    doc.setDrawColor(200); doc.line(marginL, y, pageW - marginR, y); y += 5;
    doc.setFontSize(11); doc.setFont('helvetica', 'bold');
    doc.text('Zusammenfassung', marginL, y); y += 5;
    
    const diagCount = pieces.filter(p => isDiagnostic(p)).length;
    const totalWeight = pieces.reduce((sum, p) => sum + (p.weight_g || 0), 0);
    doc.setFontSize(9); doc.setFont('helvetica', 'normal');
    doc.text(`Gesamtanzahl: ${pieces.length} | Diagnostisch: ${diagCount} | Wandscherben: ${pieces.length - diagCount}${totalWeight > 0 ? ` | Gesamtgewicht: ${totalWeight.toFixed(0)}g` : ''}`, marginL, y);
    y += 8;
    
    // Piece table
    doc.setFontSize(8); doc.setFont('helvetica', 'bold');
    doc.setFillColor(240, 240, 240);
    doc.rect(marginL, y - 3, contentW, 5, 'F');
    const cols = [marginL, marginL + 26, marginL + 52, marginL + 82, marginL + 108, marginL + 134, marginL + 155];
    doc.text('Nr.', cols[0], y);
    doc.text('ID', cols[1], y);
    doc.text('Material', cols[2], y);
    doc.text('Farbe', cols[3], y);
    doc.text('Bereich', cols[4], y);
    doc.text('Dekor', cols[5], y);
    doc.text('Gew.(g)', cols[6], y);
    y += 5;
    
    doc.setFont('helvetica', 'normal'); doc.setFontSize(7.5);
    pieces.forEach((p, idx) => {
        if (y > 275) { doc.addPage(); y = 20; }
        if (idx % 2 === 0) { doc.setFillColor(248, 248, 248); doc.rect(marginL, y - 3, contentW, 4.5, 'F'); }
        doc.setTextColor(30, 30, 30);
        doc.text(`${idx + 1}`, cols[0], y);
        doc.text((p.id || '').substring(0, 11), cols[1], y);
        doc.text((p.material || '?').substring(0, 14), cols[2], y);
        doc.text(`${(p.color_name || '?').substring(0, 8)}${p.munsell ? ' ' + p.munsell : ''}`, cols[3], y);
        doc.text(p.vessel_part ? getPartLabel(p.vessel_part).substring(0, 12) : 'Wand', cols[4], y);
        doc.text(p.deco_type && p.deco_type !== 'keine' ? getDecoLabel(p.deco_type).substring(0, 10) : '-', cols[5], y);
        doc.text(p.weight_g ? String(Number(p.weight_g).toFixed(1)) : '-', cols[6], y);
        y += 4.5;
    });
    
    doc.setFontSize(6); doc.setTextColor(130,130,130);
    doc.text(`ShardMind v${APP_VERSION} — Automatische Inventarliste — Prüfung durch Fachpersonal erforderlich`, marginL, 290);
    
    const fname = `inventarliste_${befund || fundnr || 'export'}_${new Date().toISOString().slice(0,10)}.pdf`.replace(/\s+/g, '_');
    doc.save(fname);
    toast('Inventarliste PDF exportiert!', 'success');
}

function exportInventoryCSV() {
    const befund = document.getElementById('inv-befund')?.value || '';
    const schicht = document.getElementById('inv-schicht')?.value || '';
    const fundnr = document.getElementById('inv-fundnr')?.value || '';
    
    const pieces = _inventoryPieces.length > 0 ? _inventoryPieces : activePieces;
    const headers = ['Nr','ID','Material','Farbe','Munsell','Gefaessbereich','Dekortyp','Gewicht_g','Haptik','Diagnostisch','Befund','Schicht','Fundnr'];
    const rows = pieces.map((p, idx) => [
        idx + 1, p.id || '', p.material || '', p.color_name || '', p.munsell || '',
        p.vessel_part ? getPartLabel(p.vessel_part) : 'Wandscherbe',
        p.deco_type ? getDecoLabel(p.deco_type) : '-',
        p.weight_g || '', p.haptics || '',
        isDiagnostic(p) ? 'ja' : 'nein',
        befund, schicht, fundnr,
    ].join(','));
    
    const csv = headers.join(',') + '\n' + rows.join('\n');
    const blob = new Blob(['\ufeff' + csv], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = `inventarliste_${befund || 'export'}_${new Date().toISOString().slice(0,10)}.csv`;
    a.click(); URL.revokeObjectURL(url);
    toast('Inventarliste CSV exportiert!', 'success');
}

