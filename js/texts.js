// ==================================================
// CHANGELOG DATA
// ==================================================
const CHANGELOG = {
    '2.8': { date: '2025-02-23', title: 'Cloud-Datenbank, Geführter Modus, DSGVO & Accounts', features: [
        '☁️ SUPABASE CLOUD-DB: Echte Server-Datenbank (Frankfurt, EU) für gemeinsame Funde — institutionsübergreifend sichtbar',
        '👤 CLOUD-ACCOUNTS: Registrierung mit Benutzername + E-Mail über Supabase Auth — geräteübergreifend',
        '🧭 GEFÜHRTE ANALYSE: 5-Schritte-Wizard auf der Startseite für Einsteiger (Upload → Analyse → Prüfen → Kontext → Speichern)',
        '🗑️ GALERIE-LÖSCHFUNKTION: Einzelne Fragmente direkt in der Galerie entfernen',
        '☁️ VERÖFFENTLICHEN: Einzelne Fragmente oder ganze Sammlungen in die Cloud-DB publizieren',
        '🔍 CLOUD-SUCHE: Veröffentlichte Funde nach ID, Material, Grabung, Nutzer durchsuchbar',
        '📥 CLOUD IMPORT/EXPORT: JSON-Dateien zwischen Geräten austauschen',
        '🏢 BETREIBER-INFO: Transparente Angaben zu Betreiber, Hosting und Datenverarbeitung im Über-Tab',
    ], fixes: [
        '📜 DSGVO: Vollständig überarbeitete Datenschutzerklärung mit Supabase, GitHub Pages, Datenstandort Frankfurt',
        '🔐 LOGIN: Anmeldung per Benutzername statt E-Mail — einfacher für Kolleg:innen',
    ] },
    '2.7': { date: '2025-02-19', title: 'Gefäßformen, Herstellungsmerkmale, Crash-Schutz & Schauhütte-Feedback', features: [
        '🏺 GEFÄSSFORMEN: 16 Typen (Kumpf, Topf, Schüssel, Schale, Becher, Flasche, Terrine, Amphore, Krug, Teller etc.)',
        '🔥 BRANDATMOSPHÄRE: Oxidierend, Reduzierend, Wechselnd, Sekundär gebrannt',
        '🪨 BRUCHSTRUKTUR: Glatt/Dicht, Körnig/Sandig, Porös, Feingeschichtet, Grob',
        '💎 BRANDHÄRTE: Weich (Fingernagel), Mittel (Messer), Hart (klingend), Gesintert',
        '🔄 NACHGEDREHT: Herstellungstechnik um „Nachgedreht" erweitert (handgeformt + Drehscheibe)',
        '⚠️ KULTURZUWEISUNG: Disclaimer verstärkt — Kulturzuweisung ist Expertensache, ShardMind liefert nur Hypothesen',
        '💰 ERSCHWINGLICH: Kostenfreiheit und Null-Infrastruktur als bewusste Design-Entscheidung dokumentiert',
        '📊 CSV: Erweitert um Gefäßform, Brandatmosphäre, Bruchstruktur, Brandhärte',
    ], fixes: [
        '🛡️ CRASH-SCHUTZ: Große Bilder werden automatisch auf max. 2000px skaliert (verhindert WASM-Speicherüberlauf)',
        '📏 MASSSTAB-FILTER: Maßstäbe/Lineale werden automatisch erkannt und herausgefiltert (Seitenverhältnis + Schwarz-Weiß-Muster)',
        '🖼️ THUMBNAIL-LIMIT: Fragment-Vorschaubilder auf max. 400px begrenzt (spart Speicher)',
        '⏱️ TIMEOUT: 120s Timeout pro Bild — bei Überschreitung wird Fehlermeldung statt Crash angezeigt',
        '💬 FEHLERMELDUNGEN: Detaillierte Hinweise bei 0 erkannten Fragmenten (Kontrast, Mindestgröße, Modus)',
        '📋 KONTEXT OPTIONAL: Hinweis unter Analyse-Button, dass Kontextdaten vor oder nach der Analyse eingegeben werden können',
        '🧠 ABSTURZSICHER: Gesamte Segmentierung in try/except — bei Fehler werden Teilresultate statt Crash zurückgegeben',
    ] },
    '2.6': { date: '2025-02-18', title: 'Gruppierung nach Motiv, Zeiteffizienz & Dittrich/Geßner-Feedback', features: [
        '🎭 GRUPPIERUNG NACH MOTIV: Gruppen-Tab mit 5 Modi — Farbcluster, Verzierungstyp, Gefäßbereich, Verzierungstechnik, Material',
        '🕰️ CHRONOLOGISCHE EINORDNUNG: Hinweis auf Verzierungsmotive und Gefäßformen als Schlüssel zur zeitlichen Einordnung',
        '⏱️ ZEITEFFIZIENZ: Analysezeit pro Fragment wird angezeigt — Aufwand/Erkenntnisgewinn transparent',
        '⚠️ INVENTAR vs. EINZELSCHERBE: Dokumentiert, dass Fundinventar-Auswertung auf Motiv- und Formrekonstruktion zielt',
    ], fixes: [] },
    '2.5': { date: '2025-02-18', title: 'Morphometrie, Statistik & Rummel-Kooperation', features: [
        '📏 MORPHOMETRIE: Durchmesser, Wandstärke, Randstärke, Erhaltung (%), Wandneigung, Herstellungstechnik als Eingabefelder pro Fragment',
        '📊 STATISTIK: Variationskoeffizient (CV), Mittelwert, Standardabweichung, Min/Max für alle morphometrischen Maße — Grundlage für Standardisierungsanalysen',
        '🔧 HERSTELLUNGSTECHNIK: Handgemacht, Scheibengedreht, Wulsttechnik, Plattentechnik, Formgefertigt',
        '↗️ RANDFORMEN: 12 Typen (gerade, eingebogen, ausgebogen, T-Rand, facettiert, mit Lippe etc.)',
        '🏛️ KOOPERATION: Kontakt mit Uni Heidelberg (M. Rummel, 4.000 phönizische 3D-Keramikfragmente, Python-Vermessungssoftware)',
        '📚 LITERATUR: Rummel (2024) "Pottery from Motion" als Referenz im Über-Tab verlinkt',
        '🗺️ ROADMAP: 3D-Modell-Import (OBJ/STL/PLY), automatisierte Orientierung, automatisierte Vermessung',
        '📊 CSV-EXPORT: Erweitert um Randform, Verzierungstechnik, LBK-Bandtyp, Morphometrie-Felder, Herstellung',
    ], fixes: [] },
    '2.4': { date: '2025-02-18', title: 'Datenbank-Suche, Fundpaket-Austausch & Randformen', features: [
        '🔍 DATENBANK-SUCHE: Volltextsuche + Filter nach Material und Diagnostik-Status in der Sammlung',
        '☁️ FUNDPAKET-AUSTAUSCH: Export/Import kompletter Sammlungen als JSON — Kolleg:innen können Fundpakete laden',
        '↗️ RANDFORMEN: 12 detaillierte Randform-Typen (gerade, eingebogen, ausgebogen, T-Rand, facettiert etc.)',
        '📐 PROFILSEKTIONEN: Gefäßbereichs-Systematik (Rand → Hals → Schulter → Bauch → Übergang → Boden)',
        '📖 PUBLIKATIONSLÜCKE: Dokumentation des Problems undokumentierter Fundbestände in Archiven',
        '☁️ CLOUD-VISION: Roadmap-Eintrag für institutionsübergreifende Datenbank mit Suchfunktion',
    ], fixes: [] },
    '2.3': { date: '2025-02-18', title: 'Verzierungsfokus, LBK-Bandtypen & Stolle-Feedback', features: [
        '〰️ LBK-BANDTYPEN: 14 Linienbandkeramik-Verzierungstypen (Einfachband, Spiralband, Notenkopf etc.) als Fokus-Kultur',
        '🔧 VERZIERUNGSTECHNIK: Spatel (ein-/mehrzinkig), Finger, Kamm, Schnur, Stempel etc. als neues Feld',
        '📐 ERHALTUNG / VOLLSTÄNDIGKEIT: 5-stufige Skala (Vollständig → Splitter) beeinflusst Konfidenz der Kulturzuweisung',
        '⚠️ FARBE HERABGESTUFT: Farbe in Kulturscoring von 25% auf 5% reduziert — Bodenlagerung verfälscht Farben',
        '📉 KRÜMMUNG HERABGESTUFT: Krümmung selten aussagekräftig — nur noch 2% statt 10% im Scoring',
        '🎨 VERZIERUNG HOCHGESTUFT: Dekortyp jetzt 30% (war 20%), Technik 15% neu — wichtigstes Kriterium',
        '📚 LBK-KATALOG-LINK: Verweis auf Bandkeramik Online (Archäologie-Stiftung) im Kulturstufe-Tab',
        '🔁 WIEDERERKENNUNG: Visueller Fingerabdruck (Perceptual Hash) für Scherben-Re-Identifikation',
        '📁 ARCHIVFORMATE: Hinweis auf langfristig lesbare Export-Standards (CSV, JSON, PDF)',
    ], fixes: [] },
    '2.2': { date: '2025-02-18', title: 'Inventarliste, Luftbild-Modus, Munsell-Farben & Fundbeutel', features: [
        '🛩️ LUFTBILD-MODUS: Scherben auf Drohnenfotos und Luftbildern erkennen — Farbanomalien-Detektion gegen Erdreich',
        '🥾 FELDBEGEHUNGS-MODUS: Oberflächenfunde auf Survey-Fotos — Farb- und Texturkontrast zum Boden',
        '📋 INVENTARLISTE: Automatische Fundaufnahme mit Zählung nach Art (Rand/Wand/Boden), Typ und Material',
        '📦 FUNDBEUTEL-MODUS: Befundnummer, Schicht, Fundnummer pro Analyse-Durchgang zuweisbar',
        '🎨 MUNSELL-FARBEN: Automatische Munsell-Notation (z.B. 10YR 5/4) zusätzlich zum deutschen Farbnamen',
        '✏️ ALLE FELDER EDITIERBAR: Name, Material, Bereich, Dekor — direkt auf der Galerie-Karte anpassbar',
        '📡 OFFLINE-INDIKATOR: Automatische Erkennung ob Internet verfügbar (Analyse läuft lokal)',
        '📊 DATENBANK-EXPORT: CSV und JSON Export für Import in eigene Grabungsdatenbanken',
        '🦴 TIERKNOCHEN: Erweiterte Knochen-Klassifikation (Becken, Schulterblatt, Metapodium, Phalanx)',
        '🔍 DIAGNOSTIK: Fragmente als diagnostisch (Rand/Boden/Dekor) vs. Wandscherbe klassifiziert',
        '⚖️ GEWICHT + HAPTIK: Manuelle Eingabefelder für nicht-visuelle Merkmale',
        '🏷️ INVENTARNUMMERN: Grabungskürzel + fortlaufende Nummerierung auf Etiketten und QR-Code',
    ], fixes: [] },
    '2.1': { date: '2025-02-17', title: 'Fach-Feedback: Datierung, Multi-Material, Fundkontext & Profilschnitt', features: [
        '📅 DATIERUNG: Jahrgenaue Datierungsvorschläge — verfeinert durch Dekortyp (Sub-Dating)',
        '🪟 MULTI-MATERIAL: Keramik, Glas, Stein, Metall, Knochen, Holz — Materialart pro Analyse wählbar',
        '📄 TECHNISCHER SCHNELLBERICHT: PDF-Export für Firmenarchäologie mit Fundkontext und Datierung',
        '🏺 GEFÄSSBEREICH: Rand, Hals, Schulter, Bauch, Boden, Henkel, Knubbe — pro Fragment zuweisbar',
        '🎨 DEKORATIONSARTEN: 17 spezifische Typen (Ritzlinien, Stiche, Dellen, Gurtfurchen, Kornstich, Bemalung, Kammstrich etc.)',
        '🏷️ ETIKETTEN: Inventarnummer, Grabungskürzel und fortlaufende Nummerierung auf Etiketten und QR-Code',
        '📋 FUNDKONTEXT-DOKUMENTATION: Befundtyp, Stratigraphie, geschlossener Fund, vergesellschaftete Funde',
        '🔬 MATERIALANALYSE-FELDER: Tonart, Magerung, Brenntechnik, Oberflächenbehandlung, Herstellungstechnik',
        '✏️ PROFILSCHNITT-ZEICHENTOOL: Digitale Gefäßquerschnitt-Zeichnung mit Symmetrie-Modus',
        '🔍 ÄHNLICHKEITSVERGLEICH: Aktuelle Fragmente mit Datenbankeinträgen vergleichen',
        '💾 DATENBANK: Reichere Kartenansicht mit Tags, Statistiken und Löschfunktion',
        '💡 LABOR-HINWEIS: Empfehlung für gereinigte/getrocknete Fragmente bei Segmentierung',
    ], fixes: [
        'Farbklassifikation: Histogram-basiert statt Median-basiert — Blau/Grün-Verwechslung behoben',
        'Verzierung: Einfarbig-blaue Fragmente werden nicht mehr als „hat Verzierung" klassifiziert',
        '2D-Rekonstruktion: Multi-Channel-Maskierung behebt weiße Rechtecke',
        '3D-Textur: Normal-Flip entfernt, DoubleSide-Material — Fragmente auf richtiger Seite',
        'PyScript-Ladescreen: Nicht-blockierend mit Timeout, Retry-Button und Statusanzeige'
    ] },
    '2.0': { date: '2025-02-07', title: 'Verzierungsanalyse, Kulturstufen & 3D-Rekonstruktion', features: [
        '🔮 3D-REKONSTRUKTION: Interaktives 3D-Tellermodell mit Three.js WebGL-Rendering',
        '🍽️ GEFÄSSTYPEN: Flachteller, Suppenteller, Schüssel, Tasse — parametrisch anpassbar',
        '📐 PROFILGENERATOR: Tiefe, Randwinkel, Standfuß, Wandstärke einstellbar',
        '🎬 MONTAGE-ANIMATION: Fragmente werden animiert auf den Teller projiziert',
        '🖱️ INTERAKTIVE 3D-ANSICHT: Drehen, Zoomen, Schwenken mit Maus und Touch',
        '🎨 VERZIERUNG → STRICHZEICHNUNG: Automatische Extraktion von Dekoren als maßstäbliche Linienzeichnung',
        '🏛️ KULTURSTUFEN-KLASSIFIKATION: Automatische Einordnung in archäologische Epochen',
        '📚 KERAMIK-WISSENSBASIS: Neolithikum bis Neuzeit mit Bestimmungsmerkmalen',
        '✏️ SVG-EXPORT: Vektorgrafik-Export der Strichzeichnungen',
        '🔍 ÜBERLAGERUNGS-ANSICHT: Original und Zeichnung überlagert',
    ], fixes: ['Verbesserte Verzierungserkennung', 'Kulturperioden-spezifische Farbanalyse', 'UV-Mapping für korrekte Texturprojektion'] },
    '1.9': { date: '2025-01-23', title: 'Datenschutz & Cookie-Consent', features: [
        '🍪 COOKIE-BANNER mit Zustimmungs-Dialog', '📜 DATENSCHUTZERKLÄRUNG (DSGVO-konform)',
        '🔒 Cookie-Einstellungen jederzeit änderbar', '📄 VERBESSERTE PDF-ETIKETTEN',
        '🌍 Datenschutz in DE und EN'
    ], fixes: ['PDF-Layout komplett überarbeitet', 'Bessere Lesbarkeit der Etiketten'] },
    '1.8': { date: '2025-01-23', title: 'Verbesserte Fragment-Trennung', features: [
        '🔪 WATERSHED-ALGORITHMUS für Schatten-Trennung', '🔍 Bessere Erkennung von zusammenhängenden Fragmenten',
        '📐 Konvexitäts-Defekte zur Fragment-Trennung', '🎯 Verbesserte Morphologie-Operationen',
        '📋 NEUER CHANGELOG-TAB', '🛠️ Einstellbare Trennungs-Empfindlichkeit'
    ], fixes: ['Fragmente die durch Schatten verbunden waren werden jetzt getrennt'] },
    '1.7': { date: '2025-01-21', title: 'Kreis-Fitting Rekonstruktion', features: [
        '🎯 KOMPLETT NEUER REKONSTRUKTIONS-ALGORITHMUS', '📊 Kreis-Fitting aus blauem Dekorband',
        '🔬 Muster-Analyse mit pattern_direction Erkennung', '📚 Vollständige Algorithmus-Dokumentation'
    ], fixes: ['Funktioniert auch bei Schatten-Verbindungen'] },
    '1.5': { date: '2025-01-21', title: 'Echte Kantenpassung', features: [
        '🧩 KOMPLETT NEUE REKONSTRUKTION mit echter Kantenpassung', '📐 Kontur-basierte Kantenanalyse',
        '📄 PDF-Layout überarbeitet (3x4 Raster auf A4)'
    ], fixes: ['Iteratives Zusammensetzen der Fragmente'] },
    '1.4': { date: '2025-01-21', title: 'Gemini & Accounts', features: [
        '🤖 Gemini API Integration', '💾 Dauerhafte Account-Speicherung',
        '🌍 Verbesserte Übersetzungen', '🏷️ Eigene Etiketten'
    ], fixes: ['Android Bild-Bug behoben'] },
    '1.3': { date: '2025-01-21', title: 'Start-Tab & QR-Codes', features: [
        '🏠 Start-Tab mit Demo-Bildern', '🏷️ PDF-Etiketten mit QR-Codes', '📊 Verbessertes Clustering'
    ], fixes: [] },
    '1.2': { date: '2025-01-16', title: 'Login & Clustering', features: [
        '🔐 Login-System', '🧩 Kanten-basiertes Clustering', '📖 Hilfe-Tab', '🌍 Zweisprachig'
    ], fixes: [] },
    '1.1': { date: '2025-01-15', title: 'Erste Rekonstruktion', features: [
        '🧩 Erste Rekonstruktions-Funktion', '📦 Gruppierung nach Farbe/Material'
    ], fixes: [] },
    '1.0': { date: '2025-01-14', title: 'Erste Version', features: [
        '🏺 Erste Version', '🔬 Grundlegende Segmentierung', '🎨 Farbanalyse'
    ], fixes: [] },
};

// ==================================================
// PRIVACY POLICIES
// ==================================================
const PRIVACY_DE = `<h2>Datenschutzerklärung</h2><p><strong>Stand: Februar 2025</strong></p>
<h3>1. Verantwortlicher</h3>
<p>ShardMind ist ein Schülerprojekt des Teams <strong>MPG Robotics</strong> am Max-Planck-Gymnasium München, 
entwickelt im Rahmen der FIRST LEGO League Challenge 2024/25. 
Kontakt: über die GitHub-Seite des Projekts (<a href="https://github.com/LetzTiz/ShardMind" target="_blank" style="color:var(--accent);">github.com/LetzTiz/ShardMind</a>).</p>

<h3>2. Hosting & Datenverarbeitung</h3>
<p><strong>Website:</strong> Gehostet auf GitHub Pages (GitHub Inc., USA). Es werden keine serverseitigen Logs durch uns erhoben.<br>
<strong>Cloud-Datenbank & Accounts:</strong> Bereitgestellt durch <a href="https://supabase.com" target="_blank" style="color:var(--accent);">Supabase</a> (Supabase Inc.). 
Die Datenbank befindet sich in <strong>Frankfurt am Main, Deutschland (EU)</strong>. 
Supabase verarbeitet Daten gemäß der DSGVO und ist SOC2 Type II zertifiziert.</p>

<h3>3. Welche Daten wir erheben</h3>
<h4>3.1 Account-Daten (Supabase Auth)</h4>
<p>E-Mail-Adresse, Benutzername (Anzeigename), Passwort (verschlüsselt gespeichert von Supabase, für uns nicht einsehbar). Registrierung ist freiwillig.</p>
<h4>3.2 Analysedaten</h4>
<p>Hochgeladene Bilder werden <strong>ausschließlich lokal im Browser</strong> verarbeitet (via WebAssembly/PyScript). 
Bilder werden zu keinem Zeitpunkt an einen Server übertragen.</p>
<h4>3.3 Cloud-Datenbank</h4>
<p>Wenn du Fragmente in die Cloud-DB veröffentlichst, werden Metadaten (Material, Farbe, Maße, Fundort, Benutzername) 
und ein Vorschaubild (Thumbnail) in der Supabase-Datenbank gespeichert. 
Diese Daten sind <strong>für alle Nutzer:innen sichtbar</strong> — veröffentliche nur Daten, die du teilen möchtest.</p>
<h4>3.4 Lokale Daten</h4>
<p>Einstellungen, Offline-Daten und die lokale Datenbank werden im localStorage deines Browsers gespeichert. 
Diese Daten verlassen dein Gerät nicht.</p>
<h4>3.5 Cookies</h4>
<p>Notwendige Cookies für Session-Management. Keine Tracking- oder Werbe-Cookies.</p>

<h3>4. Zweck der Verarbeitung</h3>
<p>Bereitstellung der App-Funktionalität, Benutzeranmeldung, gemeinsame Forschungsdatenbank. 
Keine Verwendung zu Werbezwecken oder Profilbildung.</p>

<h3>5. Datenweitergabe</h3>
<p>Keine Weitergabe an Dritte außer den genannten Dienstleistern (GitHub Pages, Supabase). 
Keine Verkauf oder Handel mit Nutzerdaten.</p>

<h3>6. Deine Rechte (DSGVO Art. 15–21)</h3>
<p>Du hast das Recht auf: Auskunft, Berichtigung, Löschung deiner Daten, Einschränkung der Verarbeitung, 
Datenübertragbarkeit, Widerspruch. Nutze dazu die Export- und Löschfunktionen im Datenschutz-Tab 
oder kontaktiere uns über GitHub.</p>

<h3>7. Datenlöschung</h3>
<p>Du kannst deinen Account und alle zugehörigen Daten jederzeit im Datenschutz-Tab löschen. 
Cloud-DB-Einträge können einzeln entfernt werden. Lokale Daten werden durch Löschen der Browser-Daten entfernt.</p>`;

const PRIVACY_EN = `<h2>Privacy Policy</h2><p><strong>Last updated: February 2025</strong></p>
<h3>1. Data Controller</h3>
<p>ShardMind is a student project by <strong>MPG Robotics</strong> at Max-Planck-Gymnasium Munich, 
developed for the FIRST LEGO League Challenge 2024/25. 
Contact: via the project's GitHub page (<a href="https://github.com/LetzTiz/ShardMind" target="_blank" style="color:var(--accent);">github.com/LetzTiz/ShardMind</a>).</p>

<h3>2. Hosting & Data Processing</h3>
<p><strong>Website:</strong> Hosted on GitHub Pages (GitHub Inc., USA). No server-side logs are collected by us.<br>
<strong>Cloud Database & Accounts:</strong> Provided by <a href="https://supabase.com" target="_blank" style="color:var(--accent);">Supabase</a> (Supabase Inc.). 
The database is located in <strong>Frankfurt, Germany (EU)</strong>. 
Supabase processes data in accordance with GDPR and is SOC2 Type II certified.</p>

<h3>3. Data We Collect</h3>
<h4>3.1 Account Data (Supabase Auth)</h4>
<p>Email address, username (display name), password (encrypted by Supabase, not accessible to us). Registration is voluntary.</p>
<h4>3.2 Analysis Data</h4>
<p>Uploaded images are processed <strong>exclusively in your browser</strong> (via WebAssembly/PyScript). 
Images are never transmitted to any server.</p>
<h4>3.3 Cloud Database</h4>
<p>When you publish fragments to the Cloud DB, metadata (material, color, dimensions, find location, username) 
and a thumbnail image are stored in the Supabase database. 
This data is <strong>visible to all users</strong> — only publish data you wish to share.</p>
<h4>3.4 Local Data</h4>
<p>Settings, offline data, and the local database are stored in your browser's localStorage and never leave your device.</p>
<h4>3.5 Cookies</h4>
<p>Essential cookies for session management only. No tracking or advertising cookies.</p>

<h3>4. Purpose</h3>
<p>App functionality, user authentication, shared research database. No advertising or profiling.</p>

<h3>5. Data Sharing</h3>
<p>No sharing with third parties beyond the named service providers (GitHub Pages, Supabase). No sale or trade of user data.</p>

<h3>6. Your Rights (GDPR Art. 15–21)</h3>
<p>You have the right to: access, rectification, erasure, restriction of processing, data portability, and objection. 
Use the export and delete functions in the Privacy tab or contact us via GitHub.</p>

<h3>7. Data Deletion</h3>
<p>You can delete your account and all associated data at any time in the Privacy tab. 
Cloud DB entries can be removed individually. Local data is removed by clearing browser data.</p>`;

const HELP_DE = `<h2>Schnellstart</h2>
<ul><li><strong>Demo testen</strong>: Testbild im Start-Tab herunterladen</li>
<li><strong>Hochladen</strong>: Bild in den Upload-Bereich ziehen</li>
<li><strong>Analysieren</strong>: "🔬 Analysieren" klicken</li>
<li><strong>Rekonstruieren</strong>: Gruppe wählen → "🧩 Zusammensetzen"</li></ul>
<h2>Tipps</h2><ul><li><strong>Heller Hintergrund</strong> funktioniert am besten</li>
<li><strong>Nicht überlappen</strong> lassen</li>
<li><strong>Gute Beleuchtung</strong> ohne Schatten</li>
<li>Bei Problemen: Erkennungsmodus ändern</li></ul>
<h2>🔮 3D-Rekonstruktion</h2>
<p>Im Rekonstruktions-Tab wechseln Sie zwischen <strong>2D</strong> und <strong>3D-Ansicht</strong>:</p>
<ul><li><strong>Gefäßtypen</strong>: Flachteller, Suppenteller, Schüssel, Tasse</li>
<li><strong>Parameter</strong>: Tiefe, Randwinkel, Standfuß und Wandstärke anpassbar</li>
<li><strong>Interaktiv</strong>: Drehen (Maus ziehen), Zoomen (Scrollen), Verschieben (Rechtsklick)</li>
<li><strong>Montage-Animation</strong>: Fragmente werden animiert auf den Teller projiziert</li>
<li><strong>Optionen</strong>: Drahtgitter, Fragmentgrenzen, Auto-Rotation, Unterseite</li>
<li><strong>Export</strong>: Screenshot als PNG speichern</li></ul>
<p><strong>So funktioniert es:</strong> Die Software nutzt das Circle-Fitting der Dekorbänder, um den Tellerradius zu bestimmen. Daraus wird ein parametrisches 3D-Modell erzeugt (Rotationskörper). Die Fragmentfotos werden als Textur auf die Oberfläche projiziert. Fehlende Bereiche zeigen die "Tonfarbe" des Gefäßkörpers.</p>
<h2>🎨 Verzierungsanalyse</h2>
<p>Im Tab "🎨 Verzierung" können Sie Fragmente mit Dekor auswählen und automatisch eine <strong>maßstäbliche Strichzeichnung</strong> extrahieren lassen.</p>
<ul><li><strong>Verzierungstypen</strong>: Figürlich, Ornamental, Banddekor, Bemalt, Ritzdekor, Stempel/Relief</li>
<li><strong>Parameter</strong>: Linienstärke, Detailgrad und Kantenerkennung anpassbar</li>
<li><strong>Überlagerung</strong>: Original und Zeichnung überlagert mit Transparenzregler</li>
<li><strong>Export</strong>: PNG (Strichzeichnung), PNG (Überlagerung), SVG (Vektorgrafik)</li></ul>
<h2>🏛️ Kulturstufen-Klassifikation</h2>
<p>Im Tab "🏛️ Kulturstufe" analysiert ShardMind Material, Farbe, Form und Verzierung und schlägt eine archäologische Einordnung vor:</p>
<ul><li><strong>Neolithikum</strong>: Grobe Magerung, Ritzdekor, Kugeltöpfe</li>
<li><strong>Bronzezeit</strong>: Rillen, Buckel, verbesserte Brandführung</li>
<li><strong>Eisenzeit</strong>: Graphittonware, Drehscheibe, Kammstrich</li>
<li><strong>Römisch</strong>: Terra Sigillata, dünne Wandung, Reliefdekor</li>
<li><strong>Mittelalter</strong>: Steinzeug, Glasur, Wellenbänder</li>
<li><strong>Neuzeit</strong>: Porzellan, Transfer-Druck, industrielle Fertigung</li></ul>
<p><strong>Hinweis:</strong> Die automatische Klassifikation dient als Orientierungshilfe. Die endgültige Bestimmung erfordert archäologische Fachkenntnisse unter Berücksichtigung des Fundkontextes.</p>
<h2>Rekonstruktion</h2><p>Analysiert Fragmentkanten, findet passende Abschnitte, berechnet Rotation und setzt schrittweise zusammen.</p>
<h2>Etiketten</h2><p>PDF mit QR-Codes, eigene Etiketten, QR-Codes verlinken zur App.</p>
<h2>Datenschutz</h2><p>Datenschutzerklärung, Cookie-Einstellungen, Account und Daten löschen.</p>`;

const HELP_EN = `<h2>Quick Start</h2>
<ul><li><strong>Try Demo</strong>: Download test image in Start tab</li>
<li><strong>Upload</strong>: Drag image to upload area</li>
<li><strong>Analyze</strong>: Click "🔬 Analyze"</li>
<li><strong>Reconstruct</strong>: Select group → "🧩 Reconstruct"</li></ul>
<h2>Tips</h2><ul><li><strong>Light background</strong> works best</li>
<li><strong>Don't overlap</strong> fragments</li>
<li><strong>Good lighting</strong> without shadows</li>
<li>If problems: Change detection mode</li></ul>
<h2>🔮 3D Reconstruction</h2>
<p>In the Reconstruction tab, switch between <strong>2D</strong> and <strong>3D view</strong>:</p>
<ul><li><strong>Vessel types</strong>: Flat plate, soup plate, bowl, cup</li>
<li><strong>Parameters</strong>: Depth, rim angle, foot, wall thickness adjustable</li>
<li><strong>Interactive</strong>: Rotate (drag), zoom (scroll), pan (right-click)</li>
<li><strong>Assembly animation</strong>: Fragments animated onto the plate</li>
<li><strong>Options</strong>: Wireframe, fragment boundaries, auto-rotation, underside</li>
<li><strong>Export</strong>: Save screenshot as PNG</li></ul>
<p><strong>How it works:</strong> The software uses circle fitting from decoration bands to determine plate radius. A parametric 3D model (surface of revolution) is generated. Fragment photos are projected as texture onto the surface. Missing areas show the clay body color.</p>
<h2>🎨 Decoration Analysis</h2>
<p>In the "🎨 Decoration" tab, select decorated fragments and automatically extract a <strong>scaled line drawing</strong>.</p>
<ul><li><strong>Decoration types</strong>: Figural, ornamental, band, painted, incised, stamped/relief</li>
<li><strong>Parameters</strong>: Line thickness, detail level, edge sensitivity adjustable</li>
<li><strong>Overlay</strong>: Original and drawing overlaid with transparency control</li>
<li><strong>Export</strong>: PNG (line drawing), PNG (overlay), SVG (vector)</li></ul>
<h2>🏛️ Culture Period Classification</h2>
<p>In the "🏛️ Culture" tab, ShardMind analyzes material, color, form and decoration to suggest an archaeological classification:</p>
<ul><li><strong>Neolithic</strong>: Coarse temper, incised decoration, globular pots</li>
<li><strong>Bronze Age</strong>: Grooves, bosses, improved firing</li>
<li><strong>Iron Age</strong>: Graphite ware, wheel-thrown, comb decoration</li>
<li><strong>Roman</strong>: Terra sigillata, thin walls, relief decoration</li>
<li><strong>Medieval</strong>: Stoneware, glaze, wavy bands</li>
<li><strong>Modern</strong>: Porcelain, transfer printing, industrial production</li></ul>
<p><strong>Note:</strong> Automatic classification serves as a guide. Final determination requires archaeological expertise considering the find context.</p>
<h2>Reconstruction</h2><p>Analyzes fragment edges, finds matching segments, calculates rotation and assembles step by step.</p>
<h2>Labels</h2><p>PDF with QR codes, custom labels, QR codes link to app.</p>
<h2>Privacy</h2><p>Privacy policy, cookie settings, delete account and data.</p>`;

