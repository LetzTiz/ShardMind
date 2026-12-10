// ==================================================
// CULTURE PERIOD KNOWLEDGE BASE
// ==================================================
const CULTURE_DB = {
    neolithic: {
        name_de: 'Neolithikum', name_en: 'Neolithic',
        period: 'ca. 5500–2200 v.Chr.',
        date_range: [-5500, -2200],
        icon: '🪨',
        class: 'neolithic',
        sub_dating: {
            'ritzlinien': { period_de: 'Linearbandkeramik (LBK)', date: [-5500, -4500] },
            'stiche': { period_de: 'Stichbandkeramik (SBK)', date: [-4900, -4500] },
            'kornstich': { period_de: 'Rössener Kultur', date: [-4600, -4300] },
            'dellen': { period_de: 'Michelsberger Kultur / Trichterbecherkultur', date: [-4400, -2800] },
            'leisten': { period_de: 'Schnurkeramik / Endneolithikum', date: [-2800, -2200] },
        },
        criteria: {
            wall_thickness: { de: 'Dick (8–15 mm), unregelmäßig', en: 'Thick (8–15 mm), irregular' },
            surface: { de: 'Rau, oft geglättet oder poliert', en: 'Rough, often smoothed or polished' },
            firing: { de: 'Niedrig (600–800°C), oxidierend/reduzierend gemischt', en: 'Low (600–800°C), mixed oxidizing/reducing' },
            temper: { de: 'Grob: Quarz, Feldspat, Schamotte, Pflanzenmaterial', en: 'Coarse: quartz, feldspar, grog, plant material' },
            decoration: { de: 'Ritzlinien, Einstiche, Bandkeramik, Schnureindrücke', en: 'Incised lines, punctures, Linear Pottery, cord impressions' },
            typical_forms: { de: 'Kugeltöpfe, Schüsseln, Vorratsgefäße', en: 'Globular pots, bowls, storage vessels' },
        },
        color_hints: ['Braun', 'Schwarz', 'Grau', 'Orange'],
        material_hints: ['Keramik'],
        decoration_hints: ['incised', 'stamped'],
        deco_type_hints: ['ritzlinien', 'stiche', 'kornstich', 'dellen', 'leisten'],
        deco_tech_hints: ['spatel_einzinkig', 'spatel_mehrzinkig', 'finger', 'schnur', 'ritzung'],
    },
    'bronze-age': {
        name_de: 'Bronzezeit', name_en: 'Bronze Age',
        period: 'ca. 2200–800 v.Chr.',
        date_range: [-2200, -800],
        icon: '⚔️',
        class: 'bronze-age',
        sub_dating: {
            'ritzlinien': { period_de: 'Frühe Bronzezeit (Aunjetitz)', date: [-2200, -1600] },
            'gurtfurchen': { period_de: 'Mittlere Bronzezeit (Hügelgräberkultur)', date: [-1600, -1300] },
            'dellen': { period_de: 'Urnenfelderkultur', date: [-1300, -800] },
            'leisten': { period_de: 'Späte Bronzezeit', date: [-1200, -800] },
        },
        criteria: {
            wall_thickness: { de: 'Mittel (5–10 mm), regelmäßiger', en: 'Medium (5–10 mm), more regular' },
            surface: { de: 'Geglättet, teils poliert oder geschlickt', en: 'Smoothed, partly polished or slipped' },
            firing: { de: 'Verbessert (700–900°C)', en: 'Improved (700–900°C)' },
            temper: { de: 'Feiner: Quarz, Glimmer, Kalkstein', en: 'Finer: quartz, mica, limestone' },
            decoration: { de: 'Rillen, Buckel, Kerbleisten, Fingertupfen', en: 'Grooves, bosses, notched strips, finger impressions' },
            typical_forms: { de: 'Urnen, Tassen, Amphoren, Siebgefäße', en: 'Urns, cups, amphorae, strainer vessels' },
        },
        color_hints: ['Braun', 'Orange', 'Rot'],
        material_hints: ['Keramik'],
        decoration_hints: ['ornamental', 'band', 'stamped'],
        deco_type_hints: ['gurtfurchen', 'dellen', 'ritzlinien', 'leisten', 'appliken'],
        deco_tech_hints: ['finger', 'spatel_einzinkig', 'ritzung', 'schlick'],
    },
    'iron-age': {
        name_de: 'Eisenzeit', name_en: 'Iron Age',
        period: 'ca. 800 v.Chr. – Zeitenwende',
        date_range: [-800, 0],
        icon: '🗡️',
        class: 'iron-age',
        sub_dating: {
            'kammstrich': { period_de: 'Hallstattzeit (Ha C/D)', date: [-800, -450] },
            'stempel': { period_de: 'Latènezeit', date: [-450, -50] },
            'bemalung': { period_de: 'Späte Latènezeit (Graphittonmalerei)', date: [-250, -50] },
        },
        criteria: {
            wall_thickness: { de: 'Variabel (3–10 mm), fein bei Drehscheibenware', en: 'Variable (3–10 mm), fine on wheel-thrown ware' },
            surface: { de: 'Graphitiert, poliert, Kammstrich', en: 'Graphite-coated, polished, combed' },
            firing: { de: 'Fortgeschritten (800–1000°C)', en: 'Advanced (800–1000°C)' },
            temper: { de: 'Fein bis mittel, oft Graphit-Beimengung', en: 'Fine to medium, often graphite admixture' },
            decoration: { de: 'Graphitbemalung, Stempelmuster, Kammstrich, plastische Leisten', en: 'Graphite painting, stamp patterns, comb decoration, applied strips' },
            typical_forms: { de: 'Situlae, Schalen, Graphittonware, Drehscheibenkeramik', en: 'Situlae, bowls, graphite ware, wheel-thrown ceramics' },
        },
        color_hints: ['Schwarz', 'Grau', 'Braun'],
        material_hints: ['Keramik'],
        decoration_hints: ['stamped', 'painted', 'ornamental'],
        deco_type_hints: ['kammstrich', 'stempel', 'bemalung', 'leisten', 'ritzlinien'],
        deco_tech_hints: ['kamm', 'stempel_einzel', 'pinsel', 'ritzung'],
    },
    roman: {
        name_de: 'Römisch', name_en: 'Roman',
        period: 'ca. 1. Jh. v.Chr. – 5. Jh. n.Chr.',
        date_range: [-50, 450],
        icon: '🏛️',
        class: 'roman',
        sub_dating: {
            'stempel': { period_de: 'Frühe Kaiserzeit (Terra Sigillata)', date: [-50, 150] },
            'rollraedchen': { period_de: 'Mittlere Kaiserzeit (Argonnenware)', date: [150, 350] },
            'engobe': { period_de: 'Römische Kaiserzeit allgemein', date: [0, 400] },
        },
        criteria: {
            wall_thickness: { de: 'Dünn (2–6 mm), gleichmäßig, Drehscheibe', en: 'Thin (2–6 mm), uniform, wheel-thrown' },
            surface: { de: 'Terra Sigillata: Glanztonüberzug; Gebrauchskeramik: glatt', en: 'Terra sigillata: gloss slip; common ware: smooth' },
            firing: { de: 'Hoch (900–1100°C), kontrolliert oxidierend', en: 'High (900–1100°C), controlled oxidizing' },
            temper: { de: 'Sehr fein, kaum sichtbar', en: 'Very fine, barely visible' },
            decoration: { de: 'Reliefdekor (Formschüssel), Barbotine, Rädchenverzierung, Stempel', en: 'Relief decor (mold), barbotine, rouletting, stamps' },
            typical_forms: { de: 'Terra Sigillata, Amphoren, Mortaria, Dolien', en: 'Terra sigillata, amphorae, mortaria, dolia' },
        },
        color_hints: ['Rot', 'Orange'],
        material_hints: ['Keramik', 'Porzellan'],
        decoration_hints: ['figural', 'stamped', 'ornamental'],
        deco_type_hints: ['stempel', 'rollraedchen', 'appliken', 'engobe'],
        deco_tech_hints: ['stempel_roll', 'stempel_einzel', 'schlick', 'polierung'],
    },
    medieval: {
        name_de: 'Mittelalter', name_en: 'Medieval',
        period: 'ca. 5.–15. Jh. n.Chr.',
        date_range: [450, 1500],
        icon: '🏰',
        class: 'medieval',
        sub_dating: {
            'gurtfurchen': { period_de: 'Frühmittelalter (Kugeltöpfe)', date: [450, 900] },
            'rollraedchen': { period_de: 'Hochmittelalter', date: [900, 1250] },
            'stempel': { period_de: 'Hoch-/Spätmittelalter', date: [1000, 1400] },
            'glasur': { period_de: 'Spätmittelalter (Bleiglasur)', date: [1200, 1500] },
            'ritzlinien': { period_de: 'Früh-/Hochmittelalter (Ritzdekor)', date: [600, 1100] },
        },
        criteria: {
            wall_thickness: { de: 'Mittel (4–8 mm), Drehscheibe und Handaufbau', en: 'Medium (4–8 mm), wheel and hand-built' },
            surface: { de: 'Steinzeug: gesintert; Irdenware: engobiert/glasiert', en: 'Stoneware: sintered; earthenware: slipped/glazed' },
            firing: { de: 'Steinzeug bis 1300°C; Irdenware 900–1100°C', en: 'Stoneware up to 1300°C; earthenware 900–1100°C' },
            temper: { de: 'Fein bis mittel, Quarz, Feldspat', en: 'Fine to medium, quartz, feldspar' },
            decoration: { de: 'Wellenbänder, Rollstempel, Glasur, Ritzdekor, aufgelegte Leisten', en: 'Wavy bands, roller stamps, glaze, incised, applied strips' },
            typical_forms: { de: 'Kugeltöpfe, Kannen, Krüge, Grapen', en: 'Globular pots, pitchers, jugs, tripod pots' },
        },
        color_hints: ['Grau', 'Braun', 'Grün'],
        material_hints: ['Keramik'],
        decoration_hints: ['band', 'stamped', 'ornamental', 'incised'],
        deco_type_hints: ['rollraedchen', 'stempel', 'glasur', 'ritzlinien', 'leisten', 'gurtfurchen'],
        deco_tech_hints: ['stempel_roll', 'stempel_einzel', 'ritzung', 'schlick'],
    },
    'early-modern': {
        name_de: 'Frühe Neuzeit', name_en: 'Early Modern',
        period: 'ca. 15.–18. Jh.',
        date_range: [1450, 1800],
        icon: '⚙️',
        class: 'modern',
        sub_dating: {
            'bemalung': { period_de: 'Fayence / Blaumalerei', date: [1550, 1800] },
            'glasur': { period_de: 'Glasierte Irdenware / Steinzeug', date: [1450, 1750] },
            'engobe': { period_de: 'Engobierte Ware', date: [1500, 1700] },
            'stempel': { period_de: 'Westerwälder Steinzeug', date: [1590, 1800] },
        },
        criteria: {
            wall_thickness: { de: 'Dünn (2–5 mm), Fayence/Steinzeug', en: 'Thin (2–5 mm), faience/stoneware' },
            surface: { de: 'Zinnglasur (Fayence), Salzglasur (Steinzeug)', en: 'Tin glaze (faience), salt glaze (stoneware)' },
            firing: { de: 'Hoch (1100–1400°C)', en: 'High (1100–1400°C)' },
            temper: { de: 'Sehr fein, industriell aufbereitet', en: 'Very fine, industrially processed' },
            decoration: { de: 'Blaumalerei, Mangan-Dekor, Reliefauflagen, Figuraldekor', en: 'Blue painting, manganese decor, relief, figural decoration' },
            typical_forms: { de: 'Teller, Krüge, Apothekengefäße, Ofenkacheln', en: 'Plates, jugs, pharmacy vessels, stove tiles' },
        },
        color_hints: ['Weiß', 'Blau', 'Braun'],
        material_hints: ['Keramik', 'Porzellan'],
        decoration_hints: ['painted', 'figural', 'ornamental'],
        deco_type_hints: ['bemalung', 'glasur', 'engobe', 'appliken', 'stempel'],
        deco_tech_hints: ['pinsel', 'stempel_einzel', 'stempel_roll', 'polierung'],
    },
    modern: {
        name_de: 'Neuzeit (Industriezeitalter)', name_en: 'Modern (Industrial)',
        period: 'ab 18. Jh.',
        date_range: [1750, 2000],
        icon: '🏭',
        class: 'modern',
        sub_dating: {
            'bemalung': { period_de: 'Porzellanmanufaktur / Steingut', date: [1750, 1900] },
            'glasur': { period_de: 'Industrielle Keramik', date: [1800, 2000] },
        },
        criteria: {
            wall_thickness: { de: 'Sehr dünn (1–4 mm), gleichmäßig', en: 'Very thin (1–4 mm), uniform' },
            surface: { de: 'Porzellan: glatt, glasiert; Steingut: engobiert', en: 'Porcelain: smooth, glazed; earthenware: slipped' },
            firing: { de: 'Sehr hoch (1200–1450°C)', en: 'Very high (1200–1450°C)' },
            temper: { de: 'Kaolin, Feldspat, Quarz (Porzellanmasse)', en: 'Kaolin, feldspar, quartz (porcelain body)' },
            decoration: { de: 'Unterglasurmalerei, Aufglasur, Transfer-Druck, Vergoldung', en: 'Underglaze painting, overglaze, transfer printing, gilding' },
            typical_forms: { de: 'Teller, Tassen, Vasen, industrielle Serienproduktion', en: 'Plates, cups, vases, industrial mass production' },
        },
        color_hints: ['Weiß', 'Blau'],
        material_hints: ['Porzellan'],
        decoration_hints: ['painted', 'band', 'figural', 'ornamental'],
        deco_type_hints: ['bemalung', 'glasur', 'engobe'],
        deco_tech_hints: ['pinsel', 'polierung'],
    }
};

// ==================================================
// ==================================================
// FUNDKONTEXT (Archaeological Context Documentation)
// ==================================================

let contextData = {
    site: '', befund: '', stratum: '', fundnr: '', date: '', finder: '',
    closed: 'unknown', associated: '', notes: '',
    clay: '', temper: '', firing: '', surface: '', wallthick: '', technique: ''
};

function updateContextData() {
    contextData.site = document.getElementById('ctx-site')?.value || '';
    contextData.befund = document.getElementById('ctx-befund')?.value || '';
    contextData.stratum = document.getElementById('ctx-stratum')?.value || '';
    contextData.fundnr = document.getElementById('ctx-fundnr')?.value || '';
    contextData.date = document.getElementById('ctx-date')?.value || '';
    contextData.finder = document.getElementById('ctx-finder')?.value || '';
    contextData.associated = document.getElementById('ctx-associated')?.value || '';
    contextData.notes = document.getElementById('ctx-notes')?.value || '';
    contextData.clay = document.getElementById('ctx-clay')?.value || '';
    contextData.temper = document.getElementById('ctx-temper')?.value || '';
    contextData.firing = document.getElementById('ctx-firing')?.value || '';
    contextData.surface = document.getElementById('ctx-surface')?.value || '';
    contextData.wallthick = document.getElementById('ctx-wallthick')?.value || '';
    contextData.technique = document.getElementById('ctx-technique')?.value || '';
    contextData.dating_source = document.getElementById('ctx-dating-source')?.value || '';
    contextData.form_classification = document.getElementById('ctx-form-classification')?.value || '';
    contextData.comparable_finds = document.getElementById('ctx-comparable-finds')?.value || '';
    contextData.literature = document.getElementById('ctx-literature')?.value || '';
}

function setContextClosed(val, btn) {
    contextData.closed = val;
    ['ctx-closed-yes', 'ctx-closed-no', 'ctx-closed-unknown'].forEach(id => {
        document.getElementById(id)?.classList.remove('active');
    });
    btn.classList.add('active');
}

function saveContextToDB() {
    updateContextData();
    const data = getUserData();
    data.context = contextData;
    try {
        saveUserData(data);
        toast(currentLang === 'de' ? 'Fundkontext gespeichert!' : 'Find context saved!', 'success');
    } catch (e) {
        toast('Speicherfehler: ' + e.message, 'error');
    }
}

function loadContextFromDB() {
    const data = getUserData();
    if (data.context) {
        contextData = { ...contextData, ...data.context };
        // Populate form fields
        const fields = ['site', 'befund', 'stratum', 'fundnr', 'date', 'finder', 'associated', 'notes',
                        'clay', 'temper', 'firing', 'surface', 'wallthick', 'technique'];
        fields.forEach(f => {
            const el = document.getElementById('ctx-' + f);
            if (el && contextData[f]) el.value = contextData[f];
        });
        // Hyphenated ID fields (ID uses hyphens, contextData uses underscores)
        const hyphenFields = [['dating_source', 'dating-source'], ['form_classification', 'form-classification'],
                              ['comparable_finds', 'comparable-finds'], ['literature', 'literature']];
        hyphenFields.forEach(([key, id]) => {
            const el = document.getElementById('ctx-' + id);
            if (el && contextData[key]) el.value = contextData[key];
        });
        // Set closed state
        if (contextData.closed) {
            ['yes', 'no', 'unknown'].forEach(v => {
                const btn = document.getElementById('ctx-closed-' + v);
                if (btn) btn.classList.toggle('active', contextData.closed === v);
            });
        }
    }
}

// ============= THESAURUS =============
const THESAURUS_DB = [
    // Verzierungstechniken
    { term: 'Ritzlinie', synonyms: ['Ritzverzierung', 'Einritzung', 'Ritzdekor', 'incised line'], category: 'Verzierung', periods: ['neolithikum_frueh','neolithikum_mittel','neolithikum_jung','bronzezeit'], regions: ['mitteleuropa','suedwestdeutschland','mitteldeutschland','rheinland','bayern'], desc: 'Mit spitzem Werkzeug in den weichen Ton geritzte Linie. Typisch für LBK und Stichbandkeramik.' },
    { term: 'Stich', synonyms: ['Einstich', 'Stichverzierung', 'Punktstich', 'puncture'], category: 'Verzierung', periods: ['neolithikum_frueh','neolithikum_mittel'], regions: ['mitteleuropa','mitteldeutschland','boehmen'], desc: 'Einzelner oder gereihter Einstich mit Griffel oder Knochen.' },
    { term: 'Knubbe', synonyms: ['Warze', 'Buckel', 'Knubbenhenkel', 'knob', 'lug'], category: 'Verzierung', periods: ['neolithikum_frueh','neolithikum_mittel','neolithikum_jung','bronzezeit'], regions: ['mitteleuropa','suedwestdeutschland','mitteldeutschland','rheinland','bayern','oesterreich'], desc: 'Aufgesetzte oder aus der Wandung herausgedrückte plastische Erhebung. Häufig funktional (Griffknubbe).' },
    { term: 'Schlickbewurf', synonyms: ['Schlickrauhung', 'Schlickauftrag', 'roughcast', 'slip coating'], category: 'Oberfläche', periods: ['neolithikum_frueh','neolithikum_mittel','neolithikum_jung'], regions: ['mitteleuropa','suedwestdeutschland','mitteldeutschland','rheinland'], desc: 'Aufgetragene Tonschlämme auf die Außenseite. Oft auf Vorratsgefäßen der LBK/Stichbandkeramik.' },
    { term: 'Gurtfurche', synonyms: ['Gurtung', 'Horizontalfurche', 'girdle groove'], category: 'Verzierung', periods: ['neolithikum_frueh'], regions: ['mitteleuropa','suedwestdeutschland','mitteldeutschland','rheinland','bayern'], desc: 'Umlaufende horizontale Furche am Gefäßkörper. Chronologisch relevant für die LBK-Phasenabfolge.' },
    { term: 'Fingernageleindrücke', synonyms: ['Fingertupfen', 'Fingerzier', 'nail impression', 'fingernail decoration'], category: 'Verzierung', periods: ['neolithikum_frueh','neolithikum_mittel','neolithikum_jung','bronzezeit','eisenzeit'], regions: ['mitteleuropa','suedwestdeutschland','mitteldeutschland','rheinland','bayern','oesterreich','boehmen'], desc: 'Eindrücke von Fingernägeln oder Fingerkuppen in den weichen Ton.' },
    { term: 'Kammstrich', synonyms: ['Kammstrichverzierung', 'Kammzier', 'comb-stamped', 'combed ware'], category: 'Verzierung', periods: ['neolithikum_mittel','neolithikum_jung','eisenzeit','roemisch'], regions: ['mitteleuropa','norddeutschland','mitteldeutschland','rheinland'], desc: 'Parallele Rillen/Furchen, eingetragen mit einem kammartigen Gerät.' },
    { term: 'Leiste', synonyms: ['Zierleiste', 'Tonleiste', 'appliqué strip', 'applied cordon'], category: 'Verzierung', periods: ['neolithikum_mittel','neolithikum_jung','bronzezeit'], regions: ['mitteleuropa','suedwestdeutschland','mitteldeutschland','bayern','oesterreich'], desc: 'Aufgelegter Tonstreifen/Tonwulst. Kann mit Eindrücken verziert sein (Kerbleiste).' },
    { term: 'Bandhenkel', synonyms: ['Bandöse', 'Henkelband', 'strap handle'], category: 'Gefäßteil', periods: ['neolithikum_frueh','neolithikum_mittel','bronzezeit','roemisch'], regions: ['mitteleuropa','suedwestdeutschland','mitteldeutschland','rheinland','bayern','oesterreich','mittelmeer'], desc: 'Breiter, bandförmiger Henkel. Querschnitt flach-oval.' },
    { term: 'Öse', synonyms: ['Tunnelöse', 'Durchbohrung', 'Henkelöse', 'lug', 'perforate lug'], category: 'Gefäßteil', periods: ['neolithikum_frueh','neolithikum_mittel','neolithikum_jung'], regions: ['mitteleuropa','suedwestdeutschland','mitteldeutschland','bayern','oesterreich','boehmen'], desc: 'Horizontale oder vertikale Durchbohrung, oft auf Knubben.' },
    // Gefäßformen
    { term: 'Kumpf', synonyms: ['Kumme', 'Kumpfform', 'open bowl'], category: 'Gefäßform', periods: ['neolithikum_frueh','neolithikum_mittel','neolithikum_jung'], regions: ['mitteleuropa','suedwestdeutschland','mitteldeutschland','rheinland','bayern','oesterreich','boehmen'], desc: 'Offenes, bauchiges Gefäß ohne Hals. Standardform der LBK.' },
    { term: 'Kümpchen', synonyms: ['kleiner Kumpf', 'Miniaturkumpf', 'small bowl'], category: 'Gefäßform', periods: ['neolithikum_frueh','neolithikum_mittel'], regions: ['mitteleuropa','suedwestdeutschland','mitteldeutschland','rheinland','bayern'], desc: 'Kleines kumpfförmiges Gefäß. Häufig in der LBK.' },
    { term: 'Flasche', synonyms: ['Enghalsgefäß', 'Halsflasche', 'bottle'], category: 'Gefäßform', periods: ['neolithikum_frueh','neolithikum_mittel','neolithikum_jung','bronzezeit','eisenzeit','roemisch'], regions: ['mitteleuropa','suedwestdeutschland','mitteldeutschland','rheinland','bayern','oesterreich','mittelmeer','vorderasien'], desc: 'Gefäß mit engem Hals (Mündungsdurchmesser deutlich kleiner als Bauchdurchmesser).' },
    { term: 'Vorratsgefäß', synonyms: ['Großgefäß', 'Vorratskeramik', 'storage vessel', 'Pithos'], category: 'Gefäßform', periods: ['neolithikum_frueh','neolithikum_mittel','neolithikum_jung','bronzezeit','eisenzeit','roemisch','mittelalter_hoch'], regions: ['mitteleuropa','suedwestdeutschland','mitteldeutschland','rheinland','bayern','oesterreich','boehmen','mittelmeer','vorderasien'], desc: 'Großes Gefäß zur Vorratshaltung. Oft dickwandig, manchmal mit Schlickbewurf.' },
    { term: 'Schale', synonyms: ['Schüssel', 'flache Schale', 'bowl', 'dish'], category: 'Gefäßform', periods: ['neolithikum_frueh','neolithikum_mittel','neolithikum_jung','bronzezeit','eisenzeit','roemisch','mittelalter_hoch','neuzeit'], regions: ['mitteleuropa','suedwestdeutschland','mitteldeutschland','rheinland','bayern','oesterreich','boehmen','mittelmeer','vorderasien'], desc: 'Flaches, offenes Gefäß. Höhe weniger als Hälfte des Durchmessers.' },
    { term: 'Becher', synonyms: ['Trinkbecher', 'Becherform', 'beaker', 'cup'], category: 'Gefäßform', periods: ['neolithikum_spaet','bronzezeit','eisenzeit','roemisch','mittelalter_hoch','neuzeit'], regions: ['mitteleuropa','suedwestdeutschland','mitteldeutschland','norddeutschland','rheinland','bayern','oesterreich','boehmen'], desc: 'Hohes Trinkgefäß. Typisch für die Glockenbecherkultur und Schnurkeramik.' },
    // Materialbestimmung
    { term: 'Terra Sigillata', synonyms: ['Sigillata', 'TS', 'Samian ware', 'Arretina'], category: 'Warenart', periods: ['roemisch'], regions: ['mitteleuropa','suedwestdeutschland','rheinland','bayern','oesterreich','mittelmeer'], desc: 'Römische Feinkeramik mit rotem Glanztonüberzug. Leitform der römischen Kaiserzeit.' },
    { term: 'Irdenware', synonyms: ['Gebrauchskeramik', 'Tonware', 'earthenware'], category: 'Warenart', periods: ['mittelalter_frueh','mittelalter_hoch','neuzeit'], regions: ['mitteleuropa','suedwestdeutschland','mitteldeutschland','norddeutschland','rheinland','bayern','oesterreich'], desc: 'Niedrig gebrannte, poröse Keramik. Standard-Gebrauchskeramik des Mittelalters.' },
    { term: 'Steinzeug', synonyms: ['Stoneware', 'Hartkeramik'], category: 'Warenart', periods: ['mittelalter_hoch','neuzeit'], regions: ['mitteleuropa','rheinland','mitteldeutschland','norddeutschland'], desc: 'Hochgebrannte (>1200°C), wasserundurchlässige Keramik. Ab dem 12./13. Jh.' },
    { term: 'Schamotte', synonyms: ['Schamottemagerung', 'grog temper', 'crushed ceramic temper'], category: 'Magerung', periods: ['neolithikum_frueh','neolithikum_mittel','neolithikum_jung','bronzezeit'], regions: ['mitteleuropa','suedwestdeutschland','mitteldeutschland','rheinland','bayern','oesterreich','boehmen'], desc: 'Zerstoßene, gebrannte Keramik als Magerungszuschlag. Häufig in der LBK.' },
    { term: 'Quarzmagerung', synonyms: ['Quarzsand', 'Sandmagerung', 'quartz temper'], category: 'Magerung', periods: ['neolithikum_frueh','neolithikum_mittel','neolithikum_jung','bronzezeit','eisenzeit'], regions: ['mitteleuropa','suedwestdeutschland','mitteldeutschland','norddeutschland','rheinland','bayern','oesterreich','boehmen','osteuropa'], desc: 'Quarzsand oder zerbrochener Quarz als Magerung.' },
];

function updateThesaurusSuggestions() {
    const region = document.getElementById('thesaurus-region')?.value || '';
    const period = document.getElementById('thesaurus-period')?.value || '';
    const container = document.getElementById('thesaurus-results');
    if (!container) return;

    if (!region && !period) {
        container.innerHTML = '<p style="font-size:12px;color:var(--text-muted);">Region und/oder Zeitstellung wählen für relevante Vorschläge.</p>';
        return;
    }

    const relevant = THESAURUS_DB.filter(entry => {
        const regionMatch = !region || entry.regions.includes(region);
        const periodMatch = !period || entry.periods.includes(period);
        return regionMatch && periodMatch;
    });

    if (relevant.length === 0) {
        container.innerHTML = '<p style="font-size:12px;color:var(--text-muted);">Keine Einträge für diese Kombination.</p>';
        return;
    }

    const byCategory = {};
    relevant.forEach(e => {
        if (!byCategory[e.category]) byCategory[e.category] = [];
        byCategory[e.category].push(e);
    });

    let html = '<div style="display:flex;flex-wrap:wrap;gap:8px;">';
    for (const [cat, entries] of Object.entries(byCategory)) {
        html += `<div style="flex:1;min-width:220px;background:var(--bg-secondary);border-radius:var(--radius);padding:12px;margin-bottom:8px;">`;
        html += `<h4 style="font-size:13px;color:var(--accent);margin-bottom:8px;">${cat}</h4>`;
        entries.forEach(e => {
            html += `<div style="margin-bottom:6px;cursor:pointer;padding:4px 8px;border-radius:4px;transition:background 0.2s;"
                          onmouseover="this.style.background='var(--bg-card)'" onmouseout="this.style.background='transparent'"
                          onclick="showThesaurusDetail('${e.term.replace(/'/g, "\\'")}')">
                <span style="font-size:12px;font-weight:600;color:var(--text-primary);">${e.term}</span>
                <span style="font-size:10px;color:var(--text-muted);margin-left:4px;">(${e.synonyms.slice(0, 2).join(', ')})</span>
            </div>`;
        });
        html += '</div>';
    }
    html += '</div>';
    container.innerHTML = html;
}

function searchThesaurus(query) {
    const sugDiv = document.getElementById('thesaurus-suggestions');
    if (!sugDiv || !query || query.length < 2) {
        if (sugDiv) sugDiv.style.display = 'none';
        return;
    }
    const q = query.toLowerCase();
    const matches = THESAURUS_DB.filter(e =>
        e.term.toLowerCase().includes(q) ||
        e.synonyms.some(s => s.toLowerCase().includes(q)) ||
        e.desc.toLowerCase().includes(q)
    ).slice(0, 10);

    if (matches.length === 0) {
        sugDiv.style.display = 'none';
        return;
    }

    sugDiv.style.display = 'block';
    sugDiv.innerHTML = matches.map(e =>
        `<div style="padding:8px 12px;cursor:pointer;border-bottom:1px solid var(--border);font-size:12px;"
              onmouseover="this.style.background='var(--bg-secondary)'" onmouseout="this.style.background='transparent'"
              onclick="showThesaurusDetail('${e.term.replace(/'/g, "\\'")}');document.getElementById('thesaurus-suggestions').style.display='none';">
            <strong>${e.term}</strong> <span style="color:var(--text-muted);">(${e.category})</span>
            <div style="font-size:10px;color:var(--text-muted);margin-top:2px;">${e.synonyms.join(', ')}</div>
        </div>`
    ).join('');
}

function showThesaurusDetail(term) {
    const entry = THESAURUS_DB.find(e => e.term === term);
    if (!entry) return;
    const container = document.getElementById('thesaurus-results');
    if (!container) return;

    const periodLabels = {
        'neolithikum_frueh': 'Frühneolithikum', 'neolithikum_mittel': 'Mittelneolithikum',
        'neolithikum_jung': 'Jungneolithikum', 'neolithikum_spaet': 'Spätneolithikum',
        'bronzezeit': 'Bronzezeit', 'eisenzeit': 'Eisenzeit', 'roemisch': 'Röm. Kaiserzeit',
        'mittelalter_frueh': 'Frühmittelalter', 'mittelalter_hoch': 'Hoch-/Spätmittelalter', 'neuzeit': 'Neuzeit'
    };

    container.innerHTML = `
        <div class="card" style="padding:16px;border-left:3px solid var(--accent);">
            <h4 style="font-size:16px;color:var(--text-primary);margin-bottom:4px;">${entry.term}</h4>
            <span style="font-size:11px;color:var(--accent);font-weight:600;">${entry.category}</span>
            <p style="font-size:13px;color:var(--text-secondary);margin-top:8px;line-height:1.5;">${entry.desc}</p>
            <div style="margin-top:8px;">
                <span style="font-size:11px;color:var(--text-muted);">Synonyme:</span>
                <span style="font-size:12px;color:var(--text-secondary);">${entry.synonyms.join(', ')}</span>
            </div>
            <div style="margin-top:4px;">
                <span style="font-size:11px;color:var(--text-muted);">Zeitstellung:</span>
                <span style="font-size:12px;color:var(--text-secondary);">${entry.periods.map(p => periodLabels[p] || p).join(', ')}</span>
            </div>
            <button class="btn btn-sm btn-secondary" style="margin-top:8px;font-size:11px;" onclick="updateThesaurusSuggestions()">← Zurück zur Übersicht</button>
        </div>`;
}

// Close thesaurus suggestions on click outside
document.addEventListener('click', function(e) {
    const sugDiv = document.getElementById('thesaurus-suggestions');
    const searchInput = document.getElementById('thesaurus-search');
    if (sugDiv && !sugDiv.contains(e.target) && e.target !== searchInput) {
        sugDiv.style.display = 'none';
    }
});

function exportContextPDF() {
    updateContextData();
    if (typeof jspdf === 'undefined' && typeof window.jspdf === 'undefined') {
        toast('PDF library not loaded', 'error');
        return;
    }
    if (!checkLib('jsPDF')) return;
    const { jsPDF } = window.jspdf;
    const doc = new jsPDF('p', 'mm', 'a4');
    
    doc.setFontSize(18);
    doc.text('ShardMind — Fundkontext-Dokumentation', 20, 25);
    doc.setFontSize(10);
    doc.text(`Erstellt: ${new Date().toLocaleDateString('de-DE')}`, 20, 32);
    
    let y = 45;
    const entries = [
        ['Grabungsort', contextData.site],
        ['Befundtyp', contextData.befund],
        ['Schicht/Stratum', contextData.stratum],
        ['Fundnummer', contextData.fundnr],
        ['Funddatum', contextData.date],
        ['Ausgräber', contextData.finder],
        ['Geschlossener Fund', contextData.closed === 'yes' ? 'Ja' : contextData.closed === 'no' ? 'Nein' : 'Unbekannt'],
        ['Vergesellschaftete Funde', contextData.associated],
        ['Bemerkungen', contextData.notes],
        ['---', ''],
        ['Tonart/Warenart', contextData.clay],
        ['Magerung', contextData.temper],
        ['Brenntechnik', contextData.firing],
        ['Oberflächenbehandlung', contextData.surface],
        ['Wandstärke', contextData.wallthick ? contextData.wallthick + ' mm' : ''],
        ['Herstellungstechnik', contextData.technique],
    ];
    
    doc.setFontSize(11);
    entries.forEach(([label, val]) => {
        if (label === '---') { y += 5; doc.line(20, y, 190, y); y += 5; return; }
        if (!val) return;
        doc.setFont(undefined, 'bold');
        doc.text(label + ':', 20, y);
        doc.setFont(undefined, 'normal');
        const lines = doc.splitTextToSize(String(val), 120);
        doc.text(lines, 65, y);
        y += Math.max(7, lines.length * 5);
    });
    
    doc.save(`shardmind_fundkontext_${Date.now()}.pdf`);
    toast('PDF exportiert!', 'success');
}

