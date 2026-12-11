# ShardMind 🏺

**Ein Foto von vielen Keramikscherben rein, eine fertige Fund-Dokumentation raus.** ShardMind erkennt jede Scherbe auf dem Bild, beschreibt und gruppiert sie, schlägt Rekonstruktionen vor und erzeugt Etiketten, Inventarlisten und Berichte. Alles läuft im Browser, ohne Installation und ohne eigenen Server.

**Live-Demo:** https://letztiz.github.io/ShardMind/ – zum Testen einfach „Ohne Konto ausprobieren“ klicken.

## Das Problem

In der Archäologie werden meist nur die besonders wichtigen Funde dokumentiert. Die Masse der „normalen“ Scherben liegt oft unbearbeitet in Archiven und Denkmalämtern, weil das Erfassen von Hand viel Zeit kostet. Die meisten dieser Einrichtungen haben wenig Geld für Lizenzen, Server oder Spezialhardware.

ShardMind soll diese Lücke schließen. Es ist kostenlos, braucht nur einen Browser, und die Bildanalyse läuft lokal auf dem eigenen Gerät. Funde lassen sich zusätzlich in einer gemeinsamen Cloud-Datenbank veröffentlichen.

## Was ShardMind kann

**Erkennen und Vermessen**
- Findet alle Fragmente auf einem Foto, auch wenn sie sich berühren (Otsu/adaptive Schwellenwerte, Canny-Kanten, Distanztransformation und Watershed)
- Eigene Modi für Luftbilder und Feldbegehungen, wo Scherben vom Boden unterschieden werden müssen
- Filtert Maßstäbe und Lineale automatisch heraus und skaliert große Bilder herunter, damit der Browser nicht abstürzt

**Beschreiben**
- Munsell-Farbnotation, Gefäßbereich, 12 Randformen, 16 Gefäßformen, Verzierungstyp und -technik
- 14 Bandtypen der Linienbandkeramik (LBK) als Schwerpunktkultur
- Einteilung in diagnostische und nicht-diagnostische Scherben, Vorschläge zur Kulturstufe (ausdrücklich nur als Hypothese)
- Visueller Fingerabdruck (Perceptual Hash), um Scherben später wiederzuerkennen

**Gruppieren und Rekonstruieren**
- Ähnlichkeitsvergleich und hierarchisches Clustering (scikit-learn), um zusammengehörige Scherben zu finden
- **Scherben zusammensetzen:** sucht Bruchkanten, die aneinanderpassen, dreht und verschiebt die Scherben und setzt sie zu einem Vorschlag zusammen. Im Test mit synthetisch zerbrochenen Gefäßen: 86 % der Scherben richtig platziert, 94 % der Verbindungen korrekt ([Testaufbau](tests/assembly/README.md))
- Vergleich der Bruchkanten über ihr Krümmungsprofil, der mögliche Passungen als Liste vorschlägt
- 2D-Anordnung einer Gruppe auf dem geschätzten Gefäßumfang (die Scherben bleiben dabei, wie sie auf dem Foto liegen)
- Drehsymmetrisches 3D-Gefäßmodell mit three.js, Profilschnitt und automatische Strichzeichnung der Verzierung

**Dokumentieren**
- PDF-Etiketten mit QR-Code und Inventarnummer
- Automatische Inventarliste und technischer Schnellbericht
- Export als CSV, JSON und Excel

**Teilen**
- Konten über Supabase Auth, Cloud-Datenbank in Frankfurt (EU)
- Fragmente veröffentlichen, durchsuchen und importieren; ganze Sammlungen mit anderen teilen
- Gast-Modus ohne Konto; wenn Supabase nicht erreichbar ist, laufen Login und Registrierung lokal weiter (`localStorage`)
- Oberfläche auf Deutsch und Englisch, helles und dunkles Farbschema, geführter 5-Schritte-Modus für Einsteiger

## Wie die Analyse funktioniert

ShardMind enthält **kein trainiertes KI-Modell** und kein neuronales Netz. Das ist eine bewusste Entscheidung: Für archäologische Keramik gibt es kaum beschriftete Fotos zum Trainieren, und Fachleute müssen jedes Ergebnis nachvollziehen können. Die einzige angepasste Stelle ist die Bewertung beim Zusammensetzen: eine logistische Funktion mit sechs Gewichten, eingestellt an synthetischen Testdaten.

| Schritt | Verfahren |
|---|---|
| Fragmente finden | Schwellenwerte (Otsu, adaptiv), Canny-Kanten, Konturen; berührende Scherben per Distanztransformation und Watershed trennen |
| Beschreiben | Gemessene Merkmale: Farbe (mit Munsell-Notation), Fläche, Kompaktheit, Krümmung |
| Gruppieren | Gewichtete Ähnlichkeit (Farbe, Material, Größe, Form) und hierarchisches Clustering. Das ist unüberwachtes maschinelles Lernen: Es rechnet bei jeder Analyse neu und braucht keine Trainingsdaten. |
| Zusammensetzen | Für jedes Scherbenpaar alle Drehungen in 5°-Schritten; per Korrelation die Verschiebung suchen, bei der die Kante der einen Scherbe an der Kante der anderen liegt, ohne zu überlappen. Die besten Lagen mit ICP verfeinern und so weit auseinanderschieben, dass abgenutzte Kanten sich nicht überlappen. Bewertung aus Kontaktlänge, Spaltbreite, Überlappung und Farbübergang an der Naht. Dann gierig: immer die Verbindung anlegen, die von allen entstehenden Kontakten am besten gestützt wird. |
| Kantenpassungen (Liste) | Umriss auf 64 Punkte normieren, Krümmungsprofil berechnen, Profile zweier Scherben in 8 Drehungen per Kreuzkorrelation vergleichen |
| Kulturstufe | Regelbasiertes Punktesystem mit festen Punkten aus dem Feedback von Fachleuten (z. B. Verzierungstyp 30, LBK-Bandtyp 25, Material 15, Verzierungstechnik 15, Farbe 5, Krümmung 2) – ausdrücklich nur ein Vorschlag |

## Tech-Stack

| Bereich | Technik |
|---|---|
| Oberfläche | HTML, CSS, JavaScript (ohne Framework), Icons von [Lucide](https://lucide.dev), Schriften Spectral und IBM Plex |
| Bildanalyse | Python im Browser über [PyScript](https://pyscript.net) / Pyodide: OpenCV, NumPy, scikit-learn, SciPy, Pillow |
| 3D | three.js |
| PDFs und QR-Codes | jsPDF, qrcode.js |
| Backend | [Supabase](https://supabase.com) (Auth und Postgres) |
| Hosting | GitHub Pages, Deployment per GitHub Actions |

## Architektur

```mermaid
flowchart LR
    U[Foto der Scherben] --> UI[Oberfläche<br/>index.html + js/]
    UI -- Bilddaten --> PY[Bildanalyse<br/>py/analysis.py<br/>im Browser via PyScript]
    PY -- Fragmente, Gruppen, Rekonstruktion --> UI
    UI --> LS[(localStorage<br/>offline)]
    UI -- Login, Veröffentlichen, Teilen --> SB[(Supabase<br/>Auth + Postgres)]
    UI --> OUT[PDF, CSV, JSON, Excel]
```

Die rechenintensive Bildverarbeitung passiert komplett auf dem Gerät des Nutzers, die Originalfotos werden nicht hochgeladen. Mit Konto wird die eigene Sammlung (ohne Vorschaubilder) mit Supabase synchronisiert. Fragmente, die jemand veröffentlicht, landen samt Vorschaubild in der gemeinsamen Datenbank.

## Projektstruktur

```
index.html              Markup der App
css/style.css           Styles
js/
  theme.js              Hell/Dunkel-Umschalter (lädt im <head>, damit nichts flackert)
  boot.js               Notfall-Timer, falls der Start hängt
  config.js             Version, Supabase-Verbindung, App-Zustand
  i18n.js, texts.js     Übersetzungen, Changelog, Datenschutztexte
  utils.js              Hilfsfunktionen, lokale Datenbank, Passwort-Hashing
  auth.js               Login und Registrierung (Supabase + Offline)
  ui.js                 Navigation, Assistent, Upload, Demo-Bilder
  fragments.js          Galerie und Fragment-Beschreibung
  cloud.js              Cloud-Datenbank: veröffentlichen, importieren, teilen
  collection.js         Gruppen und eigene Sammlung
  detail.js             Detailansicht eines Fragments
  export.js             Inventarlisten und Datenexport
  similarity.js         Ähnlichkeitsvergleich
  account.js            Konto, Changelog-Ansicht, PDF-Etiketten
  analysis.js           Analyse-Ablauf, Fingerabdruck, Statistik
  reconstruction-3d.js  3D-Rekonstruktion (three.js)
  assembly.js           Oberfläche für „Zusammensetzen“
  knowledge.js          Wissensbasis zu Kulturstufen und Thesaurus
  drawing.js            Profilschnitt, Bericht, Verzierungszeichnung
  main.js               Start der App
  py-bridge.js          Verbindung JavaScript ↔ Python
py/analysis.py          Segmentierung, Clustering, Kantenvergleich, Zusammensetzen, Rekonstruktion
tests/assembly/         Test für das Zusammensetzen mit synthetisch zerbrochenen Gefäßen
legacy/streamlit/       Erster Prototyp als Streamlit-Server-App
```

## Lokal starten

Die App braucht einen kleinen Webserver, weil sie den Python-Code per `fetch` lädt (`file://` funktioniert dafür nicht):

```bash
git clone https://github.com/LetzTiz/ShardMind.git
cd ShardMind
python3 -m http.server 8000
```

Dann http://localhost:8000 öffnen. Beim ersten Start lädt PyScript die Python-Pakete, das dauert ein paar Sekunden.

Jeder Push auf `main` wird über `.github/workflows/static.yml` automatisch auf GitHub Pages veröffentlicht.

## Sicherheit und Datenschutz

- Konten laufen über Supabase Auth. Der Supabase-Key im Code ist ein **Publishable Key** und darf öffentlich sein; welche Daten jemand lesen oder ändern darf, regeln die Row-Level-Security-Policies in Supabase.
- Für den Offline-Login wird eine lokale Kopie des Passworts als gesalzener **PBKDF2-SHA256**-Hash (150.000 Iterationen) gespeichert. Ältere Einträge werden beim nächsten Login automatisch umgestellt.
- Die Bildanalyse läuft lokal, die Originalfotos verlassen das Gerät nicht.

## Projektkontext

ShardMind ist ein Schülerprojekt von **MPG Robotics** am Max-Planck-Gymnasium München, entwickelt von Tizian ([@LetzTiz](https://github.com/LetzTiz)). Die Funktionen sind mit Rückmeldungen von Archäologinnen und Archäologen entstanden, ein Paper zu ShardMind ist zur Veröffentlichung eingereicht.

Was sich in welcher Version geändert hat, steht im Changelog in der App (Tab „Über“).
