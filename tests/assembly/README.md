# Test: Scherben zusammensetzen

Dieser Ordner prüft die Funktion **Zusammensetzen** im Rekonstruktions-Tab. Getestet wird der echte Code aus `py/analysis.py`. Die Browser-Module `js` und `pyodide` werden dafür durch kleine Platzhalter ersetzt.

```bash
pip install numpy opencv-python-headless scipy scikit-learn pillow
python tests/assembly/benchmark.py          # 16 Testfälle, ca. 2 Minuten
python tests/assembly/benchmark.py --e2e    # zusätzlich: Foto → Erkennung → Zusammensetzen
```

## Testdaten

`synth.py` erzeugt zerbrochene Gefäße, bei denen die richtige Lösung bekannt ist:

- Tonoberfläche mit Fleckung und Körnung, wahlweise verziert (Bänder, Ritzlinien, Stempel)
- Bruchlinien mit einstellbarer Rauheit
- Abnutzung der Kanten um 0 bis 3 px plus kleine Ausbrüche
- Scherben zufällig gedreht und auf einem hellen „Foto“ mit Schatten verteilt
- Optional zwei Gefäße gemischt

Echte Daten mit bekannter Lösung gibt es zum Beispiel im [RePAIR-Datensatz](https://zenodo.org/records/15800029) (Fresko-Scherben aus Pompeji, NeurIPS 2024). Er ist groß (2D-Teil 1,1 GB) und steht unter einer eigenen Lizenz, deshalb ist er hier nicht eingebunden.

## Ergebnis (Stand Dezember 2026)

16 Testfälle mit 166 Scherben. Diese Fälle wurden **nicht** zum Einstellen der Gewichte benutzt (die stammen aus anderen 10 Fällen, Seeds 100–109).

| | Ergebnis |
|---|---|
| Scherben richtig platziert | 142 von 166 (86 %) |
| Verbindungen korrekt | 128 von 136 (94 %) |
| Rechenzeit pro Fall (6–12 Scherben, normaler Laptop, ohne Browser) | 5,7 s im Schnitt |

Nach Abnutzung der Kanten:

| Abnutzung | Scherben richtig platziert |
|---|---|
| 0 px | 84 % |
| 1 px | 96 % |
| 2 px | 82 % |
| 3 px | 58 % |

Eine Scherbe gilt als richtig platziert, wenn ihre Lage relativ zu ihrer Gruppe höchstens (6 + 2 × Abnutzung) px im Mittel von der echten Lage abweicht.

Durch die ganze App hindurch (Foto → Erkennung im Modus „Heller Hintergrund“ → Zusammensetzen) waren in 4 Testfotos alle 33 gefundenen Verbindungen echte Nachbarn.

## Grenzen

- Die Testdaten sind synthetisch. Echte Bruchkanten, Lichtverhältnisse und Farbabweichungen können schlechter abschneiden.
- Verglichen wird nur die Außenkontur im Foto und die Farbe an der Kante. Wandstärke, Profil und Krümmung des Gefäßes werden nicht genutzt.
- Scherben müssen mit derselben Seite nach oben fotografiert sein; umgedrehte Scherben passen nicht.
- Die Rechenzeit wächst quadratisch mit der Zahl der Scherben. In der App ist das Zusammensetzen deshalb auf 30 Scherben auf einmal begrenzt.
