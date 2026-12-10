# ShardMind – Streamlit-Prototyp (Legacy)

Das war die erste Version von ShardMind: eine Python-App mit [Streamlit](https://streamlit.io), die auf einem Server lief.

Sie wird nicht mehr weiterentwickelt. Die aktuelle Version läuft komplett im Browser und liegt im Hauptverzeichnis des Repos. Die Bildanalyse läuft dort per PyScript direkt im Browser, Konten und die Cloud-Datenbank laufen über Supabase.

Der Prototyp bleibt hier, damit man sieht, wie sich das Projekt entwickelt hat. Er speichert Nutzerkonten lokal per `pickle` mit einfachem SHA-256-Hash und ist deshalb **nicht für den produktiven Einsatz gedacht**.

```bash
cd legacy/streamlit
pip install -r requirements.txt
streamlit run main.py
```
