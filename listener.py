"""
listener.py – Der eigene Höreindruck als Teil des LLM-Berichts

Der Nutzer soll nicht schreiben müssen. Er stellt Regler ein, klickt
Schlagwörter an und setzt beim Hören Moment-Markierungen. Dieses Modul
  • definiert alle Auswahlmöglichkeiten (die Oberfläche baut sich daraus auf),
  • übersetzt Reglerwerte per if/else in Sprache,
  • ordnet Markierungen den Segmenten zu,
  • vergleicht den Eindruck mit der automatischen Analyse,
  • speichert/lädt den Eindruck als JSON neben dem Song.

Datenformat (dict):
    {"regler": {"energie": 0..100, ...},          # None/fehlend = nicht bewertet
     "tags": ["melancholisch", "Autofahrt", ...],
     "markierungen": [{"zeit_s": 37.4, "art": "gaensehaut"}, ...],
     "notiz": ""}                                    # optional, Freitext
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

# --------------------------------------------------------------------------- #
# Auswahlmöglichkeiten (Reihenfolge = Anzeige in der App)
# --------------------------------------------------------------------------- #
# key: (Titel, linkes Ende, rechtes Ende)
REGLER = {
    "energie":      ("Energie",        "ruhig",          "energiegeladen"),
    "stimmung":     ("Stimmung",       "traurig/düster", "fröhlich/hell"),
    "spannung":     ("Spannung",       "entspannt",      "angespannt"),
    "tanzbarkeit":  ("Tanzbarkeit",    "zum Zuhören",    "zum Tanzen"),
    "intensitaet":  ("Gefühlsstärke",  "lässt mich kalt", "packt mich"),
    "komplexitaet": ("Komplexität",    "simpel/eingängig", "komplex/vielschichtig"),
    "naehe":        ("Nähe",           "distanziert/kühl", "intim/persönlich"),
    "gefallen":     ("Gefallen",       "gefällt mir nicht", "liebe ich"),
}

TAG_GRUPPEN = {
    "Stimmung": ["fröhlich", "euphorisch", "melancholisch", "traurig", "nostalgisch", "aggressiv",
                 "wütend", "selbstbewusst", "verspielt", "ironisch", "sexy", "düster", "verträumt",
                 "hoffnungsvoll", "einsam", "kämpferisch", "chillig", "unruhig"],
    "Passt zu": ["Party", "Club", "Autofahrt", "Sport", "Vorglühen", "Nachts", "Lernen/Fokus",
                 "Entspannen", "Liebeskummer", "Sommer", "Winter", "Regen", "Morgens", "Großstadt"],
    "Klang": ["basslastig", "glasklar", "verwaschen", "roh/ungeschliffen", "überproduziert", "minimalistisch",
              "dicht/voll", "retro", "modern", "elektronisch", "organisch/akustisch", "Lo-Fi"],
    "Stimme/Text": ["Text wichtig", "Text egal", "witziger Text", "provokanter Text", "tiefgründiger Text",
                    "eingängige Hook", "starke Stimme", "Stimme nervt", "Flow sitzt", "Autotune"],
}

# key: (Anzeigename, Symbol, Bedeutung für das LLM)
MOMENTE = {
    "gaensehaut":     ("Gänsehaut",       "✦", "Gänsehaut-Moment – berührt stark"),
    "lieblingsstelle": ("Lieblingsstelle", "♥", "Lieblingsstelle des Hörers"),
    "hoehepunkt":     ("Höhepunkt",       "▲", "vom Hörer als Höhepunkt/Drop empfunden"),
    "ueberraschung":  ("Überraschung",    "!", "unerwartete Wendung"),
    "textstelle":     ("Textstelle",      "❝", "Textzeile ist dem Hörer wichtig"),
    "mitsingen":      ("Mitsingen",       "♪", "lädt zum Mitsingen ein"),
    "langweilig":     ("Langweilig",      "…", "hier verliert der Song den Hörer"),
    "stoert":         ("Stört",           "✕", "etwas stört den Hörer (Klang, Stimme, Text)"),
}


def leerer_eindruck() -> dict:
    return {"regler": {}, "tags": [], "markierungen": [], "notiz": ""}


def ist_leer(e: Optional[dict]) -> bool:
    if not e:
        return True
    return not (any(v is not None for v in e.get("regler", {}).values())
                or e.get("tags") or e.get("markierungen") or (e.get("notiz") or "").strip())


# --------------------------------------------------------------------------- #
# Speichern / Laden (neben dem Song: <stem>.eindruck.json)
# --------------------------------------------------------------------------- #
def pfad_fuer(audio: Path) -> Path:
    audio = Path(audio)
    return audio.with_name(audio.stem + ".eindruck.json")


def speichern(e: dict, audio: Path, ziel: Optional[Path] = None) -> Path:
    p = Path(ziel) if ziel else pfad_fuer(audio)
    p.write_text(json.dumps(e, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def laden(audio: Path, quelle: Optional[Path] = None) -> Optional[dict]:
    p = Path(quelle) if quelle else pfad_fuer(audio)
    if not p.is_file():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict):
        return None
    def zahl(wert):
        return (isinstance(wert, (int, float)) and not isinstance(wert, bool)
                and wert == wert and abs(wert) != float("inf"))
    regler = d.get("regler")
    tags = d.get("tags")
    markierungen = d.get("markierungen")
    notiz = d.get("notiz")
    return {
        "regler": {k: v for k, v in regler.items()
                   if k in REGLER and (v is None or (zahl(v) and 0 <= v <= 100))}
                  if isinstance(regler, dict) else {},
        "tags": [t for t in tags if isinstance(t, str)] if isinstance(tags, list) else [],
        "markierungen": [m for m in markierungen
                         if isinstance(m, dict) and zahl(m.get("zeit_s"))
                         and m["zeit_s"] >= 0 and m.get("art") in MOMENTE]
                        if isinstance(markierungen, list) else [],
        "notiz": notiz if isinstance(notiz, str) else "",
    }


# --------------------------------------------------------------------------- #
# Übersetzung Regler → Sprache
# --------------------------------------------------------------------------- #
def beschreibe_regler(key: str, wert: float) -> str:
    """0..100 → Satzbaustein. 50 = neutral."""
    titel, links, rechts = REGLER[key]
    if wert < 12:
        return f"ganz klar „{links}“"
    if wert < 30:
        return f"deutlich Richtung „{links}“"
    if wert < 43:
        return f"leicht Richtung „{links}“"
    if wert <= 57:
        return f"neutral zwischen „{links}“ und „{rechts}“"
    if wert <= 70:
        return f"leicht Richtung „{rechts}“"
    if wert <= 88:
        return f"deutlich Richtung „{rechts}“"
    return f"ganz klar „{rechts}“"


def _abweichung(hoerer: float, analyse: Optional[float], was: str, hoch: str, tief: str) -> Optional[str]:
    """Vergleicht Hörerwert (0..100) mit Analysewert (0..1)."""
    if analyse is None:
        return None
    d = hoerer / 100.0 - analyse
    if d > 0.25:
        return f"Der Hörer empfindet den Song deutlich {hoch} als die Analyse schätzt ({was})."
    if d > 0.12:
        return f"Der Hörer empfindet den Song etwas {hoch} als geschätzt ({was})."
    if d < -0.25:
        return f"Der Hörer empfindet den Song deutlich {tief} als die Analyse schätzt ({was})."
    if d < -0.12:
        return f"Der Hörer empfindet den Song etwas {tief} als geschätzt ({was})."
    return f"Hörereindruck und Analyse stimmen bei {was} überein."


# --------------------------------------------------------------------------- #
# In den Bericht einbauen
# --------------------------------------------------------------------------- #
def in_bericht(bericht: dict, e: Optional[dict]) -> dict:
    """Fügt 'hoerer_eindruck' hinzu und ergänzt Segmente um Markierungen.
    Ändert den Bericht an Ort und Stelle und gibt ihn zurück."""
    # alte Einträge entfernen (erneuter Aufruf nach Änderungen)
    bericht.pop("hoerer_eindruck", None)
    for s in bericht.get("zeitlicher_verlauf", []):
        s.pop("hoerer_markierungen", None)
    if ist_leer(e):
        return bericht

    regler = {k: v for k, v in (e.get("regler") or {}).items() if v is not None and k in REGLER}
    md = bericht.get("metadaten", {})
    emo = md.get("emotionale_gesamtwirkung", {})
    tanz = md.get("rhythmus", {}).get("tanzbarkeit", {}).get("wert_0_1")

    bewertung = {REGLER[k][0]: {"wert_0_100": int(round(v)), "beschreibung": beschreibe_regler(k, v)}
                 for k, v in regler.items()}

    vergleich = []
    if "energie" in regler:
        vergleich.append(_abweichung(regler["energie"], emo.get("erregung"), "Energie/Erregung",
                                     "energiegeladener", "ruhiger"))
    if "stimmung" in regler:
        vergleich.append(_abweichung(regler["stimmung"], emo.get("valenz"), "Stimmung/Valenz",
                                     "positiver", "düsterer"))
    if "tanzbarkeit" in regler:
        vergleich.append(_abweichung(regler["tanzbarkeit"], tanz, "Tanzbarkeit",
                                     "tanzbarer", "weniger tanzbar"))
    vergleich = [v for v in vergleich if v]

    # Tags nach Gruppen
    tags = list(dict.fromkeys(e.get("tags") or []))
    gruppiert = {}
    for g, liste in TAG_GRUPPEN.items():
        treffer = [t for t in tags if t in liste]
        if treffer:
            gruppiert[g] = treffer
    sonstige = [t for t in tags if not any(t in l for l in TAG_GRUPPEN.values())]
    if sonstige:
        gruppiert["Sonstiges"] = sonstige

    # Markierungen → Segmente
    marks = sorted((m for m in (e.get("markierungen") or []) if m.get("art") in MOMENTE),
                   key=lambda m: m["zeit_s"])
    segmente = bericht.get("zeitlicher_verlauf", [])
    mark_liste = []
    for m in marks:
        name, sym, bedeutung = MOMENTE[m["art"]]
        seg = next((s for s in segmente if s["zeitspanne"]["start_s"] <= m["zeit_s"] < s["zeitspanne"]["ende_s"]),
                   segmente[-1] if segmente else None)
        eintrag = {"zeit": f"{int(m['zeit_s'] // 60)}:{int(m['zeit_s'] % 60):02d}",
                   "zeit_s": round(float(m["zeit_s"]), 2), "art": name, "bedeutung": bedeutung}
        if seg is not None:
            seg.setdefault("hoerer_markierungen", []).append(eintrag)
            eintrag = {**eintrag, "segment": seg["index"], "teil": seg["struktur"]["label"]}
            # Lyrics-Zeile im Moment der Markierung, falls vorhanden
            zeile = next((z["text"] for z in seg.get("lyrics_details", [])
                          if z["zeit_s"] is not None and z["zeit_s"] <= m["zeit_s"] <= (z["ende_s"] or z["zeit_s"]) + 1),
                         None)
            if zeile:
                eintrag["lyrics_in_dem_moment"] = zeile
        mark_liste.append(eintrag)

    # Häufungen deuten
    deutung = []
    zaehl = {}
    for m in marks:
        zaehl[m["art"]] = zaehl.get(m["art"], 0) + 1
    positiv = sum(zaehl.get(k, 0) for k in ("gaensehaut", "lieblingsstelle", "hoehepunkt", "mitsingen"))
    negativ = sum(zaehl.get(k, 0) for k in ("langweilig", "stoert"))
    if positiv and not negativ:
        deutung.append("Nur positive Momente markiert – der Song trifft den Hörer.")
    elif negativ > positiv:
        deutung.append("Mehr störende/langweilige als positive Momente markiert – der Song erreicht den Hörer nur teilweise.")
    for s in segmente:
        arten = [x["art"] for x in s.get("hoerer_markierungen", [])]
        if len(arten) >= 2 and all(a in ("Gänsehaut", "Lieblingsstelle", "Höhepunkt", "Mitsingen") for a in arten):
            deutung.append(f"Teil {s['struktur']['label']} ({s['zeitspanne']['text']}) ist für den Hörer der emotionale Kern.")
        if "Langweilig" in arten:
            deutung.append(f"Bei {s['zeitspanne']['text']} (Teil {s['struktur']['label']}) lässt die Spannung für den Hörer nach.")

    # Fließtext
    saetze = []
    if bewertung:
        saetze.append("Der Hörer beschreibt den Song als " +
                      ", ".join(f"{k.lower()}: {v['beschreibung']}" for k, v in bewertung.items()) + ".")
    if tags:
        saetze.append("Angeklickte Schlagwörter: " + ", ".join(tags) + ".")
    if mark_liste:
        saetze.append("Markierte Momente: " + "; ".join(
            f"{m['zeit']} {m['art']}" + (f" (»{m['lyrics_in_dem_moment']}«)" if m.get("lyrics_in_dem_moment") else "")
            for m in mark_liste) + ".")
    saetze += vergleich + deutung
    if (e.get("notiz") or "").strip():
        saetze.append("Notiz des Hörers: " + e["notiz"].strip())

    bericht["hoerer_eindruck"] = {
        "hinweis": "Subjektiver Eindruck des Hörers – per Regler/Klick erfasst. "
                   "Hat Vorrang vor geschätzten Emotionen, wenn es um die Wirkung auf diese Person geht.",
        "zusammenfassung": " ".join(saetze),
        "bewertung": bewertung,
        "schlagwoerter": gruppiert,
        "markierte_momente": mark_liste,
        "vergleich_mit_analyse": vergleich,
        "deutung": deutung,
        "notiz": (e.get("notiz") or "").strip() or None,
    }

    # an sinnvoller Stelle einsortieren (nach der Zusammenfassung)
    reihenfolge = list(bericht.keys())
    reihenfolge.remove("hoerer_eindruck")
    pos = reihenfolge.index("zusammenfassung_fuer_llm") + 1 if "zusammenfassung_fuer_llm" in reihenfolge else 0
    reihenfolge.insert(pos, "hoerer_eindruck")
    neu = {k: bericht[k] for k in reihenfolge}
    bericht.clear()
    bericht.update(neu)
    return bericht


def markdown_abschnitt(bericht: dict) -> str:
    h = bericht.get("hoerer_eindruck")
    if not h:
        return ""
    z = ["## Mein Eindruck (Hörer)", h["zusammenfassung"], ""]
    for m in h["markierte_momente"]:
        z.append(f"- {m['zeit']} – {m['art']}: {m['bedeutung']}")
    return "\n".join(z) + "\n"
