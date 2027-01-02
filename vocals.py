"""
vocals.py – Gesang, Songtexte und ihr Zusammenspiel mit der Musik

Drei Bausteine:

  1. LYRICS EINLESEN
     • LRC          [00:12.34]Textzeile   (auch mehrere Zeitstempel pro Zeile,
                    [offset:+250], Wort-Zeitstempel <00:12.50>, [ar:]/[ti:] …)
     • SRT          00:00:12,340 --> 00:00:15,000
     • Text mit groben Zeiten   „0:12 Textzeile“, „[1:05] Zeile“, „1:05 - Zeile“
     • reiner Text  ohne Zeiten → Zeilen werden automatisch über die Stellen
                    verteilt, an denen Gesang erkannt wurde
     • Abschnittsmarken wie [Chorus], [Strophe 1], [Hook] werden übernommen.

  2. GESANG ANALYSIEREN (ohne Quellentrennung, rein heuristisch)
     • Stimm-Präsenz: harmonische Energie im Stimmband 250 Hz–4 kHz,
       Stimmhaftigkeit (pYIN) und Silbenrhythmus (3–8 Hz-Modulation)
     • Stimmlage: Grundfrequenz (pYIN) → Bass … Sopran
     • Stil und Intensität: Pegel im Stimmband, Formant-Neigung (Druck),
       Rauheit, Tonhaltigkeit, Vibrato → Belting, Shouting, Flüstern, Rap …

  3. TEXT-MUSIK-SYNERGIE
     • Text-Stimmung aus einem kleinen deutsch-englischen Wortschatz
       (Aggression, Trauer, Liebe, Freude, Stärke, Provokation …),
       Silbenrate, Ausrufe, Großschreibung, Wiederholungen (Hook)
     • if/else-Regeln vergleichen Text-, Gesangs- und Musikwirkung.

Alle Schwellen stehen in lesbaren Tabellen (`_stufe`) bzw. if/else-Ketten.
"""

from __future__ import annotations

import codecs
import re
import unicodedata
from dataclasses import dataclass, field
from itertools import groupby
from math import isfinite
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import librosa

EPS = 1e-12


# --------------------------------------------------------------------------- #
# Helfer (bewusst unabhängig von semantics.py, um Zirkelimporte zu vermeiden)
# --------------------------------------------------------------------------- #
def _r(x, n: int = 2):
    if x is None:
        return None
    x = float(x)
    return round(x, n) if np.isfinite(x) else None


def _stufe(wert: float, tabelle: Sequence[tuple]) -> tuple:
    for zeile in tabelle:
        if wert < zeile[0]:
            return zeile[1:]
    return tabelle[-1][1:]


def _norm(x: float, lo: float, hi: float) -> float:
    return float(min(1.0, max(0.0, (x - lo) / (hi - lo))))


def _mmss(t: float) -> str:
    t = max(0.0, float(t))
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _db(x):
    return 10.0 * np.log10(np.maximum(x, EPS))


# =========================================================================== #
# 1. LYRICS EINLESEN
# =========================================================================== #
@dataclass
class LyricLine:
    start: Optional[float]           # Sekunden (None = noch unbekannt)
    ende: Optional[float]
    text: str
    abschnitt: Optional[str] = None  # z. B. "Chorus" aus [Chorus]
    zeit_geschaetzt: bool = False    # True = Zeiten automatisch verteilt/geschätzt
    woerter: list = field(default_factory=list)  # [(zeit, wort)] aus erweitertem LRC
    srt_row: Optional[int] = field(default=None, compare=False, repr=False)


@dataclass
class Lyrics:
    zeilen: list[LyricLine]
    format: str                      # "lrc" | "srt" | "text_mit_zeiten" | "text_ohne_zeiten" | "leer"
    meta: dict = field(default_factory=dict)
    quelle: Optional[str] = None

    @property
    def leer(self) -> bool:
        return not any(z.text.strip() for z in self.zeilen)


_LRC_TAG = re.compile(r"\[(\d{1,3}):(\d{1,2}(?:[.:]\d{1,3})?)\]")
_LRC_META = re.compile(r"^\s*\[(ar|ti|al|au|by|offset|length|re|ve|#)\s*:(.*)\]\s*$", re.I)
_LRC_WORD = re.compile(r"<(\d{1,3}):(\d{1,2}(?:[.:]\d{1,3})?)>")
_SRT_TIME = re.compile(r"(\d+):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d+):(\d{2}):(\d{2})[,.](\d{1,3})")
_PLAIN_TIME = re.compile(
    r"^\s*[\[(]?(?:(\d{1,2}):)?(\d{1,2}):(\d{2}(?:[.,]\d{1,3})?)"
    r"[\])]?\s*[-–—:|]?\s*(.*)$"
)
_SECTION = re.compile(r"^\s*\[\s*([A-Za-zÄÖÜäöüß][^\]]{0,40})\]\s*$")
_ROUND_SECTION = re.compile(
    r"^\s*\(\s*((?:intro|outro|verse|vers|part|strophe|(?:pre[- ]?|post[- ]?)?chorus|"
    r"refrain|hook|bridge|brücke|interlude|zwischenspiel|instrumental|solo|break)"
    r"(?:\s*\d+)?)\s*\)\s*$", re.I)


def _section_name(line: str) -> Optional[str]:
    """Square brackets allow custom headings. Parentheses also enclose sung text."""
    match = _SECTION.match(line) or _ROUND_SECTION.match(line)
    return match.group(1).strip() if match else None


def _sek(mm: str, ss: str) -> float:
    ss = ss.replace(":", ".")
    return int(mm) * 60 + float(ss)


def parse_lrc_offset(value: str) -> float | None:
    """Convert an LRC offset in milliseconds to seconds, or return None if invalid."""
    try:
        seconds = float(value) / 1000.0
    except ValueError:
        return None
    return seconds if isfinite(seconds) else None


def _lies_datei(pfad: Path) -> str:
    roh = Path(pfad).read_bytes()
    kodierungen = ["utf-8-sig", "cp1252", "latin-1"]
    # UTF-16 nimmt fast jede Bytefolge gerader Länge an. Für UTF-16 sprechen nur ein BOM, viele
    # Nullbytes (Ziffern, Satzzeichen, lateinische Schrift) oder ein Nullbyte nach den meisten
    # Zeilenumbrüchen. Das letzte gilt in jeder Schrift, auch in Thailändisch ohne Zeitstempel.
    if (roh.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
            or roh[1::2].count(0) > len(roh) // 16
            or 2 * roh.count(b"\n\x00") > roh.count(b"\n")):
        kodierungen.insert(0, "utf-16")
    elif b"\x00" in roh:  # ein verirrtes Nullbyte in UTF-8, oder eine einzelne Zeile in UTF-16
        kodierungen.insert(1, "utf-16")
    for enc in kodierungen:
        try:
            text = roh.decode(enc)
            if enc == "utf-16" and "\x00" in text:
                continue
            return text
        except UnicodeDecodeError:
            continue
    return roh.decode("utf-8", errors="replace")


def silben(text: str) -> int:
    """Grobe Silbenzahl: Vokalgruppen zählen (Deutsch und Englisch)."""
    w = re.findall(r"[a-zäöüßéèáàíóú]+", text.lower())
    n = 0
    for wort in w:
        g = re.findall(r"[aeiouyäöüéèáàíóú]+", wort)
        k = len(g)
        if wort.endswith("e") and k > 1 and re.search(r"[^aeiouy]e$", wort) and not wort.endswith("le"):
            k -= 0  # deutsches End-e ist meist eine Silbe → nicht abziehen
        n += max(1, k)
    return n


def parse_lyrics(text: str, quelle: Optional[str] = None) -> Lyrics:
    """Erkennt das Format automatisch und liefert Zeilen mit (ggf. leeren) Zeiten."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    roh = [z for z in text.split("\n")]
    if not any(z.strip() for z in roh):
        return Lyrics([], "leer", quelle=quelle)

    # ---------- SRT
    if _SRT_TIME.search(text):
        zeilen, meta = [], {}
        # Keep source rows before joining subtitle text and sorting by time.
        for has_text, block in groupby(enumerate(roh, 1), key=lambda item: bool(item[1].strip())):
            if not has_text:
                continue
            first_row, first_line = next(block)
            b = "\n".join([first_line, *(line for _, line in block)])
            m = _SRT_TIME.search(b)
            if not m:
                continue
            g = [int(x) for x in m.groups()]
            t0 = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 10 ** len(m.group(4))
            t1 = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 10 ** len(m.group(8))
            inhalt = " ".join(l.strip() for l in b[m.end():].split("\n") if l.strip())
            inhalt = re.sub(r"<[^>]+>|\{\\[^}]*\}", "", inhalt)
            if inhalt:
                start = m.end()
                while start < len(b) and b[start].isspace():
                    start += 1
                row = first_row + b.count("\n", 0, start)
                zeilen.append(LyricLine(t0, t1, inhalt, srt_row=row))
        return Lyrics(sorted(zeilen, key=lambda z: z.start), "srt", meta, quelle)

    # ---------- LRC
    if sum(1 for z in roh if _LRC_TAG.match(z.strip())) >= 1:
        meta, eintraege, abschnitt = {}, [], None
        offset = 0.0
        for z in roh:
            s = z.strip()
            mm = _LRC_META.match(s)
            if mm:
                k, v = mm.group(1).lower(), mm.group(2).strip()
                meta[k] = v
                if k == "offset":
                    parsed_offset = parse_lrc_offset(v)
                    if parsed_offset is not None:
                        offset = parsed_offset
                continue
            sec = _section_name(s)
            if sec and not _LRC_TAG.match(s):
                abschnitt = sec
                continue
            tags = list(_LRC_TAG.finditer(s))
            if not tags:
                # Zeile ohne Zeitstempel zwischen „Anker“-Zeilen → Zeit wird interpoliert
                if s:
                    eintraege.append((None, s, abschnitt, []))
                continue
            inhalt = s[tags[-1].end():].strip() if tags else s
            woerter = [(_sek(a, b), "") for a, b in _LRC_WORD.findall(inhalt)]
            if woerter:
                teile = _LRC_WORD.split(inhalt)
                woerter = []
                for i in range(1, len(teile) - 2, 3):
                    woerter.append((_sek(teile[i], teile[i + 1]), teile[i + 2].strip()))
                inhalt = _LRC_WORD.sub("", inhalt).strip()
            # Abschnittsmarke direkt in der Zeile, z. B. [00:12.00][Chorus]
            sec2 = _section_name(inhalt)
            if sec2:
                abschnitt = sec2
                inhalt = ""
            for t in tags:
                t0 = max(0.0, _sek(t.group(1), t.group(2)) - offset)
                eintraege.append((t0, inhalt, abschnitt, woerter))
        geschaetzt = [e[0] is None for e in eintraege]
        if any(geschaetzt):
            # Gemischt: Reihenfolge der Datei behalten, fehlende Zeiten interpolieren
            zeiten = _interpoliere_anker([e[0] for e in eintraege], [e[1] for e in eintraege])
            eintraege = [(z, *e[1:]) for z, e in zip(zeiten, eintraege)]
        else:
            order = sorted(range(len(eintraege)), key=lambda i: eintraege[i][0])
            eintraege = [eintraege[i] for i in order]
            geschaetzt = [False] * len(eintraege)
        zeilen = []
        for i, (t0, inhalt, ab, woe) in enumerate(eintraege):
            if not inhalt:
                continue  # leere Zeitmarke = Instrumentalpause (beendet nur die Vorzeile)
            nxt = next((eintraege[j][0] for j in range(i + 1, len(eintraege))
                        if eintraege[j][0] > t0), None)
            zeilen.append(LyricLine(t0, _schaetze_ende(t0, nxt, inhalt), inhalt, ab, geschaetzt[i], woe))
        return Lyrics(zeilen, "lrc", meta, quelle)

    # ---------- Text mit groben Zeitangaben
    zeitzeilen = [z for z in roh if z.strip() and _PLAIN_TIME.match(z) and _PLAIN_TIME.match(z).group(4)]
    if len(zeitzeilen) >= max(2, 0.3 * sum(1 for z in roh if z.strip())):
        eintraege, abschnitt = [], None
        for z in roh:
            s = z.strip()
            if not s:
                continue
            sec = _section_name(s)
            if sec:
                abschnitt = sec
                continue
            m = _PLAIN_TIME.match(s)
            if m and m.group(4):
                hours, minutes, seconds, text = m.groups()
                t0 = int(hours or 0) * 3600 + _sek(minutes, seconds.replace(",", "."))
                eintraege.append([t0, text.strip(), abschnitt])
            elif eintraege:
                eintraege[-1][1] += " / " + s  # Folgezeile ohne Zeit anhängen
        eintraege.sort(key=lambda e: e[0])
        zeilen = []
        for i, (t0, inhalt, ab) in enumerate(eintraege):
            nxt = eintraege[i + 1][0] if i + 1 < len(eintraege) else None
            zeilen.append(LyricLine(t0, _schaetze_ende(t0, nxt, inhalt), inhalt, ab))
        return Lyrics(zeilen, "text_mit_zeiten", {}, quelle)

    # ---------- Reiner Text ohne Zeiten
    zeilen, abschnitt = [], None
    for z in roh:
        s = z.strip()
        if not s:
            continue
        sec = _section_name(s)
        if sec:
            abschnitt = sec
            continue
        zeilen.append(LyricLine(None, None, s, abschnitt, True))
    return Lyrics(zeilen, "text_ohne_zeiten", {}, quelle)


RAP_SILBEN_PRO_S = 4.0  # Annahme vor dem ersten / nach dem letzten Anker


def _interpoliere_anker(zeiten: list, texte: list) -> list[float]:
    """Füllt fehlende Zeiten (None) zwischen gesetzten Ankern proportional zur
    Silbenzahl. Vor dem ersten und nach dem letzten Anker wird mit einer
    mittleren Silbenrate geschätzt."""
    n = len(zeiten)
    syl = [max(1, silben(t)) if t else 0 for t in texte]
    anker = [i for i, z in enumerate(zeiten) if z is not None]
    out = list(zeiten)
    # zwischen zwei Ankern: Zeit des Ankers a bis b nach Silben aufteilen
    for a, b in zip(anker[:-1], anker[1:]):
        if b - a < 2:
            continue
        gesamt = sum(syl[a:b]) or 1
        kum = 0
        for i in range(a + 1, b):
            kum += syl[i - 1]
            out[i] = zeiten[a] + (zeiten[b] - zeiten[a]) * kum / gesamt
    # vor dem ersten Anker rückwärts
    if anker:
        t = zeiten[anker[0]]
        for i in range(anker[0] - 1, -1, -1):
            t -= syl[i] / RAP_SILBEN_PRO_S + 0.3
            out[i] = max(0.0, t)
        t = zeiten[anker[-1]]
        for i in range(anker[-1] + 1, n):
            t += syl[i - 1] / RAP_SILBEN_PRO_S + 0.3
            out[i] = t
    else:
        t = 0.0
        for i in range(n):
            out[i] = t
            t += syl[i] / RAP_SILBEN_PRO_S + 0.3
    return [float(x) for x in out]


def _schaetze_ende(t0: float, naechste: Optional[float], text: str) -> float:
    """Zeilenende: nächste Zeile – aber nicht länger, als man zum Singen braucht.
    So werden lange Instrumentalpausen nicht der Vorzeile zugeschlagen."""
    gesang = max(2.5, silben(text) / 2.2 + 1.0)  # großzügig: 2,2 Silben/s + 1 s
    if naechste is None:
        return t0 + gesang
    return min(naechste, t0 + gesang) if naechste > t0 else t0 + 0.5


def lade_lyrics(pfad: Path) -> Lyrics:
    pfad = Path(pfad)
    if not pfad.is_file():
        raise FileNotFoundError(f"Lyrics-Datei nicht gefunden: {pfad}")
    return parse_lyrics(_lies_datei(pfad), quelle=pfad.name)


def finde_passende_lyrics(audio: Path) -> Optional[Path]:
    """Sucht neben der Audiodatei nach gleichnamiger .lrc/.srt/.txt."""
    audio = Path(audio)
    for ext in (".lrc", ".srt", ".txt"):
        p = audio.with_suffix(ext)
        if p.is_file():
            return p
    return None


def verteile_ohne_zeiten(ly: Lyrics, gesang_aktiv: np.ndarray, zeiten: np.ndarray,
                         dauer: float) -> None:
    """Verteilt Zeilen ohne Zeitstempel proportional zur Silbenzahl über die
    Zeitabschnitte mit erkanntem Gesang (ohne Gesang: über den ganzen Song)."""
    zeilen = [z for z in ly.zeilen if z.start is None]
    if not zeilen:
        return
    aktiv = gesang_aktiv.astype(float)
    if aktiv.sum() < 0.05 * len(aktiv):
        aktiv = np.ones_like(aktiv)
        rand = int(0.05 * len(aktiv))
        aktiv[:rand] = 0
        aktiv[len(aktiv) - rand:] = 0
    kum = np.cumsum(aktiv)
    gesamt = kum[-1]
    gewichte = np.array([max(1, silben(z.text)) for z in zeilen], dtype=float)
    grenzen = np.concatenate([[0], np.cumsum(gewichte) / gewichte.sum() * gesamt])

    def zeit_bei(k):
        i = int(np.searchsorted(kum, k, side="left"))
        return float(zeiten[min(i, len(zeiten) - 1)])

    for z, a, b in zip(zeilen, grenzen[:-1], grenzen[1:]):
        z.start = zeit_bei(a + 0.5)
        z.ende = max(z.start + 0.5, min(zeit_bei(b), z.start + max(3.0, silben(z.text) / 2.2 + 1.5)))
        z.zeit_geschaetzt = True
        z.ende = min(z.ende, dauer)


# =========================================================================== #
# 2. TEXT-ANALYSE (Wortschatz-Heuristik)
# =========================================================================== #
# Einträge mit * am Ende = Präfix, sonst exaktes Wort. Deutsch + Englisch.
WORTSCHATZ = {
    "aggression": ["hass*", "wut*", "wütend*", "zorn*", "kampf*", "kämpf*", "krieg*", "blut*", "töte*",
                   "tot", "mord*", "waffe*", "knarre*", "schlag*", "fick*", "scheiß*", "scheis*", "fuck*",
                   "shit", "damn", "bitch*", "hate*", "fight*", "kill*", "war", "blood*", "gun*", "rage*",
                   "burn*", "brenn*", "zerstör*", "destroy*", "angst*", "feind*", "enemy", "attack*", "angriff*",
                   "gift*", "rache*", "revenge*", "schrei*", "scream*", "hölle", "hell"],
    "trauer": ["traurig*", "träne*", "wein*", "allein*", "einsam*", "schmerz*", "vermiss*", "verlor*",
               "verlier*", "kalt", "kälte", "leer", "leere", "sad*", "cry*", "tear*", "alone", "lonely",
               "pain*", "miss", "missing", "lost", "broken", "zerbroch*", "sterb*", "die", "dying", "grab*",
               "abschied*", "goodbye", "sorry", "regen", "rain*", "dunkel*", "dark*", "nie wieder", "never"],
    "liebe": ["lieb*", "herz*", "kuss", "küss*", "baby", "babe", "schatz*", "love*", "heart*", "kiss*",
              "darling", "honey", "zärtlich*", "umarm*", "hug*", "für immer", "forever", "together", "zusammen"],
    "freude": ["glück*", "froh*", "lach*", "tanz*", "party*", "feier*", "sonne*", "freu*", "happy", "dance*",
               "smile*", "sun", "sunshine", "shine*", "fun", "celebrat*", "spaß", "spass", "frei", "free*",
               "leben", "life", "alive", "lebendig*", "sommer*", "summer*", "jubel*", "yeah", "juhu"],
    "staerke": ["stark*", "king*", "queen*", "boss*", "geld*", "money", "cash*", "star", "stars", "star's", "stardom",
                "starred", "starring", "gewinn*", "win", "wins", "winner*", "winnin*", "rich", "richer", "richest",
                "riches", "richly", "richness", "reich", "best", "beste", "besten", "bester", "bestes", "bestem",
                "bestens", "bestsell*", "bestform", "bestzeit*", "bestleistung*", "champion*", "macht*", "power*",
                "erfolg*", "success*",
                "poppstar*", "popstar*", "superstar*", "legend*", "ikone*", "icon*", "nummer eins", "number one"],
    "provokation": ["sex*", "geil*", "nackt*", "körper*", "bett", "bette", "bettes", "betten", "bettchen*",
                    "bettdecke*", "bettlaken*", "bettkante*", "bettwäsche", "bettzeug", "bettgeschichte*", "sexy",
                    "naked", "body", "bed", "hure*", "slut*", "titten*", "arsch*", "ass", "kink*", "pussy*",
                    "schwanz*", "dick*", "porno*", "facesitting*"],
    "zweifel": ["warum", "wieso", "weshalb", "vielleicht", "why", "maybe", "frage*", "question*", "zweifel*",
                "doubt*", "weiß nicht", "don't know", "egal", "whatever", "irgendwie"],
}
THEMEN_NAMEN = {
    "aggression": "Aggression/Wut/Konflikt", "trauer": "Trauer/Verlust/Einsamkeit",
    "liebe": "Liebe/Zuneigung", "freude": "Freude/Feiern/Lebenslust",
    "staerke": "Stärke/Selbstbewusstsein/Status", "provokation": "Körperlichkeit/Provokation",
    "zweifel": "Zweifel/Fragen/Unsicherheit",
}
_POSITIV = {"liebe": 1.0, "freude": 1.0, "staerke": 0.6}
_NEGATIV = {"aggression": 0.8, "trauer": 1.0, "zweifel": 0.4}
_ERREGEND = {"aggression": 1.0, "freude": 0.7, "staerke": 0.6, "provokation": 0.6}

# Englische Einträge im WORTSCHATZ, die im Deutschen etwas ganz anderes heißen.
_NUR_ENGLISCH = {"war", "die", "hell"}
# Häufige Wörter, die es nur in einer der beiden Sprachen gibt (also nicht "in", "so", "was", "will").
_DEUTSCHE_WOERTER = set(
    "ich du er sie es wir ihr mich mir dich dir uns mein meine dein deine und oder aber nicht kein keine "
    "der das den dem des ein eine einen einem einer ist sind bin bist hab habe hast wird wenn wie wo "
    "auf aus bei mit von vom zu zum zur im für nach über noch nur auch schon hier heute".split())
_ENGLISCHE_WOERTER = set(
    "i i'm you he she it we they me my your his her our and or but not the a an is are were be been "
    "have has if when how where on out at with of to from for this that there here just don't can't".split())


def _normalisiere(s: str) -> str:
    return unicodedata.normalize("NFC", s.lower())


def _ist_deutsch(tokens: list[str]) -> bool:
    return sum(w in _DEUTSCHE_WOERTER for w in tokens) > sum(w in _ENGLISCHE_WOERTER for w in tokens)


def _treffer(text: str) -> dict:
    t = _normalisiere(text)
    tokens = re.findall(r"[a-zäöüß']+", t)
    if _ist_deutsch(tokens):
        tokens = [w for w in tokens if w not in _NUR_ENGLISCH]
    zaehl = {k: 0 for k in WORTSCHATZ}
    for kat, liste in WORTSCHATZ.items():
        for e in liste:
            if " " in e:  # Mehrwort-Ausdruck
                zaehl[kat] += t.count(e)
            elif e.endswith("*"):
                p = e[:-1]
                zaehl[kat] += sum(1 for w in tokens if w.startswith(p))
            else:
                zaehl[kat] += sum(1 for w in tokens if w == e)
    return zaehl


def analysiere_text(zeilen: list[LyricLine], dauer_gesungen: float,
                    hooks: set[str]) -> dict:
    text = " ".join(z.text for z in zeilen)
    woerter = re.findall(r"[A-Za-zÄÖÜäöüß']+", text)
    n_w = len(woerter)
    n_s = silben(text)
    treffer = _treffer(text)
    ausrufe = text.count("!")
    fragen = text.count("?")
    gross = sum(1 for w in woerter if len(w) > 2 and w.isupper()) / max(n_w, 1)
    toks = [_normalisiere(w) for w in woerter]
    ich = sum(t in ("ich", "mich", "mir", "mein", "meine", "i", "me", "my", "i'm") for t in toks)
    du = sum(t in ("du", "dich", "dir", "dein", "deine", "you", "your", "you're") for t in toks)
    wir = sum(t in ("wir", "uns", "unser", "unsere", "we", "us", "our") for t in toks)
    silbenrate = n_s / dauer_gesungen if dauer_gesungen > 0.5 else None

    pos = sum(treffer[k] * g for k, g in _POSITIV.items())
    neg = sum(treffer[k] * g for k, g in _NEGATIV.items())
    erreg = sum(treffer[k] * g for k, g in _ERREGEND.items())
    valenz = 0.5 + 0.5 * (pos - neg) / max(pos + neg, 2.0)
    erregung = (0.3 + 0.5 * _norm(erreg / max(n_w, 1) * 20, 0, 1.5)
                + 0.15 * _norm(ausrufe, 0, 3) + 0.15 * _norm(gross, 0, 0.5)
                + (0.15 * _norm(silbenrate, 2.5, 6.5) if silbenrate else 0))
    erregung = float(min(1.0, erregung))

    themen = [THEMEN_NAMEN[k] for k, v in sorted(treffer.items(), key=lambda kv: -kv[1]) if v > 0][:3]
    hook_zeilen = [z.text for z in zeilen if _schluessel(z.text) in hooks]
    if du > ich and du > wir:
        perspektive = "richtet sich an ein Gegenüber (du/you)"
    elif wir > ich:
        perspektive = "kollektiv (wir) – Gemeinschaft, Mitsingen"
    elif ich > 0:
        perspektive = "Ich-Perspektive – persönlich, bekennend"
    else:
        perspektive = "erzählend/unpersönlich"

    vortrag = None
    if silbenrate is not None:
        vortrag = _stufe(silbenrate, [
            (1.5, "sehr wenige Silben – lang gehaltene Töne, getragen"),
            (3.0, "gesangstypische Textdichte"),
            (4.5, "dichte Textfolge – Sprechgesang oder schnelles Singen"),
            (6.5, "sehr dichter Text – Rap-typisch"),
            (np.inf, "extrem schnelle Silbenfolge – Double-Time-Rap"),
        ])[0]

    return {"woerter": n_w, "silben": n_s, "silben_pro_s": silbenrate, "treffer": treffer,
            "themen": themen, "valenz": float(valenz), "erregung": erregung,
            "ausrufe": ausrufe, "fragen": fragen, "grossschrift_anteil": gross,
            "perspektive": perspektive, "hook_zeilen": hook_zeilen, "vortragsdichte": vortrag}


def _schluessel(text: str) -> str:
    return re.sub(r"[^a-zäöüß0-9 ]", "", _normalisiere(text)).strip()


def finde_hooks(ly: Lyrics) -> dict[str, int]:
    zaehl = {}
    for z in ly.zeilen:
        k = _schluessel(z.text)
        if len(k) >= 4:
            zaehl[k] = zaehl.get(k, 0) + 1
    return {k: v for k, v in zaehl.items() if v >= 2}


def beschreibe_text_wirkung(t: dict) -> str:
    v, e = t["valenz"], t["erregung"]
    if not t["woerter"]:
        return "kein Text"
    if e >= 0.6 and v < 0.45:
        return "aufgeladen-negativ: wütend, konfrontativ, provokant"
    if e >= 0.6 and v >= 0.55:
        return "aufgeladen-positiv: feiernd, selbstbewusst, euphorisch"
    if e >= 0.6:
        return "energisch und provokant, emotional ambivalent"
    if v < 0.4:
        return "nachdenklich-negativ: traurig, verletzlich, resigniert"
    if v > 0.6:
        return "ruhig-positiv: zärtlich, zufrieden, hoffnungsvoll"
    return "neutral bis erzählend"


# =========================================================================== #
# 3. GESANGSANALYSE
# =========================================================================== #
STIMMLAGEN = [
    # obere Grenze Hz, Name, Beschreibung
    (98,   "tiefer Bass", "sehr tief, sonor, grollend"),
    (131,  "Bass/Bariton", "tief, dunkel, voll"),
    (175,  "Bariton/tiefer Tenor", "warme, tiefe Mittellage (tiefe Männer- oder sehr tiefe Frauenstimme)"),
    (233,  "Tenor/Alt", "mittlere Lage – Tenor bzw. tiefe Frauenstimme"),
    (311,  "hoher Tenor/Mezzosopran", "helle Mittellage"),
    (440,  "Sopran", "hohe, helle Lage"),
    (np.inf, "sehr hoher Sopran/Kopfstimme", "sehr hoch – Kopfstimme, Falsett oder Pfeifregister"),
]


@dataclass
class GesangsKurven:
    """Frame-Kurven (gleiches Raster wie die übrigen Features)."""
    f0: np.ndarray            # Hz, NaN wenn stimmlos
    stimmhaft: np.ndarray     # 0..1 (pYIN)
    stimmband_anteil: np.ndarray  # harmonische Energie 250–4000 Hz / gesamt-harmonisch
    silbenmodulation: np.ndarray  # 0..1: Anteil 3–8 Hz-Modulation im Stimmband
    praesenz: np.ndarray      # 0..1 kombinierter Score
    aktiv: np.ndarray         # bool, geglättet
    stimmband_db: np.ndarray  # harmonischer Pegel im Stimmband (dB, relativ)
    neigung_db: np.ndarray    # Energie 2–4 kHz minus 300–1000 Hz (Druck/Präsenz)
    rauheit: np.ndarray       # perkussiv/(harm+perk) im Stimmband: Hauch, Rauheit
    referenz: dict = field(default_factory=dict)


def gesangs_kurven(m) -> GesangsKurven:
    """m ist ein semantics._Messungen-Objekt (stft_h, S-Bänder, rms …)."""
    sr, hop, T = m.sr, m.hop, m.T
    freqs = m.freqs

    # --- harmonischer Anteil im Stimmband
    Hp = np.abs(m.stft_h[:, :T]) ** 2
    vb = (freqs >= 250) & (freqs <= 4000)
    h_vb = Hp[vb].sum(axis=0)
    h_all = Hp[freqs >= 150].sum(axis=0) + EPS  # ohne Bass/808, die sonst alles überdecken
    stimmband_anteil = h_vb / h_all
    stimmband_db = _db(h_vb)

    # --- Formant-Neigung (gesamtes Spektrum)
    neigung = _db(m.e_2k_4k) - _db(m.e_300_1k)

    # --- Rauheit/Hauchigkeit im Stimmband
    rauheit = m.vb_p / (m.vb_p + m.vb_h + EPS)

    # --- Silbenrhythmus: Modulation der Stimmband-Hüllkurve bei 3–8 Hz
    fr = sr / hop
    env = _db(m.vb_h + m.vb_p)
    env = env - np.median(env)
    win = int(round(2.0 * fr))
    step = max(1, int(round(0.25 * fr)))
    mod = np.zeros(T)
    if T > win:
        fft_f = np.fft.rfftfreq(win, d=1 / fr)
        band = (fft_f >= 3) & (fft_f <= 8)
        breit = (fft_f >= 0.5) & (fft_f <= min(20, fr / 2))
        han = np.hanning(win)
        mitten, werte = [], []
        for a in range(0, T - win, step):
            seg = env[a:a + win]
            seg = (seg - seg.mean()) * han
            p = np.abs(np.fft.rfft(seg)) ** 2
            werte.append(p[band].sum() / (p[breit].sum() + EPS))
            mitten.append(a + win // 2)
        if mitten:
            mod = np.interp(np.arange(T), mitten, werte)

    # --- Grundfrequenz mit pYIN auf dem harmonischen Signal (11 kHz reicht)
    # Harmonischer Anteil ohne Tiefbass (< 150 Hz): sonst „hört“ pYIN nur die Bassline
    H_hp = m.stft_h.copy()
    H_hp[freqs < 150] = 0
    y_h = librosa.istft(H_hp, hop_length=hop, length=len(m.y))
    sr_v = 11025
    y_v = librosa.resample(y_h, orig_sr=sr, target_sr=sr_v)
    hop_v = max(64, int(round(hop * sr_v / sr)))
    f0, _, vprob = librosa.pyin(y_v, fmin=80, fmax=1000, sr=sr_v, frame_length=1024,
                                hop_length=hop_v, center=True)
    t_v = librosa.times_like(vprob, sr=sr_v, hop_length=hop_v)
    idx = np.clip(np.searchsorted(t_v, m.times), 0, len(t_v) - 1)
    f0 = f0[idx]
    vprob = np.nan_to_num(vprob[idx])

    # --- Präsenz-Score
    # Gewichtung an Pop/Rap-Produktionen geeicht: Silbenrhythmus ist das robusteste
    # Stimm-Merkmal im vollen Mix, Stimmhaftigkeit und Stimmband-Anteil stützen es.
    praesenz = (0.50 * np.clip((mod - 0.30) / 0.30, 0, 1)
                + 0.25 * np.clip((vprob - 0.05) / 0.35, 0, 1)
                + 0.25 * np.clip((stimmband_anteil - 0.40) / 0.40, 0, 1))
    # leise Stellen können keine Stimme tragen
    praesenz *= np.clip((m.rms_db + 50) / 15, 0, 1)
    k = max(1, int(round(0.5 * fr)))
    praesenz = np.convolve(praesenz, np.ones(k) / k, mode="same")
    aktiv = praesenz >= 0.40
    # kurze Lücken schließen / kurze Inseln entfernen (0,3 s)
    aktiv = _morph(aktiv, int(round(0.3 * fr)))

    f0 = np.where(aktiv & (vprob > 0.3), f0, np.nan)
    ref = {
        "stimmband_db_median": float(np.median(stimmband_db[aktiv])) if aktiv.any() else float(np.median(stimmband_db)),
        "neigung_median": float(np.median(neigung[aktiv])) if aktiv.any() else float(np.median(neigung)),
        "f0_median": float(np.nanmedian(f0)) if np.isfinite(f0).any() else None,
    }
    return GesangsKurven(f0, vprob, stimmband_anteil, mod, praesenz, aktiv,
                         stimmband_db, neigung, rauheit, ref)


def _morph(b: np.ndarray, k: int) -> np.ndarray:
    """Schließt Lücken < k Frames und entfernt Inseln < k Frames."""
    if k <= 1:
        return b
    b = b.copy()
    for wert in (False, True):  # erst Lücken (False) füllen, dann Inseln (True) löschen
        i = 0
        while i < len(b):
            if b[i] == wert:
                j = i
                while j < len(b) and b[j] == wert:
                    j += 1
                if j - i < k and i > 0 and j < len(b):
                    b[i:j] = not wert
                i = j
            else:
                i += 1
    return b


def _laeufe(maske: np.ndarray) -> list[tuple[int, int]]:
    out, i = [], 0
    while i < len(maske):
        if maske[i]:
            j = i
            while j < len(maske) and maske[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def messe_gesang(g: GesangsKurven, sl: slice, fr: float) -> dict:
    """Messwerte für einen Abschnitt."""
    akt = g.aktiv[sl]
    anteil = float(akt.mean()) if akt.size else 0.0
    f0 = g.f0[sl]
    gueltig = np.isfinite(f0)
    res = {"praesenz_score": float(g.praesenz[sl].mean()), "gesangsanteil": anteil,
           "f0_median": None, "f0_p10": None, "f0_p90": None, "ambitus_st": None,
           "tonwechsel_cent": None, "legato_anteil": None, "vibrato_anteil": None,
           "pegel_rel_db": None, "neigung_db": None, "rauheit": None,
           "silbenmodulation": float(g.silbenmodulation[sl][akt].mean()) if akt.any() else None}
    if akt.any():
        res["pegel_rel_db"] = float(np.median(g.stimmband_db[sl][akt]) - g.referenz["stimmband_db_median"])
        res["neigung_db"] = float(np.median(g.neigung_db[sl][akt]))
        res["rauheit"] = float(np.median(g.rauheit[sl][akt]))
    if gueltig.sum() >= 10:
        f = f0[gueltig]
        res["f0_median"] = float(np.median(f))
        res["f0_p10"], res["f0_p90"] = float(np.percentile(f, 10)), float(np.percentile(f, 90))
        res["ambitus_st"] = float(12 * np.log2(res["f0_p90"] / res["f0_p10"]))
        cents = 1200 * np.log2(np.where(gueltig, f0, np.nan) / 440.0)
        d = np.abs(np.diff(cents))
        d = d[np.isfinite(d)]
        res["tonwechsel_cent"] = float(np.median(d)) if d.size else None
        laeufe = _laeufe(gueltig)
        lang = [(a, b) for a, b in laeufe if (b - a) / fr >= 0.35]
        res["legato_anteil"] = float(sum(b - a for a, b in lang) / max(gueltig.sum(), 1))
        # Vibrato: 4–8 Hz-Schwingung der Tonhöhe mit 15–150 Cent Tiefe in Läufen ≥ 0,5 s
        vib, gepr = 0, 0
        for a, b in laeufe:
            if (b - a) / fr < 0.5:
                continue
            c = cents[a:b]
            c = c - np.polyval(np.polyfit(np.arange(len(c)), c, 1), np.arange(len(c)))
            p = np.abs(np.fft.rfft(c * np.hanning(len(c)))) ** 2
            fq = np.fft.rfftfreq(len(c), d=1 / fr)
            band = (fq >= 4) & (fq <= 8)
            gepr += 1
            tiefe = 2 * np.std(c)
            if band.any() and p[band].max() > 0.5 * p[1:].max() and 15 <= tiefe <= 150:
                vib += 1
        res["vibrato_anteil"] = vib / gepr if gepr else None
    return res


def beschreibe_stimmlage(f0: float) -> tuple[str, str]:
    name, text = _stufe(f0, STIMMLAGEN)
    return name, text


def beschreibe_gesang(g: dict, f0_song: Optional[float], hat_text: bool) -> dict:
    """if/else-Regeln: Messwerte → Stimmlage, Stil, Intensität, Gesamtsatz."""
    if g["gesangsanteil"] < 0.15 and not hat_text:
        return {"vorhanden": False, "gesangs_charakter": "Kein Gesang erkannt – instrumentaler Abschnitt.",
                "praesenz": "keine Stimme erkennbar"}

    if g["gesangsanteil"] < 0.15:
        return {"vorhanden": True,
                "gesangs_charakter": "Gesang laut Lyrics vorhanden, akustisch aber kaum messbar "
                                     "(Stimme tief im Mix, sehr kurz oder Zeitstempel ungenau).",
                "praesenz": "Stimme nur laut Lyrics", "messwerte": {"gesangsanteil": _r(g["gesangsanteil"])}}

    praesenz = _stufe(g["gesangsanteil"], [
        (0.15, "Stimme kaum oder nur vereinzelt (Ad-libs, Einwürfe)"),
        (0.40, "Stimme zeitweise präsent"),
        (0.70, "Stimme über weite Strecken präsent"),
        (np.inf, "Stimme durchgehend im Vordergrund"),
    ])[0]

    # ---- Stimmlage
    if g["f0_median"]:
        lage, lage_text = beschreibe_stimmlage(g["f0_median"])
        note = librosa.hz_to_note(g["f0_median"], unicode=False)
        relativ = None
        if f0_song:
            st = 12 * np.log2(g["f0_median"] / f0_song)
            relativ = _stufe(st, [(-3, "tiefer als sonst in diesem Song"), (-1, "etwas tiefer als sonst"),
                                  (1, "in der gewohnten Lage"), (3, "etwas höher als sonst"),
                                  (np.inf, "deutlich höher als sonst – gesteigerte Dringlichkeit")])[0]
    else:
        lage, lage_text, note, relativ = "unbestimmt", "Tonhöhe nicht verlässlich messbar", None, None

    # ---- Sprechartig oder gesungen?
    sprech = False
    if g["tonwechsel_cent"] is not None and g["legato_anteil"] is not None:
        sprech = (g["legato_anteil"] < 0.30) or (g["tonwechsel_cent"] > 35)
    elif g["silbenmodulation"] is not None:
        sprech = g["silbenmodulation"] > 0.35
    if g["silbenmodulation"] is not None and g["silbenmodulation"] > 0.45:
        sprech = True

    pegel = g["pegel_rel_db"] if g["pegel_rel_db"] is not None else 0.0
    neigung = g["neigung_db"] if g["neigung_db"] is not None else -10.0
    rau = g["rauheit"] if g["rauheit"] is not None else 0.3
    hoch = g["f0_median"] is not None and f0_song is not None and g["f0_median"] > f0_song * 1.12
    laut = pegel > 2.5
    leise = pegel < -4
    druck = neigung > -6
    rauh = rau > 0.45

    # ---- Stil (klare if/else-Kette)
    if sprech:
        if laut and (druck or rauh):
            stil = "aggressiver Shouting-Stil – druckvoller, angriffslustiger Rap"
        elif leise and rauh:
            stil = "intimes Flüstern/Raunen – gehauchter Sprechgesang"
        elif leise:
            stil = "sanfter, lässiger Sprechgesang"
        elif druck:
            stil = "selbstbewusster, präsenter Rap mit Biss"
        else:
            stil = "rhythmischer Rap/Sprechgesang"
    else:
        if laut and hoch and druck:
            stil = "kraftvoller, emotionaler Belting-Gesang"
        elif laut and rauh:
            stil = "rauer, schreiender Gesang (Shouting/Screaming)"
        elif leise and rauh:
            stil = "intimes Flüstern – gehauchter, sehr naher Gesang"
        elif leise:
            stil = "sanfter, zurückhaltender Gesang"
        elif g["vibrato_anteil"] and g["vibrato_anteil"] > 0.3:
            stil = "getragener, ausdrucksvoller Gesang mit Vibrato"
        elif druck:
            stil = "klarer, präsenter Gesang"
        else:
            stil = "weicher, melodischer Gesang"

    # ---- emotionale Intensität 0..1
    teile = [_norm(pegel, -8, 6), _norm(neigung, -16, 0), _norm(rau, 0.2, 0.6)]
    if g["f0_median"] and f0_song:
        teile.append(_norm(12 * np.log2(g["f0_median"] / f0_song), -3, 7))
    if g["ambitus_st"] is not None:
        teile.append(_norm(g["ambitus_st"], 3, 14))
    intens = float(np.mean(teile))
    intens_text = _stufe(intens, [
        (0.25, "zurückhaltend, ruhig"),
        (0.45, "gefühlvoll, kontrolliert"),
        (0.60, "eindringlich, engagiert"),
        (0.75, "sehr intensiv, leidenschaftlich"),
        (np.inf, "maximale emotionale Dringlichkeit"),
    ])[0]

    ambitus = None
    if g["ambitus_st"] is not None:
        ambitus = _stufe(g["ambitus_st"], [
            (4, "sehr enger Tonumfang – monoton, sprechnah"),
            (8, "enger Tonumfang"),
            (12, "mittlerer Tonumfang"),
            (19, "großer Tonumfang (über eine Oktave)"),
            (np.inf, "sehr großer Tonumfang – virtuose Sprünge"),
        ])[0]
    klang = []
    if rauh:
        klang.append("rau/hauchig")
    if druck:
        klang.append("präsent und nach vorn gerichtet")
    elif neigung < -14:
        klang.append("weich und dunkel timbriert")
    if g["vibrato_anteil"] and g["vibrato_anteil"] > 0.3:
        klang.append("mit Vibrato")

    lage_satz = lage[0].upper() + lage[1:] if lage != "unbestimmt" else "Stimme"
    satz = f"{lage_satz}{f' (um {note})' if note else ''}, {stil} – {intens_text}"
    if relativ and relativ != "in der gewohnten Lage":
        satz += f"; {relativ}"
    return {
        "vorhanden": True,
        "gesangs_charakter": satz + ".",
        "praesenz": praesenz,
        "stimmlage": {"name": lage, "beschreibung": lage_text, "mittlerer_ton": note,
                      "relativ_im_song": relativ},
        "vortragsart": "sprechnah (Rap/Sprechgesang)" if sprech else "gesungen (Tonhöhen gehalten)",
        "stil": stil,
        "emotionale_intensitaet": {"wert_0_1": _r(intens), "beschreibung": intens_text},
        "tonumfang": ambitus,
        "klangfarbe": ", ".join(klang) if klang else "neutral",
        "messwerte": {
            "gesangsanteil": _r(g["gesangsanteil"]), "praesenz_score": _r(g["praesenz_score"]),
            "f0_median_hz": _r(g["f0_median"], 1), "f0_p10_hz": _r(g["f0_p10"], 1),
            "f0_p90_hz": _r(g["f0_p90"], 1), "ambitus_halbtoene": _r(g["ambitus_st"], 1),
            "tonhoehen_aenderung_cent_pro_frame": _r(g["tonwechsel_cent"], 1),
            "legato_anteil": _r(g["legato_anteil"]), "vibrato_anteil": _r(g["vibrato_anteil"]),
            "stimmband_pegel_rel_db": _r(g["pegel_rel_db"], 1),
            "formant_neigung_db": _r(g["neigung_db"], 1), "rauheit_0_1": _r(g["rauheit"]),
            "silbenmodulation_0_1": _r(g["silbenmodulation"]),
        },
        "hinweis": "Ohne Quellentrennung geschätzt – Instrumente im Stimmbereich können die Werte beeinflussen.",
    }


# =========================================================================== #
# 4. TEXT-MUSIK-SYNERGIE
# =========================================================================== #
def text_musik_synergie(musik_valenz: float, musik_erregung: float,
                        gesang: dict, text: Optional[dict], rolle: str,
                        tempo: float) -> dict:
    """Vergleicht, was Musik, Stimme und Text jeweils ausdrücken."""
    hat_gesang = gesang.get("vorhanden", False)
    hat_text = bool(text and text["woerter"])
    g_int = gesang.get("emotionale_intensitaet", {}).get("wert_0_1") or 0.0
    aspekte = []

    if not hat_gesang and not hat_text:
        return {"beschreibung": "Instrumentaler Abschnitt – die Musik trägt die Emotion allein.",
                "einzelaspekte": [], "uebereinstimmung_0_1": None}

    m_hoch, m_ruhig = musik_erregung >= 0.6, musik_erregung < 0.42
    m_pos, m_neg = musik_valenz >= 0.55, musik_valenz < 0.45

    if hat_text:
        t_hoch, t_ruhig = text["erregung"] >= 0.6, text["erregung"] < 0.42
        t_pos, t_neg = text["valenz"] >= 0.58, text["valenz"] < 0.42
        agg = text["treffer"].get("aggression", 0) > 0

        # ---- Hauptregel (if/else)
        if m_hoch and t_hoch and agg:
            haupt = "Musik unterstreicht die Aggressivität des Textes – Beat und Worte schlagen in dieselbe Kerbe."
        elif m_hoch and t_hoch and t_pos:
            haupt = "Musik und Text feiern gemeinsam – euphorische Einheit, Party- oder Hymnen-Moment."
        elif m_hoch and t_hoch:
            haupt = "Hochenergetische Musik und aufgeladener Text verstärken sich gegenseitig."
        elif m_hoch and t_neg:
            haupt = ("Kontrast: energiereiche, tanzbare Musik trägt einen traurigen oder bitteren Text – "
                     "bittersüß, trotzig oder ironisch („Sad Banger“).")
        elif m_ruhig and g_int >= 0.6:
            haupt = "Starke emotionale Spannung zwischen ruhigem Fundament und expressivem Gesang."
        elif m_ruhig and t_neg:
            haupt = "Musik und Text verstärken gemeinsam die Melancholie – ruhig, verletzlich, nach innen gekehrt."
        elif m_ruhig and t_pos:
            haupt = "Ruhige Musik und zärtlicher Text – intime, warme Stimmung."
        elif m_ruhig and t_hoch:
            haupt = "Kontrast: zurückhaltende Musik lässt dem aufgeladenen Text den Vortritt – die Worte stehen im Zentrum."
        elif m_neg and t_pos:
            haupt = "Kontrast: dunkle Musik zu hoffnungsvollem Text – sehnsuchtsvoll oder doppelbödig."
        elif m_pos and t_neg:
            haupt = "Kontrast: helle, freundliche Musik zu negativem Text – ironische Distanz oder Galgenhumor."
        else:
            haupt = "Musik und Text wirken weitgehend im Einklang, ohne starke Zuspitzung."

        # ---- Zusatzbeobachtungen
        if text["hook_zeilen"] and "Refrain" in rolle:
            aspekte.append("Hook: Die wiederholte Textzeile fällt mit dem energiereichsten, "
                           "wiederkehrenden Teil zusammen – Mitsing-Moment.")
        elif text["hook_zeilen"]:
            aspekte.append("Enthält eine wiederkehrende Textzeile (Hook/Refrainzeile).")
        if text["silben_pro_s"] and text["silben_pro_s"] > 4.5 and tempo >= 120:
            aspekte.append("Schnelle Textdichte passt zum treibenden Beat – maximaler Vorwärtsdrang.")
        elif text["silben_pro_s"] and text["silben_pro_s"] > 4.5:
            aspekte.append("Dichter Textvortrag über ruhigerem Beat – die Stimme übernimmt die rhythmische Führung.")
        elif text["silben_pro_s"] and text["silben_pro_s"] < 1.8 and m_hoch:
            aspekte.append("Wenige, lang gehaltene Worte über energiereicher Musik – hymnisch, raumgreifend.")
        if text["treffer"].get("provokation", 0) > 0 and m_hoch:
            aspekte.append("Provokante, körperliche Bildsprache trifft auf druckvolle Musik – selbstbewusst-herausfordernd.")
        if text["treffer"].get("staerke", 0) > 0 and (m_hoch or g_int > 0.55):
            aspekte.append("Selbstbewusste Status-/Stärke-Aussagen werden durch die Energie gestützt.")
        if text["fragen"] > 0 and m_ruhig:
            aspekte.append("Fragen im Text bei ruhiger Musik – suchend, offen, nachdenklich.")
        if not hat_gesang:
            aspekte.append("Text vorhanden, Stimme aber kaum messbar – evtl. leise gemischt oder Zeitstempel ungenau.")
        if hat_gesang and g_int >= 0.65 and t_hoch:
            aspekte.append("Intensiver Gesang und aufgeladener Text – maximale Ausdruckskraft.")
        elif hat_gesang and g_int < 0.3 and t_hoch:
            aspekte.append("Aufgeladener Text wird bewusst kühl/lässig vorgetragen – Understatement.")
        ueber = 1 - (abs(musik_erregung - text["erregung"]) + abs(musik_valenz - text["valenz"])) / 2
    else:
        # Gesang ohne Text
        if m_ruhig and g_int >= 0.6:
            haupt = "Starke emotionale Spannung zwischen ruhigem Fundament und expressivem Gesang (Text unbekannt)."
        elif m_hoch and g_int >= 0.6:
            haupt = "Intensiver Gesang und energiereiche Musik ziehen an einem Strang (Text unbekannt)."
        elif m_hoch and g_int < 0.3:
            haupt = "Lässiger, zurückgenommener Vortrag über energiereicher Musik – cooler Kontrast (Text unbekannt)."
        else:
            haupt = "Gesang und Musik wirken im Einklang (kein Text zugeordnet)."
        aspekte.append("Gesang erkannt, aber kein Text zugeordnet – evtl. Ad-libs, Vokalisen, Chor oder fehlende Lyrics.")
        ueber = None

    return {"beschreibung": haupt, "einzelaspekte": aspekte,
            "uebereinstimmung_0_1": _r(ueber) if ueber is not None else None}


# =========================================================================== #
# 5. ZUORDNUNG ZU SEGMENTEN
# =========================================================================== #
def zeilen_im_segment(ly: Optional[Lyrics], t0: float, t1: float) -> list[tuple[LyricLine, float]]:
    """Alle Zeilen, die das Segment überlappen, mit Anteil im Segment."""
    if ly is None:
        return []
    out = []
    for z in ly.zeilen:
        if z.start is None:
            continue
        a, b = z.start, max(z.ende or z.start + 1, z.start + 0.1)
        ov = min(b, t1) - max(a, t0)
        if ov > 0.05:
            out.append((z, ov / (b - a)))
    return out


def lyrics_feld(ly: Optional[Lyrics], zeilen: list[tuple[LyricLine, float]],
                hooks: dict[str, int], gesang_vorhanden: bool) -> tuple[str, list]:
    """Erzeugt den Text für 'gesungene_lyrics' + Detailliste."""
    if ly is None or ly.leer:
        if gesang_vorhanden:
            return "(keine Lyrics geladen – Gesang erkannt)", []
        return "(keine Lyrics geladen – instrumental)", []
    if not zeilen:
        if gesang_vorhanden:
            return "(kein Text zugeordnet – evtl. Ad-libs, Vokalisen oder Lücke in den Lyrics)", []
        return "(instrumental – kein Text in diesem Abschnitt)", []
    texte = []
    detail = []
    for z, anteil in zeilen:
        t = z.text if anteil >= 0.5 else f"{z.text} (angeschnitten)"
        texte.append(t)
        detail.append({"zeit": _mmss(z.start), "zeit_s": _r(z.start, 2), "ende_s": _r(z.ende, 2),
                       "text": z.text, "abschnitt_laut_lyrics": z.abschnitt,
                       "anteil_im_segment": _r(anteil),
                       "zeit_geschaetzt": z.zeit_geschaetzt,
                       "wiederholungen_im_song": hooks.get(_schluessel(z.text), 1)})
    return " / ".join(texte), detail
