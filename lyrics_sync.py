"""
lyrics_sync.py – Hilfsfunktionen für den Lyrics-Tab (ohne GUI):
Künstler/Titel-Erkennung, lrclib.net-Abfrage, LRC-Zeitstempel, Zeilenzuordnung.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

import vocals as voc

LRCLIB = "https://lrclib.net"
MAX_LENGTH_DIFF = 8  # Sekunden; weiter weg ist es vermutlich eine andere Version
USER_AGENT = "Hoerbild/2.0 (https://github.com/clean09/hoerbild)"

TAG_RE = re.compile(r"\[(\d{1,3}):(\d{1,2}(?:[.:]\d{1,3})?)\]")
WORD_RE = re.compile(r"<(\d{1,3}):(\d{1,2}(?:[.:]\d{1,3})?)>")
LEAD_TAGS_RE = re.compile(r"^\s*(?:\[\d{1,3}:\d{1,2}(?:[.:]\d{1,3})?\]\s*)+")
# "01 - Song", "1. Song" und "01 Song", aber nicht "99 Luftballons": eine Zahl ohne
# Trennzeichen und ohne führende Null kann zum Titel oder Künstler gehören.
TRACK_NO_RE = re.compile(r"^\s*(?:\d{1,3}\s*[-–—._)]+|0\d{1,2})\s+(?=\S)")
_GENERIC_DIRS = {"music", "musik", "downloads", "desktop", "audio", "songs",
                 "mp3", "users", "documents", "dokumente", "eigene musik"}


# --------------------------------------------------------------------------- #
# Künstler / Titel
# --------------------------------------------------------------------------- #
def clean_title(s: str) -> str:
    s = s or ""
    s = TRACK_NO_RE.sub("", s)
    s = re.sub(r"[\(\[]\s*(?:prod\.?|produced)\s+by\b[^\)\]]*[\)\]]", "", s, flags=re.I)
    s = re.sub(r"\s*\b(?:prod\.?|produced)\s+by\b.*$", "", s, flags=re.I)
    s = re.sub(r"[\(\[]\s*(?:feat|ft|featuring)\b\.?[^\)\]]*[\)\]]", "", s, flags=re.I)
    s = re.sub(r"\s+\b(?:feat|ft|featuring)\.\s.*$", "", s, flags=re.I)
    s = re.sub(
        r"[\(\[]\s*(?:official\s+music\s+(?:audio|video)|(?:official|offizielles?|lyrics?|audio|visualizer|hd|4k|video)(?:\s+(?:official|offizielles?|lyrics?|audio|visualizer|hd|4k|video))*"
        r")\s*[\)\]]",
        "", s, flags=re.I)
    s = re.sub(r"\[[^\]]*\]", "", s)
    return re.sub(r"\s{2,}", " ", s).strip(" -_.")


def _from_tags(path: Path) -> tuple[str, str]:
    try:
        import mutagen  # type: ignore
        f = mutagen.File(str(path), easy=True)
        if f is None or not f.tags:
            return "", ""
        a = (f.tags.get("artist") or f.tags.get("albumartist") or [""])[0]
        t = (f.tags.get("title") or [""])[0]
        return str(a).strip(), str(t).strip()
    except Exception:  # noqa: BLE001
        return "", ""


def guess_meta(path) -> tuple[str, str, dict]:
    """Liefert (Künstler, Titel, info). info['tags'] = rohe Tag-Werte (Künstler, Titel)."""
    p = Path(path)
    ta, tt = _from_tags(p)
    info = {"tags": (ta, tt)}
    artist, title = "", ""
    stem = TRACK_NO_RE.sub("", p.stem)
    m = re.match(r"^(.+?)\s+[-–—]\s+(.+)$", stem)
    if m:
        artist, title = m.group(1).strip(), m.group(2).strip()
    else:
        title = p.stem
        album = p.parent
        gp = album.parent.name if album.parent != album else ""
        if (album.name.lower() not in _GENERIC_DIRS and gp and gp.lower() not in _GENERIC_DIRS   ):
            artist = gp
        else:
            am = re.match(r"^(.+?)\s+[-–—]\s+.+$", album.name)
            artist = am.group(1).strip() if am else ""
    if ta:
        artist = ta
    if tt:
        title = tt
    return artist.strip(), clean_title(title), info


# --------------------------------------------------------------------------- #
# lrclib.net
# --------------------------------------------------------------------------- #
def _http_json(path: str, params: dict):
    url = f"{LRCLIB}{path}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def lrclib_lookup(artist: str, title: str, duration: Optional[float] = None):
    """Gibt (lrc_text, info) zurück oder None (kein Treffer mit syncedLyrics).
    info["laenge_passt"] ist False, wenn der Treffer eine andere Länge hat als der
    Song, und None, wenn eine der beiden Längen fehlt.
    Netzwerkfehler (URLError, TimeoutError, …) werden weitergereicht."""
    base = {"artist_name": artist, "track_name": title}
    params = dict(base)
    if duration and duration > 0:
        params["duration"] = int(round(duration))
    try:
        d = _http_json("/api/get", params)
        if isinstance(d, dict) and (d.get("syncedLyrics") or "").strip():
            return d["syncedLyrics"], _info(d, duration)
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
    res = _http_json("/api/search", base)
    cands = [r for r in (res or []) if isinstance(r, dict)
             and (r.get("syncedLyrics") or "").strip()]
    if not cands:
        return None
    if duration and duration > 0:
        def key(r):
            diff = _length_diff(r, duration)
            return 1e9 if diff is None else diff
        cands.sort(key=key)
    best = cands[0]
    return best["syncedLyrics"], _info(best, duration)


def _length_diff(d: dict, duration: Optional[float]) -> Optional[float]:
    """Abstand zur Songlänge in Sekunden; None, wenn eine der beiden Längen fehlt."""
    length = d.get("duration")
    if not isinstance(length, (int, float)) or length <= 0:
        return None
    if not duration or duration <= 0:
        return None
    return abs(float(length) - duration)


def _info(d: dict, duration: Optional[float]) -> dict:
    diff = _length_diff(d, duration)
    return {"artist": d.get("artistName"), "title": d.get("trackName"),
            "duration": d.get("duration"), "song_duration": duration,
            "laenge_passt": None if diff is None else diff <= MAX_LENGTH_DIFF}


def length_warning(info: dict) -> Optional[str]:
    """Hinweis für den Nutzer, wenn die Lyrics zu einer anderen Version gehören."""
    if info["laenge_passt"] is not False:
        return None
    return (f"Gefundene Lyrics gehören zu einer Version mit {voc._mmss(info['duration'])}, "
            f"dein Song hat {voc._mmss(info['song_duration'])}. "
            "Die Zeiten passen vermutlich nicht.")


# --------------------------------------------------------------------------- #
# LRC-Zeitstempel im Text
# --------------------------------------------------------------------------- #
def fmt_tag(t: float, bracket="[]") -> str:
    cs = max(0, int(round(t * 100)))
    return f"{bracket[0]}{cs // 6000:02d}:{(cs % 6000) / 100:05.2f}{bracket[1]}"


def lrc_offset_seconds(text: str) -> float:
    """Read the offset even before the first LRC timestamp has been added."""
    offset = 0.0
    for line in text.splitlines():
        meta = voc._LRC_META.match(line.strip())
        if meta and meta.group(1).lower() == "offset":
            parsed = voc.parse_lrc_offset(meta.group(2).strip())
            if parsed is not None:
                offset = parsed
    return offset


def set_anchor_in_line(line: str, t: float) -> Optional[str]:
    """Ersetzt führende Zeitstempel durch [mm:ss.xx]; None bei leerer/Abschnitts-/Meta-Zeile."""
    s = line.strip()
    if not s or voc._LRC_META.match(s):
        return None
    body = LEAD_TAGS_RE.sub("", s).strip()
    if not body or voc._section_name(body):
        return None
    return fmt_tag(t) + body


def _shift(m, delta, br):
    t = max(0.0, voc._sek(m.group(1), m.group(2)) + delta)
    return fmt_tag(t, br)


def shift_line(line: str, delta: float) -> str:
    line = TAG_RE.sub(lambda m: _shift(m, delta, "[]"), line)
    return WORD_RE.sub(lambda m: _shift(m, delta, "<>"), line)


# --------------------------------------------------------------------------- #
# Zeitachse aus dem Textfeld
# --------------------------------------------------------------------------- #
def build_timeline(text: str):
    """(Lyrics, [ {t, e, text, row} ]) – row = 1-basierte Zeile im Textfeld.
    Leere Liste, wenn der Text keine Zeitstempel enthält."""
    ly = voc.parse_lyrics(text)
    if ly.format not in ("lrc", "srt", "text_mit_zeiten"):
        return ly, []
    rows = text.replace("\r\n", "\n").split("\n")
    zl = ly.zeilen
    out: list[dict] = []
    if ly.format == "lrc":
        used: set[int] = set()
        pending = []
        for r, line in enumerate(rows, 1):
            s = line.strip()
            if not s or voc._LRC_META.match(s):
                continue
            tags = list(TAG_RE.finditer(s))
            if not tags and voc._section_name(s):
                continue
            content = s[tags[-1].end():].strip() if tags else s
            content = WORD_RE.sub("", content).strip()
            if not content or voc._section_name(content):
                continue
            times = [voc._sek(m.group(1), m.group(2)) for m in tags]
            pending.append((r, content, times))
        for r, content, times in pending:         # 1. Zeilen mit Zeitstempel (jede Zeit)
            for t0 in times:
                c = [i for i, z in enumerate(zl) if i not in used and z.text == content]
                if c:
                    i = min(c, key=lambda i: abs((zl[i].start or 0) - t0))
                    used.add(i)
                    out.append({"t": zl[i].start, "e": zl[i].ende or zl[i].start,
                                "text": content, "row": r})
        for r, content, times in pending:         # 2. Zeilen ohne Zeitstempel
            if times:
                continue
            c = [i for i, z in enumerate(zl) if i not in used and z.text == content
                 and z.zeit_geschaetzt]
            if c:
                i = c[0]
                used.add(i)
                out.append({"t": zl[i].start, "e": zl[i].ende or zl[i].start,
                            "text": content, "row": r})
    elif ly.format == "srt":
        for z in zl:
            out.append({"t": z.start, "e": z.ende or z.start,
                        "text": z.text, "row": z.srt_row})
    else:
        pos = 1
        for z in sorted(zl, key=lambda z: z.start or 0):
            head = z.text.split(" / ")[0].strip()[:24].casefold()
            if not head:
                continue
            for r in range(pos, len(rows) + 1):
                if head in rows[r - 1].casefold():
                    out.append({"t": z.start, "e": z.ende or z.start,
                                "text": z.text, "row": r})
                    pos = r + 1
                    break
    out = [d for d in out if d["t"] is not None]
    out.sort(key=lambda d: d["t"])
    return ly, out
