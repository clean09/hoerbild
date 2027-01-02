"""Display translations for the impression controls and their local setting.

The German labels are also persisted identifiers. Translate only at the UI
boundary; listener data and report generation continue to use the originals.
"""

import json
import os
import tempfile
from pathlib import Path


LANGUAGES = {"de": "Deutsch", "en": "English"}

ENGLISH = {
    "Mein Eindruck": "My impression",
    "Sprache / Language": "Sprache / Language",
    "MARKIERUNGEN": "MARKERS",
    "Klick springt · Entf löscht": "Select to jump · Delete to remove",
    "SCHLAGWÖRTER": "TAGS",
    "Notiz (optional)": "Note (optional)",
    "Erst eine Audiodatei öffnen": "Open an audio file first",
    "Eindruck geladen": "Impression loaded",
    "Eindruck nicht lesbar": "Could not read the impression",
    "Eindruck nicht gespeichert": "Could not save the impression",
    "Spracheinstellung konnte nicht gespeichert werden": "Could not save the language setting",
    "Markiert": "Marked",
    "bei": "at",
    "Energie": "Energy",
    "ruhig": "calm",
    "energiegeladen": "energetic",
    "Stimmung": "Mood",
    "traurig/düster": "sad/dark",
    "fröhlich/hell": "cheerful/bright",
    "Spannung": "Tension",
    "entspannt": "relaxed",
    "angespannt": "tense",
    "Tanzbarkeit": "Danceability",
    "zum Zuhören": "for listening",
    "zum Tanzen": "for dancing",
    "Gefühlsstärke": "Emotional intensity",
    "lässt mich kalt": "leaves me cold",
    "packt mich": "moves me",
    "Komplexität": "Complexity",
    "simpel/eingängig": "simple/catchy",
    "komplex/vielschichtig": "complex/layered",
    "Nähe": "Closeness",
    "distanziert/kühl": "distant/cool",
    "intim/persönlich": "intimate/personal",
    "Gefallen": "Enjoyment",
    "gefällt mir nicht": "dislike",
    "liebe ich": "love",
    "fröhlich": "cheerful",
    "euphorisch": "euphoric",
    "melancholisch": "melancholic",
    "traurig": "sad",
    "nostalgisch": "nostalgic",
    "aggressiv": "aggressive",
    "wütend": "angry",
    "selbstbewusst": "confident",
    "verspielt": "playful",
    "ironisch": "ironic",
    "sexy": "sexy",
    "düster": "dark",
    "verträumt": "dreamy",
    "hoffnungsvoll": "hopeful",
    "einsam": "lonely",
    "kämpferisch": "defiant",
    "chillig": "chill",
    "unruhig": "restless",
    "Passt zu": "Fits with",
    "Party": "Party",
    "Club": "Club",
    "Autofahrt": "Driving",
    "Sport": "Exercise",
    "Vorglühen": "Getting ready to go out",
    "Nachts": "At night",
    "Lernen/Fokus": "Study/focus",
    "Entspannen": "Relaxing",
    "Liebeskummer": "Heartbreak",
    "Sommer": "Summer",
    "Winter": "Winter",
    "Regen": "Rain",
    "Morgens": "In the morning",
    "Großstadt": "City life",
    "Klang": "Sound",
    "basslastig": "bass-heavy",
    "glasklar": "crystal clear",
    "verwaschen": "muddled",
    "roh/ungeschliffen": "raw/rough",
    "überproduziert": "overproduced",
    "minimalistisch": "minimalist",
    "dicht/voll": "dense/full",
    "retro": "retro",
    "modern": "modern",
    "elektronisch": "electronic",
    "organisch/akustisch": "organic/acoustic",
    "Lo-Fi": "Lo-Fi",
    "Stimme/Text": "Voice/lyrics",
    "Text wichtig": "Lyrics matter",
    "Text egal": "Lyrics unimportant",
    "witziger Text": "Funny lyrics",
    "provokanter Text": "Provocative lyrics",
    "tiefgründiger Text": "Deep lyrics",
    "eingängige Hook": "Catchy hook",
    "starke Stimme": "Strong voice",
    "Stimme nervt": "Annoying voice",
    "Flow sitzt": "Good flow",
    "Autotune": "Auto-Tune",
    "Gänsehaut": "Goosebumps",
    "Lieblingsstelle": "Favorite moment",
    "Höhepunkt": "Highlight",
    "Überraschung": "Surprise",
    "Textstelle": "Lyric moment",
    "Mitsingen": "Sing along",
    "Langweilig": "Boring",
    "Stört": "Distracting",
}


def translate(text: str, language: str = "de") -> str:
    return ENGLISH.get(text, text) if language == "en" else text


def settings_path() -> Path:
    return Path.home() / ".hoerbild" / "settings.json"


def _read_settings(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def load_language(path: Path | None = None) -> str:
    value = _read_settings(path or settings_path()).get("impression_language")
    return value if isinstance(value, str) and value in LANGUAGES else "de"


def save_language(language: str, path: Path | None = None) -> None:
    if language not in LANGUAGES:
        raise ValueError("Unsupported language")
    path = path or settings_path()
    data = _read_settings(path)
    data["impression_language"] = language
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         delete=False) as file:
            temporary = Path(file.name)
            json.dump(data, file, ensure_ascii=False, indent=2)
            file.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
