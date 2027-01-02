"""
semantics.py – Übersetzt psychoakustische Messwerte in Sprache für LLMs

Ein Sprachmodell kann mit einer 128×10 000-Matrix nichts anfangen. Es versteht
aber sehr gut Sätze wie „ab 0:47 wird es schlagartig laut, hell und dicht –
klingt wie ein Drop“. Dieses Modul baut genau diese Brücke:

    Zahlen (librosa)  →  Regeln (if/else)  →  Begriffe  →  JSON + Fließtext

Aufbau der Ausgabe (JSON):
    schema / hinweise_fuer_llm   – wie das LLM die Datei lesen soll
    metadaten                    – Tempo, Tonart, Gesamtdynamik, Klang, Emotion
    struktur                     – Formschema (A B A' C …), Höhepunkt, Spannungsbogen
    zeitlicher_verlauf           – ein Objekt pro Segment mit
                                   zeitspanne, dynamisches_level, frequenz_charakter,
                                   rhythmische_aktivitaet, harmonische_wirkung,
                                   emotionale_wirkung, veraenderung_zum_vorherigen,
                                   beschreibung
    ereignisse                   – Drops, Breaks, Pausen, stärkste Akzente
    kurven                       – 1 Wert pro Sekunde (Lautheit, Helligkeit …)
    zusammenfassung_fuer_llm     – Fließtext
    glossar / methodik           – Begriffe und Grenzen der Analyse

Alle Übersetzungsregeln stehen als lesbare Schwellwert-Tabellen in den
Funktionen `beschreibe_*`. Sie wurden an echter Popmusik geeicht, sind aber
Heuristiken – keine Wahrheit. Das steht auch so im JSON.

Nutzung ohne Oberfläche:
    python semantics.py song.mp3              → song_llm.json + song_llm.md
    python semantics.py song.mp3 --fenster 15 → feste 15-s-Abschnitte
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import logging
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import librosa

import psychoacoustics as pa
import vocals as vo
import listener as lis

log = logging.getLogger("semantics")
SCHEMA_VERSION = "2.0"
ProgressFn = Callable[[float, str], None]

EPS = 1e-12

# --------------------------------------------------------------------------- #
# Konfiguration
# --------------------------------------------------------------------------- #
@dataclass
class SemanticConfig:
    segment_modus: str = "auto"        # "auto" (Struktur + Energie) | "fest"
    fenster_s: float = 15.0            # Fensterlänge im Modus "fest"
    min_segment_s: float = 8.0         # kürzester erlaubter Abschnitt (auto)
    max_segment_s: float = 40.0        # längere Abschnitte werden geteilt
    kernel_beats: int = 16             # Größe des Struktur-Detektors (4 Takte)
    kurven_aufloesung_s: float = 1.0   # Abtastung der Verlaufskurven
    max_akkorde_pro_segment: int = 24  # Länge der Akkordfolge im JSON


# --------------------------------------------------------------------------- #
# Musikalische Konstanten
# --------------------------------------------------------------------------- #
# Frequenzbänder, wie sie Tontechniker beschreiben (Hz)
BAENDER = [
    # key,            Name,           von,  bis,   Wirkung
    ("sub_bass",      "Sub-Bass",       20,    60, "körperlich spürbares Grollen, eher gefühlt als gehört"),
    ("bass",          "Bass",           60,   250, "Fundament, Wärme, Druck, Kick und Bassline"),
    ("untere_mitten", "Untere Mitten", 250,   500, "Körper und Fülle; zu viel wirkt dumpf oder mulmig"),
    ("mitten",        "Mitten",        500,  2000, "Kern von Stimme und Instrumenten, Grundtöne"),
    ("obere_mitten",  "Obere Mitten", 2000,  4000, "Präsenz, Verständlichkeit, Biss – das Ohr ist hier am empfindlichsten"),
    ("praesenz",      "Präsenz",      4000,  6000, "Klarheit, Nähe, Konsonanten, Anschläge"),
    ("brillanz",      "Brillanz/Air", 6000, 11025, "Glanz, Luftigkeit, Becken, Hi-Hats, Zischlaute"),
]

TOENE_INT = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
TOENE_DE = ["C", "Cis", "D", "Es", "E", "F", "Fis", "G", "As", "A", "B", "H"]

# Krumhansl-Kessler-Tonartprofile (wahrgenommene Stabilität jedes Tons)
KK_DUR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MOLL = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

# Akkord-Schablonen: (Kürzel, Intervalle, deutscher Name, Spannung 0..1, Gewicht)
AKKORDTYPEN = [
    ("",     (0, 4, 7),     "Dur",                0.0, 1.00),
    ("m",    (0, 3, 7),     "Moll",               0.1, 1.00),
    ("7",    (0, 4, 7, 10), "Dominantseptakkord", 0.5, 0.93),
    ("maj7", (0, 4, 7, 11), "großer Septakkord",  0.3, 0.92),
    ("m7",   (0, 3, 7, 10), "Moll-Septakkord",    0.3, 0.93),
    ("sus4", (0, 5, 7),     "Quartvorhalt",       0.4, 0.90),
    ("sus2", (0, 2, 7),     "Sekundvorhalt",      0.3, 0.88),
    ("dim",  (0, 3, 6),     "vermindert",         0.9, 0.88),
    ("aug",  (0, 4, 8),     "übermäßig",          0.9, 0.86),
]


def _akkord_schablonen():
    namen, typen, matrix = [], [], []
    for root in range(12):
        for kurz, iv, name, spannung, gewicht in AKKORDTYPEN:
            v = np.zeros(12)
            v[[(root + i) % 12 for i in iv]] = 1.0
            matrix.append(v / np.linalg.norm(v))
            namen.append(TOENE_INT[root] + kurz)
            typen.append((name, spannung, gewicht))
    return namen, typen, np.array(matrix)


AKKORD_NAMEN, AKKORD_TYPEN, AKKORD_MATRIX = _akkord_schablonen()


# --------------------------------------------------------------------------- #
# Kleine Helfer
# --------------------------------------------------------------------------- #
def _r(x, n: int = 2):
    """Rundet und macht NumPy-Zahlen JSON-tauglich."""
    if x is None:
        return None
    x = float(x)
    if not np.isfinite(x):
        return None
    return round(x, n)


def _db(power) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(power, EPS))


def _mmss(t: float) -> str:
    t = max(0.0, float(t))
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _stufe(wert: float, tabelle: Sequence[tuple]) -> tuple:
    """Gibt den ersten Tabelleneintrag zurück, dessen Grenze > wert ist.
    Tabelle: [(grenze, ...), ..., (inf, ...)] – liest sich wie eine if/elif-Kette."""
    for zeile in tabelle:
        if wert < zeile[0]:
            return zeile[1:]
    return tabelle[-1][1:]


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def _norm(x: float, lo: float, hi: float) -> float:
    return _clip01((x - lo) / (hi - lo))


# --------------------------------------------------------------------------- #
# 1. ÜBERSETZUNGSREGELN (Zahl → Begriff)
# --------------------------------------------------------------------------- #
# Jede Funktion ist eine lesbare if/else-Treppe. Grenzen = obere Schranke.

def beschreibe_tempo(bpm: float) -> dict:
    stufe, ital, gefuehl = _stufe(bpm, [
        (60,  "sehr langsam", "Largo/Grave", "schwer, feierlich, meditativ, fast schwebend"),
        (80,  "langsam", "Adagio/Andante", "ruhig, intim, getragen"),
        (100, "gemäßigt", "Andante/Moderato", "gelassen, schlendernd, nachdenklich – typisch für Boom-Bap, Soul und groovige Balladen"),
        (120, "mäßig bewegt", "Moderato/Allegretto", "moderates Gehtempo, entspannt, natürlich"),
        (130, "lebhaft", "Allegro", "aufgeweckt, tanzbar – klassisches Pop- und House-Tempo"),
        (150, "schnell", "Allegro/Vivace", "hochenergetisch, treibend"),
        (170, "sehr schnell", "Presto", "gehetzt, euphorisch oder aggressiv; wird oft im halben Tempo mitgewippt"),
        (np.inf, "äußerst schnell", "Prestissimo", "rasend; meist als Half-Time empfunden (Drum & Bass, Punk, Hardcore)"),
    ])
    hinweis = None
    if bpm >= 150:
        hinweis = f"Körperlich wird oft das halbe Tempo (≈{bpm / 2:.0f} BPM) mitgenickt."
    elif bpm < 75:
        hinweis = f"Möglicherweise wird das doppelte Tempo (≈{bpm * 2:.0f} BPM) als Puls gefühlt (Hi-Hats, Double-Time)."
    return {"bpm": _r(bpm, 1), "stufe": stufe, "italienisch": ital,
            "gefuehl": gefuehl, "alternative_wahrnehmung": hinweis}


def beschreibe_lautstaerke(rms_dbfs: float) -> dict:
    """Absolute Lautstärke (digitaler Pegel). Moderne Masters liegen laut."""
    kuerzel, name, bild = _stufe(rms_dbfs, [
        (-46, "ppp", "Pianississimo", "an der Hörschwelle, fast Stille"),
        (-36, "pp",  "Pianissimo",    "Flüstern, sehr intim"),
        (-28, "p",   "Piano",         "leise, zurückgenommen, nah"),
        (-22, "mp",  "Mezzopiano",    "gedämpfte Konversationslautstärke"),
        (-17, "mf",  "Mezzoforte",    "kräftige Konversationslautstärke"),
        (-13, "f",   "Forte",         "laut, präsent, raumfüllend"),
        (-9,  "ff",  "Fortissimo",    "sehr laut, kraftvoll, mitreißend"),
        (np.inf, "fff", "Fortississimo", "explosiver Ausbruch, maximale Lautheit"),
    ])
    return {"stufe": kuerzel, "name": name, "bild": bild}


def beschreibe_relative_lautstaerke(diff_db: float) -> str:
    return _stufe(diff_db, [
        (-10, "deutlich leiser als der Rest des Songs – Rückzug, Atempause"),
        (-4,  "leiser als der Durchschnitt – zurückgenommen"),
        (-1.5, "etwas leiser als der Durchschnitt"),
        (1.5, "durchschnittliche Lautstärke des Songs"),
        (4,   "etwas lauter als der Durchschnitt"),
        (8,   "lauter als der Durchschnitt – gesteigerte Energie"),
        (np.inf, "deutlich lauter – Höhepunkt, Ausbruch"),
    ])[0]


def beschreibe_verlauf(aenderung_db: float) -> str:
    return _stufe(aenderung_db, [
        (-8, "starkes Decrescendo – fällt deutlich ab, verklingt"),
        (-3, "Decrescendo – wird allmählich leiser"),
        (3,  "gleichbleibende Lautstärke"),
        (8,  "Crescendo – baut sich auf"),
        (np.inf, "starkes Crescendo – steigert sich massiv (Build-up)"),
    ])[0]


def beschreibe_kompression(crest_db: float) -> str:
    """Crest-Faktor = Spitze minus Mittelwert. Klein = platt gedrückt."""
    return _stufe(crest_db, [
        (8,  "sehr stark komprimiert und limitiert – laut gemastert, kaum Mikro-Dynamik, wirkt dicht und anstrengend"),
        (11, "stark komprimiert – typisch für modernen Pop, Rap und EDM: druckvoll und gleichmäßig"),
        (14, "moderat komprimiert – Druck mit spürbaren Akzenten"),
        (18, "natürliche Dynamik – Anschläge und Akzente atmen (Rock, Jazz, Akustik)"),
        (np.inf, "sehr große Dynamik – unkomprimiert, wie Klassik oder Filmmusik"),
    ])[0]


def beschreibe_dynamikumfang(lra_db: float) -> str:
    return _stufe(lra_db, [
        (3,  "praktisch keine Laut-Leise-Kontraste, konstante Wand"),
        (6,  "geringe Kontraste, recht gleichförmig"),
        (10, "moderate Kontraste zwischen ruhigen und lauten Teilen"),
        (15, "deutliche Kontraste, dramaturgisch gestaltet"),
        (np.inf, "dramatische Kontraste zwischen Flüstern und Ausbruch"),
    ])[0]


def beschreibe_helligkeit(centroid_hz: float) -> str:
    """Spektraler Schwerpunkt ≈ wahrgenommene Helligkeit (Timbre)."""
    return _stufe(centroid_hz, [
        (900,  "sehr dunkel und gedeckt – wie durch eine Wand gehört"),
        (1400, "dunkel, warm und weich"),
        (2000, "warm-ausgewogen, eher rund"),
        (2700, "ausgewogen und natürlich"),
        (3500, "hell, klar, präsent"),
        (4500, "sehr hell und brillant, teils scharf"),
        (np.inf, "grell, zischend, höhenlastig"),
    ])[0]


def beschreibe_bass_hoehen(verhaeltnis_db: float) -> str:
    """Wahrgenommenes (A-gewichtetes) Verhältnis tiefe (<250 Hz) zu hohen
    (>2 kHz) Frequenzen in dB. Positiv = Bass überwiegt."""
    return _stufe(verhaeltnis_db, [
        (-15, "hoher Anteil an oberen Mitten und Höhen – Klarheit, Präsenz, Helligkeit, eher schlank im Fundament"),
        (-10, "höhenbetont – luftig, klar, eher leichtfüßig"),
        (-5,  "ausgewogen zwischen Fundament und Höhen"),
        (0,   "bassbetont – warm, satt, geerdet"),
        (np.inf, "dominanter, physisch spürbarer Bass – Düsterheit, Wucht, Fundament steht im Vordergrund"),
    ])[0]


def beschreibe_textur(flatness: float) -> str:
    """Spektrale Flachheit: 0 = reine Töne, 1 = weißes Rauschen."""
    return _stufe(flatness, [
        (0.005, "sehr tonal – klare Töne und Harmonien, kaum Geräusch"),
        (0.02,  "überwiegend tonal mit leichten Geräuschanteilen"),
        (0.06,  "gemischt – Töne plus deutliche Geräusch-, Atem- oder Perkussionsanteile"),
        (0.15,  "geräuschbetont – viel Perkussion, Verzerrung oder Rauschen"),
        (np.inf, "überwiegend Geräusch/Rauschen, kaum Tonhöhe erkennbar"),
    ])[0]


def beschreibe_durchhoerbarkeit(kontrast_db: float) -> str:
    """Spektraler Kontrast: Abstand zwischen Spitzen und Tälern im Spektrum."""
    return _stufe(kontrast_db, [
        (16, "dichte, verschmolzene Klangwand – Einzelheiten schwer herauszuhören"),
        (20, "kompakter Mix, Elemente teilweise verschmolzen"),
        (24, "gut durchhörbar, Elemente klar getrennt"),
        (np.inf, "sehr transparent und luftig, einzelne Klänge stehen frei"),
    ])[0]


def beschreibe_dichte(onsets_pro_s: float) -> str:
    return _stufe(onsets_pro_s, [
        (0.5, "fast keine neuen Klangeinsätze – flächig, stehend"),
        (1.5, "spärliche Einsätze – ruhig, viel Raum"),
        (3.0, "moderate rhythmische Aktivität"),
        (4.5, "lebhaft, viele Einsätze"),
        (6.0, "sehr dicht und geschäftig"),
        (np.inf, "hektisch, extrem dichte Ereignisfolge (schnelle Hi-Hats, Rolls, Rap-Silben)"),
    ])[0]


def beschreibe_puls(klarheit: float) -> str:
    return _stufe(klarheit, [
        (0.15, "kein fühlbarer Puls – frei, schwebend, rubato"),
        (0.30, "schwacher Puls, eher fließend"),
        (0.50, "erkennbarer Puls"),
        (0.70, "klarer, gut mitzuwippender Puls"),
        (np.inf, "sehr klarer, maschinenhaft präziser Puls – lädt zum Tanzen ein"),
    ])[0]


def beschreibe_synkopierung(verhaeltnis: float) -> str:
    """Stärke der Einsätze zwischen den Schlägen relativ zu denen auf den Schlägen."""
    return _stufe(verhaeltnis, [
        (0.35, "geradlinig – Akzente fast nur auf den Schlägen (marschartig, Four-on-the-Floor)"),
        (0.60, "überwiegend auf dem Schlag mit einzelnen Offbeats"),
        (0.85, "deutlich synkopiert – groovig, federnd"),
        (np.inf, "stark synkopiert – Offbeats so stark wie die Schläge (Funk, Trap, Reggae, Latin)"),
    ])[0]


def beschreibe_perkussivitaet(anteil: float) -> str:
    return _stufe(anteil, [
        (0.15, "kaum Perkussion – flächig, melodisch, schwebend"),
        (0.30, "Perkussion dezent im Hintergrund"),
        (0.45, "ausgewogenes Verhältnis von Schlagzeug und Tonalem"),
        (0.60, "perkussiv geprägt – Drums stehen vorn"),
        (np.inf, "perkussiv dominiert – Rhythmus und Beats bestimmen alles"),
    ])[0]


def beschreibe_tanzbarkeit(score: float) -> str:
    return _stufe(score, [
        (0.25, "kaum tanzbar – eher zum Zuhören"),
        (0.45, "eingeschränkt tanzbar, eher Kopfnicken"),
        (0.65, "tanzbar, lädt zum Mitbewegen ein"),
        (np.inf, "sehr tanzbar – Club-tauglich"),
    ])[0]


def beschreibe_harmonische_bewegung(wechsel_pro_takt: float) -> str:
    return _stufe(wechsel_pro_takt, [
        (0.20, "harmonische Ruhe – statisch, fast stehender Klang (Orgelpunkt, Drone, Loop auf einem Akkord)"),
        (0.45, "ruhig – langsamer harmonischer Rhythmus, Akkorde halten lange"),
        (0.80, "moderat – etwa ein Akkordwechsel pro Takt, typisch für Pop"),
        (1.50, "bewegt – häufige Akkordwechsel, emotionale Dynamik"),
        (np.inf, "sehr unruhig – schnelle Wechsel, hohe Spannung und Dynamik"),
    ])[0]


def beschreibe_tonale_klarheit(entropie: float) -> str:
    """Normierte Entropie der 12 Tonklassen: 0 = ein Ton, 1 = alle gleich stark."""
    return _stufe(entropie, [
        (0.92, "sehr klar definierte Tonalität – wenige Töne dominieren"),
        (0.95, "klare Tonalität"),
        (0.97, "Tonalität erkennbar, aber angereichert oder dicht"),
        (0.985, "tonal diffus – viele Töne gleichzeitig, cluster- oder geräuschhaft"),
        (np.inf, "kaum Tonalität – Sprache, Perkussion oder Rauschen dominieren"),
    ])[0]


def beschreibe_tonart_sicherheit(korrelation: float) -> str:
    return _stufe(korrelation, [
        (0.45, "unsicher – evtl. modal, atonal, sprechgesang- oder perkussionslastig"),
        (0.60, "wahrscheinlich"),
        (0.75, "eindeutig"),
        (np.inf, "sehr eindeutig"),
    ])[0]


def beschreibe_spannung(spannung: float) -> str:
    return _stufe(spannung, [
        (0.15, "konsonant und aufgelöst – harmonisch entspannt"),
        (0.30, "überwiegend konsonant mit leichten Färbungen"),
        (0.45, "farbig – Septimen und Vorhalte erzeugen Sehnsucht oder Jazz-Flair"),
        (np.inf, "spannungsreich – viele dissonante, ungelöste Klänge"),
    ])[0]


def beschreibe_emotion(valenz: float, erregung: float) -> dict:
    """Russells Circumplex-Modell: Valenz (negativ↔positiv) × Erregung (ruhig↔aufgeregt)."""
    if erregung >= 0.6 and valenz >= 0.55:
        stimmung, worte = "euphorisch", "fröhlich, ausgelassen, feiernd, triumphierend"
    elif erregung >= 0.6 and valenz < 0.45:
        stimmung, worte = "aggressiv", "angespannt, wütend, bedrohlich, düster-treibend"
    elif erregung >= 0.6:
        stimmung, worte = "energiegeladen", "aufgeputscht, kraftvoll, selbstbewusst"
    elif erregung < 0.4 and valenz >= 0.55:
        stimmung, worte = "entspannt", "zufrieden, warm, friedlich, gelöst"
    elif erregung < 0.4 and valenz < 0.45:
        stimmung, worte = "melancholisch", "traurig, nachdenklich, einsam, düster"
    elif erregung < 0.4:
        stimmung, worte = "ruhig", "gelassen, zurückhaltend, kontemplativ"
    elif valenz >= 0.55:
        stimmung, worte = "beschwingt", "optimistisch, locker, freundlich"
    elif valenz < 0.45:
        stimmung, worte = "ernst", "grüblerisch, spannungsvoll, kühl"
    else:
        stimmung, worte = "neutral", "ausgeglichen, unaufgeregt"
    return {"stimmung": stimmung, "assoziationen": worte,
            "valenz": _r(valenz), "erregung": _r(erregung),
            "hinweis": "Schätzung aus Tempo, Lautheit, Dichte, Helligkeit, Tongeschlecht und Dissonanz – ohne Text und Stimme."}


# --------------------------------------------------------------------------- #
# 2. ROHMESSUNGEN (einmal für den ganzen Song, Frame für Frame)
# --------------------------------------------------------------------------- #
class _Messungen:
    """Berechnet alle Frame-Kurven, die die Segmente später auswerten."""

    def __init__(self, feats: pa.PerceptualFeatures, cfg: pa.FeatureConfig):
        if feats.y is None:
            raise ValueError("Das Audiosignal fehlt in den Features.")
        y, sr, hop, n_fft = feats.y, feats.sr, feats.hop_length, cfg.n_fft
        self.y, self.sr, self.hop, self.n_fft = y, sr, hop, n_fft
        T = feats.mel_db.shape[1]
        self.T = T
        self.times = librosa.frames_to_time(np.arange(T), sr=sr, hop_length=hop)
        self.dauer = len(y) / sr

        stft = librosa.stft(y, n_fft=n_fft, hop_length=hop)[:, :T]
        S = (np.abs(stft) ** 2).astype(np.float32)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        with np.errstate(divide="ignore"):
            a_gain = librosa.db_to_power(librosa.A_weighting(freqs, min_db=-80.0))
        self.freqs = freqs

        # Energie pro Frequenzband (physikalisch und A-gewichtet/„gehört“)
        self.band = np.zeros((len(BAENDER), T), dtype=np.float32)
        self.band_a = np.zeros_like(self.band)
        for i, (_, _, lo, hi, _) in enumerate(BAENDER):
            m = (freqs >= lo) & (freqs < min(hi, sr / 2 + 1))
            if m.any():
                self.band[i] = S[m].sum(axis=0)
                self.band_a[i] = (S[m] * a_gain[m, None]).sum(axis=0)

        # Klangfarbe
        mag = np.sqrt(S)
        self.centroid = librosa.feature.spectral_centroid(S=mag, sr=sr)[0]
        self.rolloff = librosa.feature.spectral_rolloff(S=mag, sr=sr, roll_percent=0.85)[0]
        self.flatness = librosa.feature.spectral_flatness(S=mag)[0]
        self.contrast = librosa.feature.spectral_contrast(S=mag, sr=sr).mean(axis=0)

        # Lautstärke
        self.rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop)[0][:T]
        self.rms = np.pad(self.rms, (0, T - len(self.rms)), mode="edge")
        self.rms_db = 20 * np.log10(np.maximum(self.rms, 1e-6))
        self.a_level_db = _db(self.band_a.sum(axis=0))  # relativ, für Wahrnehmung

        # Harmonisch vs. perkussiv
        H, P = librosa.decompose.hpss(stft, margin=1.0)
        Hp, Pp = np.abs(H) ** 2, np.abs(P) ** 2
        self.e_harm = Hp.sum(axis=0)
        self.e_perc = Pp.sum(axis=0)
        # Für die Gesangsanalyse (vocals.py)
        self.stft_h = H
        vb = (freqs >= 250) & (freqs <= 4000)
        self.vb_h, self.vb_p = Hp[vb].sum(axis=0), Pp[vb].sum(axis=0)
        self.e_300_1k = S[(freqs >= 300) & (freqs < 1000)].sum(axis=0)
        self.e_2k_4k = S[(freqs >= 2000) & (freqs < 4000)].sum(axis=0)

        # Rhythmus
        self.onset_env = feats.onset_env
        self.onsets = librosa.onset.onset_detect(
            onset_envelope=self.onset_env, sr=sr, hop_length=hop, units="frames")
        self.beats = feats.beat_frames
        self.tempo = feats.tempo_bpm

        # Harmonie
        self.chroma = feats.chroma
        self.mfcc = librosa.feature.mfcc(S=feats.mel_db, n_mfcc=20)

        # Akkorde pro Schlag
        self.einheiten = self._zeiteinheiten()
        self.akkorde = self._akkorde_schaetzen()

    # ---------------------------------------------------------------- Raster
    def _zeiteinheiten(self) -> np.ndarray:
        """Grenzen der Analyse-Einheiten (Frames). Normalerweise Beats; ohne
        klaren Beat ein 0,5-s-Raster."""
        b = self.beats
        if len(b) >= 16 and np.median(np.diff(b)) * self.hop / self.sr < 2.0:
            grenzen = np.unique(np.concatenate([[0], b, [self.T]]))
        else:
            step = max(1, int(0.5 * self.sr / self.hop))
            grenzen = np.unique(np.concatenate([np.arange(0, self.T, step), [self.T]]))
        return grenzen[np.diff(np.concatenate([grenzen, [grenzen[-1] + 1]])) > 0]

    def frame_zu_zeit(self, f) -> np.ndarray:
        return librosa.frames_to_time(f, sr=self.sr, hop_length=self.hop)

    # --------------------------------------------------------------- Akkorde
    def _akkorde_schaetzen(self, wechsel_strafe: float = 0.12) -> list[dict]:
        """Schablonenvergleich pro Schlag + Viterbi-Glättung: Ein Akkordwechsel
        kostet eine kleine Strafe, damit kurze Fehlerkennungen verschwinden
        (Akkorde halten in echter Musik meist mehrere Schläge)."""
        g = self.einheiten
        gew = np.array([t[2] for t in AKKORD_TYPEN])
        n_k = len(AKKORD_NAMEN)
        scores = np.zeros((len(g) - 1, n_k + 1))
        for i, (a, b) in enumerate(zip(g[:-1], g[1:])):
            c = self.chroma[:, a:b].mean(axis=1)
            nrm = np.linalg.norm(c)
            leise = float(self.rms[a:b].mean()) < 10 ** (-50 / 20)
            if nrm > EPS and not leise:
                scores[i, :n_k] = (AKKORD_MATRIX @ (c / nrm)) * gew
            scores[i, n_k] = 0.62  # "N" gewinnt, wenn keine Schablone gut passt
        # Viterbi (maximiert Summe der Scores minus Wechselstrafen)
        n = len(scores)
        if n == 0:
            return []
        best = scores[0].copy()
        zurueck = np.zeros((n, n_k + 1), dtype=np.int32)
        for i in range(1, n):
            k_max = int(np.argmax(best))
            bleiben = best
            wechseln = best[k_max] - wechsel_strafe
            nimm_wechsel = wechseln > bleiben
            zurueck[i] = np.where(nimm_wechsel, k_max, np.arange(n_k + 1))
            best = np.maximum(bleiben, wechseln) + scores[i]
        pfad = np.zeros(n, dtype=np.int32)
        pfad[-1] = int(np.argmax(best))
        for i in range(n - 1, 0, -1):
            pfad[i - 1] = zurueck[i, pfad[i]]
        out = []
        for i, (a, b) in enumerate(zip(g[:-1], g[1:])):
            k = int(pfad[i])
            if k == n_k:
                out.append({"start": a, "ende": b, "akkord": "N", "score": float(scores[i, k]),
                            "spannung": None})
            else:
                out.append({"start": a, "ende": b, "akkord": AKKORD_NAMEN[k],
                            "score": float(scores[i, k]), "spannung": AKKORD_TYPEN[k][1]})
        return out


# --------------------------------------------------------------------------- #
# 3. SEGMENTIERUNG
# --------------------------------------------------------------------------- #
def _einheiten_merkmale(m: _Messungen) -> np.ndarray:
    """Pro Zeiteinheit (Beat) ein Merkmalsvektor aus Klangfarbe + Harmonie."""
    g = m.einheiten
    mf = librosa.util.sync(m.mfcc[1:14], g, aggregate=np.mean, pad=False)
    ch = librosa.util.sync(m.chroma, g, aggregate=np.mean, pad=False)
    mf = (mf - mf.mean(axis=1, keepdims=True)) / (mf.std(axis=1, keepdims=True) + 1e-6)
    ch = (ch - ch.mean(axis=1, keepdims=True)) / (ch.std(axis=1, keepdims=True) + 1e-6)
    X = np.vstack([mf, 0.8 * ch])
    return X / (np.linalg.norm(X, axis=0, keepdims=True) + 1e-9)


def _foote_novelty(X: np.ndarray, L: int) -> np.ndarray:
    """Neuheitskurve nach Foote (2000): Ein Schachbrett-Kern gleitet über die
    Diagonale der Selbstähnlichkeitsmatrix. Hohe Werte = Übergang zwischen
    zwei in sich ähnlichen Abschnitten."""
    S = X.T @ X
    n, h = S.shape[0], max(2, L // 2)
    g = np.hanning(2 * h + 2)[1:-1]
    taper = np.outer(g, g)
    sign = np.kron(np.array([[1, -1], [-1, 1]]), np.ones((h, h)))
    K = taper * sign
    Sp = np.pad(S, h, mode="constant", constant_values=float(S.mean()))
    nov = np.array([np.sum(K * Sp[i:i + 2 * h, i:i + 2 * h]) for i in range(n)])
    nov = np.maximum(nov, 0)
    return nov / (nov.max() + EPS)


def _energie_novelty(m: _Messungen, h: int = 8) -> np.ndarray:
    """Wie stark ändert sich die Lautheit vor/nach jeder Einheit? (dB, auf 0..1)"""
    g = m.einheiten
    e = np.array([_db(np.mean(m.rms[a:b] ** 2)) for a, b in zip(g[:-1], g[1:])])
    n = len(e)
    out = np.zeros(n)
    for i in range(1, n):
        vor = e[max(0, i - h):i]
        nach = e[i:min(n, i + h)]
        out[i] = abs(nach.mean() - vor.mean())
    return np.clip(out / 6.0, 0, 1)


def segmentieren(m: _Messungen, scfg: SemanticConfig) -> tuple[list[tuple[float, float]], dict]:
    """Liefert Liste (start_s, ende_s) und Infos zur Methode."""
    dauer = m.dauer
    if scfg.segment_modus == "fest" or dauer < 2 * scfg.min_segment_s:
        w = max(2.0, scfg.fenster_s if scfg.segment_modus == "fest" else dauer)
        grenzen = list(np.arange(0, dauer, w)) + [dauer]
        if len(grenzen) > 2 and grenzen[-1] - grenzen[-2] < w / 3:
            grenzen.pop(-2)  # zu kurzes Endstück anhängen
        return list(zip(grenzen[:-1], grenzen[1:])), {
            "methode": f"feste Zeitfenster à {w:g} s"}

    X = _einheiten_merkmale(m)
    nov_s = _foote_novelty(X, scfg.kernel_beats)
    nov_e = _energie_novelty(m)
    k = min(len(nov_s), len(nov_e))
    nov = 0.65 * nov_s[:k] + 0.35 * nov_e[:k]
    zeit = m.frame_zu_zeit(m.einheiten[:k])

    # Lokale Maxima als Kandidaten
    kand = [i for i in range(1, k - 1)
            if nov[i] >= nov[max(0, i - 4):i + 5].max() and nov[i] > 0.12]
    kand.sort(key=lambda i: -nov[i])
    gewaehlt = [0.0, dauer]
    for i in kand:
        t = float(zeit[i])
        if all(abs(t - g) >= scfg.min_segment_s for g in gewaehlt):
            gewaehlt.append(t)
    gewaehlt.sort()

    # Zu lange Abschnitte gleichmäßig teilen
    final = [gewaehlt[0]]
    for a, b in zip(gewaehlt[:-1], gewaehlt[1:]):
        teile = int(np.ceil((b - a) / scfg.max_segment_s))
        for j in range(1, teile):
            final.append(a + j * (b - a) / teile)
        final.append(b)
    segs = list(zip(final[:-1], final[1:]))
    return segs, {
        "methode": "automatisch: Klangfarben-/Harmonie-Wechsel (Foote-Novelty auf "
                   "Beat-Ebene) kombiniert mit Lautheitssprüngen",
        "min_segment_s": scfg.min_segment_s, "max_segment_s": scfg.max_segment_s,
        "_novelty": nov, "_novelty_zeit": zeit, "_X": X}


# --------------------------------------------------------------------------- #
# 4. MESSWERTE PRO SEGMENT
# --------------------------------------------------------------------------- #
def _frames(m: _Messungen, t0: float, t1: float) -> slice:
    a = int(librosa.time_to_frames(t0, sr=m.sr, hop_length=m.hop))
    b = int(librosa.time_to_frames(t1, sr=m.sr, hop_length=m.hop))
    return slice(max(0, a), max(a + 1, min(m.T, b)))


def _messe_dynamik(m: _Messungen, sl: slice, t0: float, t1: float) -> dict:
    rms = m.rms[sl]
    rms_db = _db(np.mean(rms ** 2))
    y = m.y[int(t0 * m.sr):max(int(t0 * m.sr) + 1, int(t1 * m.sr))]
    peak = 20 * np.log10(max(np.max(np.abs(y)), 1e-6))
    aktiv = m.rms_db[sl][m.rms_db[sl] > -70]
    umfang = float(np.percentile(aktiv, 95) - np.percentile(aktiv, 10)) if aktiv.size > 4 else 0.0
    # Lautheitsverlauf: lineare Regression über die Zeit
    t = m.times[sl]
    if len(t) > 4:
        steigung = np.polyfit(t - t[0], m.rms_db[sl], 1)[0]
        aenderung = float(steigung * (t[-1] - t[0]))
    else:
        aenderung = 0.0
    return {"rms_dbfs": rms_db, "peak_dbfs": peak, "crest_db": peak - rms_db,
            "umfang_db": umfang, "aenderung_db": aenderung,
            "a_pegel_db": float(_db(np.mean(10 ** (m.a_level_db[sl] / 10))))}


def _messe_frequenz(m: _Messungen, sl: slice) -> dict:
    band = m.band[:, sl].mean(axis=1)
    band_a = m.band_a[:, sl].mean(axis=1)
    gewicht = m.rms[sl] ** 2 + EPS
    tief_a = band_a[0] + band_a[1]
    hoch_a = band_a[4] + band_a[5] + band_a[6]
    return {
        "anteile": band / (band.sum() + EPS),
        "anteile_a": band_a / (band_a.sum() + EPS),
        "centroid_hz": float(np.average(m.centroid[sl], weights=gewicht)),
        "rolloff_hz": float(np.average(m.rolloff[sl], weights=gewicht)),
        "flatness": float(np.median(m.flatness[sl])),
        "kontrast_db": float(np.mean(m.contrast[sl])),
        "bass_hoehen_db": float(_db(tief_a) - _db(hoch_a)),
    }


def _messe_rhythmus(m: _Messungen, sl: slice, t0: float, t1: float) -> dict:
    dauer = max(t1 - t0, 1e-3)
    env = m.onset_env[sl]
    ons = m.onsets[(m.onsets >= sl.start) & (m.onsets < sl.stop)]
    dichte = len(ons) / dauer

    # Pulsklarheit: Autokorrelation der Onset-Kurve im Bereich 40–200 BPM
    e = env - env.mean()
    klarheit = 0.0
    if len(e) > 32 and np.dot(e, e) > EPS:
        ac = np.correlate(e, e, mode="full")[len(e) - 1:]
        ac /= ac[0]
        lo = int(60 / 200 * m.sr / m.hop)
        hi = min(len(ac) - 1, int(60 / 40 * m.sr / m.hop))
        if hi > lo:
            klarheit = float(np.max(ac[lo:hi]))

    # Synkopierung: Onset-Stärke zwischen den Schlägen vs. auf den Schlägen
    beats = m.beats[(m.beats >= sl.start) & (m.beats < sl.stop)]
    synk, regel, lokal = None, None, None
    if len(beats) >= 4:
        def stark(f):
            f = int(f)
            return float(m.onset_env[max(0, f - 1):f + 2].max())
        auf = [stark(b) for b in beats]
        zw = [stark((a + b) // 2) for a, b in zip(beats[:-1], beats[1:])]
        synk = float(np.mean(zw) / (np.mean(auf) + EPS))
        ibi = np.diff(beats)
        regel = float(np.std(ibi) / (np.mean(ibi) + EPS))
        lokal = 60.0 / (np.median(ibi) * m.hop / m.sr)

    perc = float(m.e_perc[sl].sum() / (m.e_perc[sl].sum() + m.e_harm[sl].sum() + EPS))
    return {"onsets_pro_s": dichte, "pulsklarheit": klarheit,
            "synkopierung": synk, "beat_schwankung": regel,
            "lokales_tempo": lokal, "perkussiv_anteil": perc,
            "anzahl_beats": int(len(beats))}


def schaetze_tonart(chroma_mittel: np.ndarray) -> dict:
    """Krumhansl-Schmuckler: Korrelation mit 24 Tonartprofilen."""
    c = chroma_mittel
    if np.std(c) < EPS:
        return {"name": "unbestimmt", "korrelation": 0.0}
    ergebnisse = []
    for root in range(12):
        for modus, profil in (("Dur", KK_DUR), ("Moll", KK_MOLL)):
            r = float(np.corrcoef(c, np.roll(profil, root))[0, 1])
            ergebnisse.append((r, root, modus))
    ergebnisse.sort(reverse=True)
    r, root, modus = ergebnisse[0]
    alt = [f"{TOENE_DE[x[1]]}-{x[2]} ({x[0]:.2f})" for x in ergebnisse[1:4]]
    if modus == "Dur":
        parallel = f"{TOENE_DE[(root + 9) % 12]}-Moll"
    else:
        parallel = f"{TOENE_DE[(root + 3) % 12]}-Dur"
    return {
        "name": f"{TOENE_DE[root]}-{modus}",
        "international": f"{TOENE_INT[root]} {'major' if modus == 'Dur' else 'minor'}",
        "grundton": TOENE_DE[root], "modus": modus, "root_index": root,
        "korrelation": r, "sicherheit": beschreibe_tonart_sicherheit(r),
        "alternativen": alt, "paralleltonart": parallel,
        "abstand_zur_zweiten": r - ergebnisse[1][0],
    }


def _messe_harmonie(m: _Messungen, sl: slice, scfg: SemanticConfig) -> dict:
    chroma = m.chroma[:, sl]
    mittel = chroma.mean(axis=1)
    p = mittel / (mittel.sum() + EPS)
    entropie = float(-(p * np.log2(p + EPS)).sum() / np.log2(12))

    akk = [a for a in m.akkorde if a["start"] >= sl.start and a["start"] < sl.stop]
    folge, zeiten = [], []
    for a in akk:
        if not folge or folge[-1] != a["akkord"]:
            folge.append(a["akkord"])
            zeiten.append(float(m.frame_zu_zeit(a["start"])))
    erkannt = [a for a in akk if a["akkord"] != "N"]
    wechsel = sum(1 for x, y in zip(akk[:-1], akk[1:]) if x["akkord"] != y["akkord"])
    takte = max(len(akk) / 4.0, 1e-3)
    spannung = float(np.mean([a["spannung"] for a in erkannt])) if erkannt else None
    haeufig = {}
    for a in erkannt:
        haeufig[a["akkord"]] = haeufig.get(a["akkord"], 0) + 1
    top = sorted(haeufig.items(), key=lambda kv: -kv[1])[:5]

    # Wie stark bewegt sich das Chroma von Beat zu Beat? (0 = identisch)
    sync = [m.chroma[:, a["start"]:a["ende"]].mean(axis=1) for a in akk]
    fluss = 0.0
    if len(sync) > 1:
        V = np.array(sync)
        V /= np.linalg.norm(V, axis=1, keepdims=True) + EPS
        fluss = float(np.mean(1 - np.sum(V[1:] * V[:-1], axis=1)))

    return {"chroma_mittel": mittel, "entropie": entropie,
            "tonart": schaetze_tonart(mittel),
            "folge": folge[:scfg.max_akkorde_pro_segment],
            "folge_zeiten": zeiten[:scfg.max_akkorde_pro_segment],
            "wechsel_pro_takt": wechsel / takte,
            "anteil_ohne_akkord": 1 - len(erkannt) / max(len(akk), 1),
            "spannung": spannung, "haeufigste": top, "chroma_fluss": fluss,
            "anzahl_akkorde": len(set(a["akkord"] for a in erkannt))}


# --------------------------------------------------------------------------- #
# 5. STRUKTUR: Ähnlichkeit, Labels (A B A' …), vermutete Rolle
# --------------------------------------------------------------------------- #
def _segment_aehnlichkeit(m: _Messungen, segs, info) -> np.ndarray:
    """Ähnlichkeit 0..1 zwischen Segmenten aus Klangfarbe, Harmonie, Energie."""
    vek = []
    for t0, t1 in segs:
        sl = _frames(m, t0, t1)
        mf = m.mfcc[1:14, sl].mean(axis=1)
        mf_sd = m.mfcc[1:14, sl].std(axis=1)
        ch = m.chroma[:, sl].mean(axis=1)
        ch = ch / (ch.sum() + EPS)
        e = _db(np.mean(m.rms[sl] ** 2))
        vek.append(np.concatenate([mf, 0.5 * mf_sd, 60 * ch, [e]]))
    V = np.array(vek)
    V = (V - V.mean(axis=0)) / (V.std(axis=0) + 1e-6)
    n = len(segs)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            D[i, j] = np.sqrt(np.mean((V[i] - V[j]) ** 2))
    return np.exp(-D ** 2 / 2.0)  # Distanz → Ähnlichkeit


def strukturiere(segs, mess, A: np.ndarray) -> list[dict]:
    """Vergibt Buchstaben für wiederkehrende Teile und rät die Funktion."""
    n = len(segs)
    labels, basis = [None] * n, [None] * n
    naechster = 0
    for i in range(n):
        kand = [(A[i, j], j) for j in range(i) if A[i, j] >= 0.55]
        if kand:
            s, j = max(kand)
            root = basis[j] if basis[j] is not None else j
            basis[i] = root
            labels[i] = labels[root].rstrip("'") + ("" if s >= 0.75 else "'")
        else:
            labels[i] = chr(ord("A") + naechster % 26)
            naechster += 1

    energie = np.array([d["dyn"]["rms_dbfs"] for d in mess])
    med = np.median(energie)
    stamm = [l.rstrip("'") for l in labels]
    zaehl = {l: stamm.count(l) for l in set(stamm)}
    wiederholt = [l for l, c in zaehl.items() if c >= 2]
    lautester_wdh = max(wiederholt, key=lambda l: np.mean(
        [energie[i] for i in range(n) if stamm[i] == l])) if wiederholt else None

    rollen = []
    for i in range(n):
        dur = segs[i][1] - segs[i][0]
        e = energie[i]
        aend = mess[i]["dyn"]["aenderung_db"]
        if i == 0 and (e < med - 2 or dur < 20) and n > 2:
            r = "Intro"
        elif i == n - 1 and n > 2 and (e < med - 2 or aend < -4):
            r = "Outro"
        elif stamm[i] == lautester_wdh and e >= med - 1:
            r = "Refrain/Hook-Kandidat (wiederkehrend, energiereich)"
        elif i + 1 < n and stamm[i + 1] == lautester_wdh and aend > 2 and stamm[i] != lautester_wdh:
            r = "Pre-Chorus/Build-up (steigert sich vor dem Refrain)"
        elif zaehl[stamm[i]] >= 2:
            r = "Strophen-Kandidat (wiederkehrend)"
        elif e < med - 4 and 0 < i < n - 1:
            r = "Breakdown/Bridge (ruhiger Kontrastteil)"
        elif 0 < i < n - 1:
            r = "Bridge/Zwischenteil (einmalig)"
        else:
            r = "eigenständiger Teil"
        aehnl = None
        if n > 1:
            j = int(np.argmax([A[i, k] if k != i else -1 for k in range(n)]))
            aehnl = {"segment": j + 1, "aehnlichkeit": _r(A[i, j])}
        rollen.append({"label": labels[i], "rolle_vermutet": r,
                       "aehnlichstes_segment": aehnl,
                       "wiederholung_von_segment": (basis[i] + 1) if basis[i] is not None else None})
    return rollen


# --------------------------------------------------------------------------- #
# 6. SEGMENT-OBJEKTE BAUEN
# --------------------------------------------------------------------------- #
def _bauen_dynamik(d: dict, song_db: float) -> dict:
    stufe = beschreibe_lautstaerke(d["rms_dbfs"])
    rel = d["rms_dbfs"] - song_db
    return {
        "stufe": stufe["stufe"], "bezeichnung": stufe["name"],
        "beschreibung": stufe["bild"],
        "relativ_zum_song": beschreibe_relative_lautstaerke(rel),
        "verlauf_im_segment": beschreibe_verlauf(d["aenderung_db"]),
        "kompression": beschreibe_kompression(d["crest_db"]),
        "messwerte": {"rms_dbfs": _r(d["rms_dbfs"], 1), "peak_dbfs": _r(d["peak_dbfs"], 1),
                      "crest_faktor_db": _r(d["crest_db"], 1),
                      "differenz_zum_songmittel_db": _r(rel, 1),
                      "pegel_aenderung_im_segment_db": _r(d["aenderung_db"], 1),
                      "schwankungsbreite_db": _r(d["umfang_db"], 1)},
    }


def _bauen_frequenz(f: dict, song_f: dict) -> dict:
    anteile = {BAENDER[i][0]: {"band": f"{BAENDER[i][1]} ({BAENDER[i][2]}–{BAENDER[i][3]} Hz)",
                               "physikalisch_prozent": _r(100 * f["anteile"][i], 1),
                               "wahrgenommen_prozent": _r(100 * f["anteile_a"][i], 1)}
               for i in range(len(BAENDER))}
    schwer = int(np.argmax(f["anteile_a"]))
    auff = []
    a, aa = f["anteile"], f["anteile_a"]
    if a[0] > 0.12:
        auff.append("tiefer Sub-Bass (z. B. 808 oder Synth-Bass) – im Club körperlich spürbar")
    if aa[2] > 0.20:
        auff.append("viel Energie in den unteren Mitten – dicht, leicht mulmig")
    if aa[4] > 0.30:
        auff.append("ausgeprägte obere Mitten – bissig, aggressiv, durchsetzungsstark")
    if aa[6] > 0.15:
        auff.append("viel Brillanz – glänzend, luftig, zischende Hi-Hats oder Becken")
    if f["rolloff_hz"] < 2500:
        auff.append("Höhen fehlen weitgehend – gedämpft, gefiltert oder Lo-Fi")
    # Vergleich zum Song
    dz = f["centroid_hz"] - song_f["centroid_hz"]
    if dz > 400:
        auff.append(f"deutlich heller als der Song-Durchschnitt (+{dz:.0f} Hz)")
    elif dz < -400:
        auff.append(f"deutlich dunkler als der Song-Durchschnitt ({dz:.0f} Hz)")
    db_diff = f["bass_hoehen_db"] - song_f["bass_hoehen_db"]
    if db_diff > 4:
        auff.append("basslastiger als der Rest des Songs")
    elif db_diff < -4:
        auff.append("weniger Bass als der Rest des Songs (z. B. Filter, Breakdown)")

    hell = beschreibe_helligkeit(f["centroid_hz"])
    bh = beschreibe_bass_hoehen(f["bass_hoehen_db"])
    return {
        "zusammenfassung": f"{hell}; {bh}.",
        "helligkeit": hell,
        "bass_vs_hoehen": bh,
        "wahrnehmungsschwerpunkt": f"{BAENDER[schwer][1]} – {BAENDER[schwer][4]}",
        "klangtextur": beschreibe_textur(f["flatness"]),
        "durchhoerbarkeit": beschreibe_durchhoerbarkeit(f["kontrast_db"]),
        "auffaelligkeiten": auff,
        "frequenzbaender": anteile,
        "messwerte": {"spektraler_schwerpunkt_hz": _r(f["centroid_hz"], 0),
                      "rolloff_85_hz": _r(f["rolloff_hz"], 0),
                      "bass_zu_hoehen_wahrgenommen_db": _r(f["bass_hoehen_db"], 1),
                      "spektrale_flachheit": _r(f["flatness"], 4),
                      "spektraler_kontrast_db": _r(f["kontrast_db"], 1)},
    }


def _tanzbarkeit(r: dict, tempo: float) -> float:
    tempo_fit = np.exp(-((tempo - 120) / 35) ** 2)
    if r["synkopierung"] is None:
        return 0.2 * tempo_fit
    return _clip01(0.35 * _norm(r["pulsklarheit"], 0.15, 0.7) + 0.25 * tempo_fit
                   + 0.2 * _norm(r["perkussiv_anteil"], 0.15, 0.6)
                   + 0.2 * _norm(r["onsets_pro_s"], 1, 4))


def _bauen_rhythmus(r: dict, tempo_global: float) -> dict:
    tempo_hinweis = None
    if r["lokales_tempo"]:
        q = r["lokales_tempo"] / tempo_global
        if 0.45 < q < 0.55:
            tempo_hinweis = "Half-Time-Feel – fühlt sich halb so schnell an"
        elif 1.8 < q < 2.2:
            tempo_hinweis = "Double-Time-Feel – fühlt sich doppelt so schnell an"
        elif abs(q - 1) > 0.06:
            tempo_hinweis = f"Tempo weicht ab ({r['lokales_tempo']:.0f} statt {tempo_global:.0f} BPM)"
        else:
            tempo_hinweis = "entspricht dem Grundtempo"
    elif r["anzahl_beats"] < 4:
        tempo_hinweis = "kein Beat erkennbar (frei, ambient oder sehr kurz)"

    tanz = _tanzbarkeit(r, tempo_global)
    dichte = beschreibe_dichte(r["onsets_pro_s"])
    puls = beschreibe_puls(r["pulsklarheit"])
    synk = beschreibe_synkopierung(r["synkopierung"]) if r["synkopierung"] is not None else "nicht bestimmbar"
    perc = beschreibe_perkussivitaet(r["perkussiv_anteil"])
    stabil = None
    if r["beat_schwankung"] is not None:
        stabil = _stufe(r["beat_schwankung"], [
            (0.03, "metronomisch exakt (programmiert/Clicktrack)"),
            (0.08, "sehr stabil, live eingespielt oder leicht menschlich"),
            (0.15, "leicht schwankend, lebendig"),
            (np.inf, "frei/rubato oder Tempowechsel"),
        ])[0]
    return {
        "zusammenfassung": f"{dichte}; {puls}.",
        "dichte": dichte, "puls": puls, "synkopierung": synk,
        "perkussivitaet": perc, "tempo_stabilitaet": stabil,
        "lokales_tempo": tempo_hinweis,
        "tanzbarkeit": {"wert_0_1": _r(tanz), "beschreibung": beschreibe_tanzbarkeit(tanz)},
        "messwerte": {"einsaetze_pro_sekunde": _r(r["onsets_pro_s"], 2),
                      "pulsklarheit_0_1": _r(r["pulsklarheit"]),
                      "offbeat_zu_onbeat": _r(r["synkopierung"]),
                      "perkussiver_energieanteil": _r(r["perkussiv_anteil"]),
                      "beat_intervall_variation": _r(r["beat_schwankung"], 3),
                      "lokales_tempo_bpm": _r(r["lokales_tempo"], 1),
                      "beats_im_segment": r["anzahl_beats"]},
    }


def _bauen_harmonie(h: dict, tonart_global: dict) -> dict:
    t = h["tonart"]
    bew = beschreibe_harmonische_bewegung(h["wechsel_pro_takt"])
    klar = beschreibe_tonale_klarheit(h["entropie"])
    spann = beschreibe_spannung(h["spannung"]) if h["spannung"] is not None else "nicht bestimmbar"
    if h["anteil_ohne_akkord"] > 0.6:
        bew = ("kaum klare Akkorde erkennbar – Sprechgesang, Perkussion oder Geräusch "
               "prägen den Abschnitt; " + bew)
    modulation = None
    if t.get("name") not in (None, "unbestimmt") and t["korrelation"] >= 0.55 \
            and t["name"] != tonart_global.get("name") and tonart_global.get("korrelation", 0) >= 0.45:
        if t["name"] == tonart_global.get("paralleltonart"):
            modulation = f"Wechsel in die Paralleltonart {t['name']} – Farbwechsel bei gleichem Tonmaterial"
        else:
            modulation = f"lokal in {t['name']} statt {tonart_global['name']} – Modulation oder Ausweichung"
    if t.get("modus") == "Dur":
        farbe = "Dur-Färbung: tendenziell hell, offen, zuversichtlich"
    elif t.get("modus") == "Moll":
        farbe = "Moll-Färbung: tendenziell dunkel, ernst, melancholisch oder spannungsvoll"
    else:
        farbe = "Tongeschlecht unklar"
    folge = [{"zeit": _mmss(z), "akkord": a} for a, z in zip(h["folge"], h["folge_zeiten"])]
    return {
        "zusammenfassung": f"{bew.split(' – ')[0]}; {farbe.split(':')[0]}.",
        "stabilitaet": bew,
        "tonalitaet": klar,
        "lokale_tonart": {"name": t.get("name"), "international": t.get("international"),
                          "sicherheit": t.get("sicherheit"), "korrelation": _r(t.get("korrelation"))},
        "tongeschlecht_wirkung": farbe,
        "modulation": modulation,
        "spannung": spann,
        "akkordfolge_geschaetzt": folge,
        "haeufigste_akkorde": [a for a, _ in h["haeufigste"]],
        "staerkste_tonklassen": [TOENE_INT[i] for i in np.argsort(-h["chroma_mittel"])[:4]],
        "messwerte": {"akkordwechsel_pro_takt": _r(h["wechsel_pro_takt"]),
                      "anteil_ohne_klaren_akkord": _r(h["anteil_ohne_akkord"]),
                      "tonklassen_entropie_0_1": _r(h["entropie"], 3),
                      "chroma_bewegung_0_1": _r(h["chroma_fluss"], 3),
                      "mittlere_akkordspannung_0_1": _r(h["spannung"]),
                      "verschiedene_akkorde": h["anzahl_akkorde"]},
    }


def _emotion_werte(dyn: dict, f: dict, r: dict, h: dict, tempo: float) -> tuple[float, float]:
    erregung = np.mean([
        _norm(tempo, 60, 170),
        _norm(dyn["rms_dbfs"], -30, -8),
        _norm(r["onsets_pro_s"], 0.5, 6),
        _norm(f["centroid_hz"], 1000, 3800),
        _norm(r["perkussiv_anteil"], 0.1, 0.6),
    ])
    t = h["tonart"]
    modus = 0.0
    if t.get("modus"):
        sicher = _norm(t["korrelation"], 0.3, 0.8)
        modus = (1 if t["modus"] == "Dur" else -1) * sicher
    spannung = h["spannung"] if h["spannung"] is not None else 0.3
    valenz = 0.5 + 0.22 * modus + 0.12 * (_norm(tempo, 70, 150) - 0.5) \
        + 0.10 * (_norm(f["centroid_hz"], 1000, 3800) - 0.5) - 0.25 * (spannung - 0.25) \
        - 0.08 * (_norm(f["bass_hoehen_db"], -15, 5) - 0.5)
    return _clip01(valenz), _clip01(erregung)


def _vergleich(vor: dict, jetzt: dict) -> str:
    teile = []
    de = jetzt["dyn"]["rms_dbfs"] - vor["dyn"]["rms_dbfs"]
    if de > 6:
        teile.append(f"schlagartig lauter (+{de:.1f} dB) – wirkt wie ein Ausbruch/Drop")
    elif de > 2.5:
        teile.append(f"lauter (+{de:.1f} dB)")
    elif de < -6:
        teile.append(f"deutlich leiser ({de:.1f} dB) – Rückzug oder Break")
    elif de < -2.5:
        teile.append(f"leiser ({de:.1f} dB)")
    dc = jetzt["freq"]["centroid_hz"] - vor["freq"]["centroid_hz"]
    if dc > 350:
        teile.append("heller/brillanter")
    elif dc < -350:
        teile.append("dunkler/gedeckter")
    db = jetzt["freq"]["bass_hoehen_db"] - vor["freq"]["bass_hoehen_db"]
    if db > 4:
        teile.append("mehr Bassgewicht")
    elif db < -4:
        teile.append("weniger Bass (gefiltert/ausgedünnt)")
    dd = jetzt["rhy"]["onsets_pro_s"] - vor["rhy"]["onsets_pro_s"]
    if dd > 1.0:
        teile.append("rhythmisch dichter")
    elif dd < -1.0:
        teile.append("rhythmisch ruhiger")
    dp = jetzt["rhy"]["perkussiv_anteil"] - vor["rhy"]["perkussiv_anteil"]
    if dp > 0.12:
        teile.append("Drums treten stärker hervor")
    elif dp < -0.12:
        teile.append("Drums treten zurück")
    dw = jetzt["har"]["wechsel_pro_takt"] - vor["har"]["wechsel_pro_takt"]
    if dw > 0.4:
        teile.append("harmonisch bewegter")
    elif dw < -0.4:
        teile.append("harmonisch ruhiger")
    tv, tj = vor["har"]["tonart"].get("name"), jetzt["har"]["tonart"].get("name")
    if tv != tj and jetzt["har"]["tonart"].get("korrelation", 0) > 0.55 \
            and vor["har"]["tonart"].get("korrelation", 0) > 0.55:
        teile.append(f"Tonartwechsel {tv} → {tj}")
    if not teile:
        return "Kaum Veränderung – setzt das Vorherige fort."
    text = ", ".join(teile)
    return text[0].upper() + text[1:] + "."


def _segment_text(seg: dict) -> str:
    z, s = seg["zeitspanne"], seg["struktur"]
    d, f = seg["dynamisches_level"], seg["frequenz_charakter"]
    r, h, e = seg["rhythmische_aktivitaet"], seg["harmonische_wirkung"], seg["emotionale_wirkung"]
    akk = " – ".join(a["akkord"] for a in h["akkordfolge_geschaetzt"][:8] if a["akkord"] != "N")
    t = (f"{z['text']} (Teil {s['label']}, vermutlich {s['rolle_vermutet'].split(' (')[0]}): "
         f"{d['bezeichnung']} ({d['stufe']}) – {d['beschreibung']}, {d['relativ_zum_song']}; "
         f"{d['verlauf_im_segment']}. Klang: {f['helligkeit']}, {f['bass_vs_hoehen'].split(' – ')[0]}. "
         f"Rhythmus: {r['dichte']}, {r['puls']}, {r['perkussivitaet'].split(' – ')[0]}. "
         f"Harmonik: {h['stabilitaet'].split(' – ')[0]}")
    if h["lokale_tonart"]["name"] and h["lokale_tonart"]["sicherheit"] != beschreibe_tonart_sicherheit(0):
        t += f", um {h['lokale_tonart']['name']}"
    if akk:
        t += f" (geschätzt: {akk})"
    t += f". Wirkung: {e['stimmung']} – {e['assoziationen']}."
    if seg.get("gesang_details", {}).get("vorhanden"):
        t += f" Gesang: {seg['gesangs_charakter']}"
    syn = seg.get("text_musik_synergie")
    if syn and syn.get("beschreibung"):
        t += f" Text/Musik: {syn['beschreibung']}"
    return t


# --------------------------------------------------------------------------- #
# 7. EREIGNISSE UND KURVEN
# --------------------------------------------------------------------------- #
def _kurzzeit_lautheit(m: _Messungen, fenster_s: float) -> tuple[np.ndarray, np.ndarray]:
    n = max(1, int(round(fenster_s * m.sr / m.hop)))
    k = m.T // n
    if k == 0:
        return np.array([0.0]), np.array([_db(np.mean(m.rms ** 2))])
    e = (m.rms[:k * n] ** 2).reshape(k, n).mean(axis=1)
    t = (np.arange(k) + 0.5) * n * m.hop / m.sr
    return t, _db(e)


def finde_ereignisse(m: _Messungen) -> list[dict]:
    ev = []
    # Sprünge der 1-s-Lautheit (Drops, Breaks)
    t, l = _kurzzeit_lautheit(m, 1.0)
    if len(l) > 4:
        vor = np.convolve(l, np.ones(2) / 2, mode="same")
        sprung = np.zeros_like(l)
        for i in range(2, len(l) - 2):
            sprung[i] = l[i:i + 2].mean() - l[i - 2:i].mean()
        idx = np.argsort(-np.abs(sprung))
        genommen = []
        for i in idx[:30]:
            if abs(sprung[i]) < 6 or any(abs(i - g) < 4 for g in genommen):
                continue
            genommen.append(i)
            zeit = t[i] - 0.5
            if sprung[i] > 0:
                ev.append({"zeit": _mmss(zeit), "zeit_s": _r(zeit, 1), "typ": "Einsatz/Drop",
                           "beschreibung": f"plötzlicher Energieanstieg um {sprung[i]:.1f} dB – Einsatz, Drop oder Refrainbeginn"})
            else:
                ev.append({"zeit": _mmss(zeit), "zeit_s": _r(zeit, 1), "typ": "Break/Rückzug",
                           "beschreibung": f"abrupter Energieabfall um {abs(sprung[i]):.1f} dB – Break, Pause oder Ende eines Teils"})
            if len(genommen) >= 8:
                break
        _ = vor
    # Pausen/Stille (≥ 0,4 s unter -50 dBFS)
    still = m.rms_db < -50
    i, mind = 0, int(0.4 * m.sr / m.hop)
    while i < m.T:
        if still[i]:
            j = i
            while j < m.T and still[j]:
                j += 1
            if j - i >= mind and i > 0 and j < m.T:
                ev.append({"zeit": _mmss(m.times[i]), "zeit_s": _r(m.times[i], 1), "typ": "Stille",
                           "beschreibung": f"Pause/Stille von {(j - i) * m.hop / m.sr:.1f} s – bewusster Spannungsmoment"})
            i = j
        else:
            i += 1
    # Stärkste Akzente
    if len(m.onsets):
        st = m.onset_env[m.onsets]
        gewaehlt = []
        for f in m.onsets[np.argsort(-st)]:
            if all(abs(m.times[f] - m.times[g]) > 10 for g in gewaehlt):
                gewaehlt.append(f)
            if len(gewaehlt) >= 3:
                break
        for f in gewaehlt:
            ev.append({"zeit": _mmss(m.times[f]), "zeit_s": _r(m.times[f], 2), "typ": "Akzent",
                       "beschreibung": "einer der drei stärksten Einzelanschläge des Songs"})
    ev.sort(key=lambda e: e["zeit_s"])
    return ev


def berechne_kurven(m: _Messungen, schritt: float) -> dict:
    n = max(1, int(round(schritt * m.sr / m.hop)))
    k = max(1, m.T // n)
    def blk(x, f=np.mean):
        return [f(x[i * n:(i + 1) * n]) for i in range(k)]
    laut = [_r(_db(np.mean(m.rms[i * n:(i + 1) * n] ** 2)), 1) for i in range(k)]
    hell = [_r(v, 0) for v in blk(m.centroid, np.median)]
    tief = m.band_a[0] + m.band_a[1]
    bass = [_r(100 * np.sum(tief[i * n:(i + 1) * n]) / (np.sum(m.band_a[:, i * n:(i + 1) * n]) + EPS), 1)
            for i in range(k)]
    on = np.zeros(m.T)
    on[m.onsets] = 1
    dichte = [_r(v * (m.sr / m.hop), 1) for v in blk(on)]
    perc = [_r(np.sum(m.e_perc[i * n:(i + 1) * n]) /
               (np.sum(m.e_perc[i * n:(i + 1) * n]) + np.sum(m.e_harm[i * n:(i + 1) * n]) + EPS), 2)
            for i in range(k)]
    akk = []
    for i in range(k):
        mitte = (i + 0.5) * n
        a = next((x["akkord"] for x in m.akkorde if x["start"] <= mitte < x["ende"]), "N")
        akk.append(a)
    return {"aufloesung_s": schritt,
            "erklaerung": "Index i entspricht der Zeit i × aufloesung_s Sekunden.",
            "lautheit_dbfs": laut, "helligkeit_hz": hell,
            "bassanteil_wahrgenommen_prozent": bass,
            "einsaetze_pro_sekunde": dichte, "perkussiv_anteil": perc,
            "akkord_geschaetzt": akk}


# --------------------------------------------------------------------------- #
# 8. GESAMTBERICHT
# --------------------------------------------------------------------------- #
GLOSSAR = {
    "dBFS": "Dezibel relativ zum digitalen Maximum (0 dBFS). -10 ist laut, -40 leise. Digitaler Pegel, nicht Schalldruck im Raum.",
    "RMS": "Effektivwert – mittlere Energie, entspricht grob der empfundenen Lautstärke.",
    "Crest-Faktor": "Abstand Spitzenpegel zu Mittelwert. Klein = stark komprimiert/platt, groß = dynamisch.",
    "A-Gewichtung": "Filter nach der menschlichen Hörkurve: tiefe und sehr hohe Frequenzen zählen weniger, 1–5 kHz voll.",
    "Spektraler Schwerpunkt": "Mittlere Frequenz des Klangs – der wichtigste Messwert für empfundene Helligkeit.",
    "Spektrale Flachheit": "0 = reine Töne, 1 = Rauschen.",
    "Spektraler Kontrast": "Abstand zwischen Spitzen und Tälern im Spektrum – hoch = klar getrennte Klänge.",
    "Onset": "Einsatzzeitpunkt eines neuen Klangs (Anschlag, Silbe, Drum-Hit).",
    "Pulsklarheit": "Wie regelmäßig sich die Einsätze wiederholen (0–1).",
    "Synkopierung": "Akzente zwischen den Schlägen statt auf ihnen – erzeugt Groove.",
    "Chroma": "Energie der 12 Tonklassen unabhängig von der Oktave.",
    "Tonklassen-Entropie": "0 = ein Ton dominiert, 1 = alle 12 Töne gleich stark (atonal/Geräusch).",
    "Valenz/Erregung": "Emotionsmodell nach Russell: Valenz = negativ↔positiv, Erregung = ruhig↔aufgewühlt (je 0–1).",
    "Labels A/B/A'": "Gleiche Buchstaben = ähnlicher Abschnitt (Wiederholung), Strich = Variante.",
    "N (Akkord)": "Kein klarer Akkord erkennbar.",
}

METHODIK = [
    "Audio wird als Mono mit fester Sample-Rate analysiert; Stereo-Breite und Raumwirkung fehlen daher.",
    "Lautstärke ist der digitale Pegel (dBFS) – wie laut es beim Hören ist, hängt von der Wiedergabe ab.",
    "Frequenz-Wahrnehmung nutzt die A-Gewichtung (Kurve gleicher Lautheit bei ca. 40 phon); bei lautem Hören wird Bass stärker empfunden.",
    "Tonart nach Krumhansl-Schmuckler, Akkorde per Schablonenvergleich auf Beat-Ebene – Schätzungen mit typischen Verwechslungen (Paralleltonart, Quinte, Dur/Moll).",
    "Tempo per Beat-Tracking; halbe/doppelte Tempi sind ein bekanntes Problem.",
    "Segmentgrenzen aus Klangfarben- und Harmoniewechseln plus Lautheitssprüngen; Rollen (Refrain, Strophe …) sind Vermutungen.",
    "Kein Liedtext, keine Instrumenten- oder Stimmerkennung, kein Genre-Klassifikator.",
    "Emotionen sind Heuristiken aus Musikpsychologie-Faustregeln, keine gemessenen Gefühle.",
]

HINWEISE_LLM = (
    "Diese Datei beschreibt ein Musikstück so, wie ein menschlicher Hörer es "
    "wahrnehmen würde. Felder mit Worten sind Interpretationen nach festen Regeln; "
    "'messwerte' enthalten die zugrunde liegenden Zahlen. 'zeitlicher_verlauf' "
    "erzählt den Song chronologisch; 'kurven' liefert 1 Wert pro Sekunde für "
    "feinere Fragen. Alles mit 'geschaetzt' oder 'vermutet' ist unsicher. "
    "Beantworte Fragen zur Musik auf dieser Grundlage und kennzeichne Unsicherheiten."
)


def build_report(feats: pa.PerceptualFeatures, cfg: pa.FeatureConfig,
                 scfg: Optional[SemanticConfig] = None,
                 progress: ProgressFn = lambda p, m: None,
                 lyrics: Optional["vo.Lyrics"] = None) -> dict:
    """Hauptfunktion: Features → vollständiger LLM-Bericht (dict)."""
    scfg = scfg or SemanticConfig()
    progress(0.0, "Messe Klang, Lautheit, Rhythmus …")
    m = _Messungen(feats, cfg)

    progress(0.35, "Segmentiere den Song …")
    segs, seg_info = segmentieren(m, scfg)

    progress(0.42, "Analysiere Gesang (Tonhöhe, Präsenz) …")
    gk = vo.gesangs_kurven(m)
    if lyrics is not None and lyrics.leer:
        lyrics = None
    if lyrics is not None:
        vo.verteile_ohne_zeiten(lyrics, gk.aktiv, m.times, m.dauer)
    hooks = vo.finde_hooks(lyrics) if lyrics else {}
    fr = m.sr / m.hop

    progress(0.5, "Werte Segmente aus …")
    mess = []
    for t0, t1 in segs:
        sl = _frames(m, t0, t1)
        mess.append({"dyn": _messe_dynamik(m, sl, t0, t1),
                     "freq": _messe_frequenz(m, sl),
                     "rhy": _messe_rhythmus(m, sl, t0, t1),
                     "har": _messe_harmonie(m, sl, scfg)})

    ganz = slice(0, m.T)
    g_dyn = _messe_dynamik(m, ganz, 0, m.dauer)
    g_freq = _messe_frequenz(m, ganz)
    g_rhy = _messe_rhythmus(m, ganz, 0, m.dauer)
    g_har = _messe_harmonie(m, ganz, SemanticConfig(max_akkorde_pro_segment=10_000))
    tonart = g_har["tonart"]

    progress(0.7, "Erkenne Struktur und Wiederholungen …")
    A = _segment_aehnlichkeit(m, segs, seg_info)
    rollen = strukturiere(segs, mess, A)

    progress(0.8, "Übersetze in Sprache …")
    verlauf = []
    for i, ((t0, t1), d) in enumerate(zip(segs, mess)):
        val, err = _emotion_werte(d["dyn"], d["freq"], d["rhy"], d["har"], m.tempo)
        seg = {
            "index": i + 1,
            "zeitspanne": {"start": _mmss(t0), "ende": _mmss(t1),
                           "text": f"{_mmss(t0)}–{_mmss(t1)}",
                           "start_s": _r(t0, 2), "ende_s": _r(t1, 2), "dauer_s": _r(t1 - t0, 2)},
            "struktur": rollen[i],
            "dynamisches_level": _bauen_dynamik(d["dyn"], g_dyn["rms_dbfs"]),
            "frequenz_charakter": _bauen_frequenz(d["freq"], g_freq),
            "rhythmische_aktivitaet": _bauen_rhythmus(d["rhy"], m.tempo),
            "harmonische_wirkung": _bauen_harmonie(d["har"], tonart),
            "emotionale_wirkung": beschreibe_emotion(val, err),
            "veraenderung_zum_vorherigen": _vergleich(mess[i - 1], d) if i else "Beginn des Stücks.",
        }
        # ---- Gesang, Lyrics, Synergie
        sl = _frames(m, t0, t1)
        zeilen = vo.zeilen_im_segment(lyrics, t0, t1)
        g = vo.messe_gesang(gk, sl, fr)
        ges = vo.beschreibe_gesang(g, gk.referenz["f0_median"], bool(zeilen))
        gesungen = sum(min(z.ende, t1) - max(z.start, t0) for z, _ in zeilen)
        text = vo.analysiere_text([z for z, _ in zeilen], gesungen, set(hooks)) if zeilen else None
        lyr, detail = vo.lyrics_feld(lyrics, zeilen, hooks, ges["vorhanden"])
        seg["gesungene_lyrics"] = lyr
        seg["lyrics_details"] = detail
        seg["gesangs_charakter"] = ges["gesangs_charakter"]
        seg["gesang_details"] = ges
        seg["text_analyse"] = _text_feld(text)
        seg["text_musik_synergie"] = vo.text_musik_synergie(
            val, err, ges, text, rollen[i]["rolle_vermutet"], m.tempo)
        seg["beschreibung"] = _segment_text(seg)
        verlauf.append(seg)

    # ---------- Gesamtwerte
    t_lra, l_lra = _kurzzeit_lautheit(m, 3.0)
    aktiv = l_lra[l_lra > -60]
    lra = float(np.percentile(aktiv, 95) - np.percentile(aktiv, 10)) if aktiv.size > 3 else 0.0
    gval, gerr = _emotion_werte(g_dyn, g_freq, g_rhy, g_har, m.tempo)
    seg_tempi = [d["rhy"]["lokales_tempo"] for d in mess if d["rhy"]["lokales_tempo"]]
    tempo_stab = "stabil über den ganzen Song"
    if seg_tempi and (max(seg_tempi) - min(seg_tempi)) > 0.08 * m.tempo:
        tempo_stab = f"wechselnd ({min(seg_tempi):.0f}–{max(seg_tempi):.0f} BPM je Abschnitt)"

    energie = np.array([d["dyn"]["rms_dbfs"] for d in mess])
    hoch, tief = int(np.argmax(energie)), int(np.argmin(energie))
    form = " ".join(r["label"] for r in rollen)
    bogen = _spannungsbogen(energie, segs)

    stufe = beschreibe_lautstaerke(g_dyn["rms_dbfs"])
    tempo = beschreibe_tempo(m.tempo)
    haeufig = [a for a, _ in g_har["haeufigste"]]

    metadaten = {
        "datei": Path(feats.meta.get("source", "")).name,
        "dauer": {"sekunden": _r(m.dauer, 1), "text": _mmss(m.dauer)},
        "analyse": {"datum": _dt.datetime.now().isoformat(timespec="seconds"),
                    "sample_rate_hz": m.sr, "a_gewichtung_im_mel": cfg.a_weighting,
                    "segmentierung": seg_info["methode"]},
        "tempo": {**tempo, "beats_gesamt": int(len(m.beats)), "stabilitaet": tempo_stab},
        "tonart": {k: (_r(v, 3) if isinstance(v, float) else v) for k, v in tonart.items()
                   if k not in ("root_index",)},
        "tongeschlecht_wirkung": ("Dur: tendenziell hell, offen, zuversichtlich" if tonart.get("modus") == "Dur"
                                  else "Moll: tendenziell dunkel, ernst, melancholisch oder spannungsvoll"
                                  if tonart.get("modus") == "Moll" else "unbestimmt"),
        "gesamtdynamik": {
            "stufe": stufe["stufe"], "bezeichnung": stufe["name"], "beschreibung": stufe["bild"],
            "kompression": beschreibe_kompression(g_dyn["crest_db"]),
            "laut_leise_kontraste": beschreibe_dynamikumfang(lra),
            "messwerte": {"rms_dbfs": _r(g_dyn["rms_dbfs"], 1), "peak_dbfs": _r(g_dyn["peak_dbfs"], 1),
                          "crest_faktor_db": _r(g_dyn["crest_db"], 1),
                          "dynamikumfang_db_p95_p10_3s": _r(lra, 1)},
        },
        "klangcharakter": _bauen_frequenz(g_freq, g_freq),
        "rhythmus": _bauen_rhythmus(g_rhy, m.tempo),
        "harmonik": {
            "bewegung": beschreibe_harmonische_bewegung(g_har["wechsel_pro_takt"]),
            "tonalitaet": beschreibe_tonale_klarheit(g_har["entropie"]),
            "spannung": beschreibe_spannung(g_har["spannung"]) if g_har["spannung"] is not None else "nicht bestimmbar",
            "akkordvorrat_geschaetzt": haeufig,
            "anzahl_verschiedener_akkorde": g_har["anzahl_akkorde"],
            "anteil_ohne_klaren_akkord": _r(g_har["anteil_ohne_akkord"]),
        },
        "emotionale_gesamtwirkung": beschreibe_emotion(gval, gerr),
    }
    g_ges = vo.beschreibe_gesang(vo.messe_gesang(gk, ganz, fr), gk.referenz["f0_median"], False)
    g_ges["gesangsanteil_im_song"] = _r(float(gk.aktiv.mean()))
    metadaten["gesang"] = g_ges
    if lyrics is not None:
        alle = vo.analysiere_text(lyrics.zeilen, sum((z.ende or 0) - (z.start or 0) for z in lyrics.zeilen), set(hooks))
        top_hooks = sorted(hooks.items(), key=lambda kv: -kv[1])[:3]
        metadaten["lyrics"] = {
            "quelle": lyrics.quelle, "format": lyrics.format,
            "zeiten": "aus Datei" if lyrics.format in ("lrc", "srt", "text_mit_zeiten")
                      else "automatisch über erkannte Gesangsstellen verteilt (ungenau)",
            "zeilen": len(lyrics.zeilen), "woerter": alle["woerter"],
            "titel_laut_datei": lyrics.meta.get("ti"), "kuenstler_laut_datei": lyrics.meta.get("ar"),
            **_text_feld(alle),
            "wiederkehrende_zeilen": [{"text": next((z.text for z in lyrics.zeilen if vo._schluessel(z.text) == k), k),
                                       "anzahl": v} for k, v in top_hooks],
        }
    else:
        metadaten["lyrics"] = {"quelle": None, "hinweis": "Keine Lyrics geladen – Textfelder bleiben leer."}
    metadaten["klangcharakter"]["auffaelligkeiten"] = [
        a for a in metadaten["klangcharakter"]["auffaelligkeiten"] if "Song-Durchschnitt" not in a and "Rest des Songs" not in a]

    struktur = {
        "formschema": form,
        "anzahl_segmente": len(segs),
        "teile": [{"segment": i + 1, "zeit": verlauf[i]["zeitspanne"]["text"], "label": r["label"],
                   "rolle_vermutet": r["rolle_vermutet"]} for i, r in enumerate(rollen)],
        "hoehepunkt": {"segment": hoch + 1, "zeit": verlauf[hoch]["zeitspanne"]["text"],
                       "rms_dbfs": _r(energie[hoch], 1)},
        "ruhigster_teil": {"segment": tief + 1, "zeit": verlauf[tief]["zeitspanne"]["text"],
                           "rms_dbfs": _r(energie[tief], 1)},
        "spannungsbogen": bogen,
        "energiekurve_segmente_0_1": [_r(_norm(e, energie.min(), energie.max() + 1e-6)) for e in energie],
        "aehnlichkeitsmatrix": [[_r(x) for x in zeile] for zeile in A],
    }

    progress(0.9, "Ereignisse und Kurven …")
    bericht = {
        "schema": {"name": "hoerbild-llm", "version": SCHEMA_VERSION, "sprache": "de"},
        "hinweise_fuer_llm": HINWEISE_LLM,
        "metadaten": metadaten,
        "struktur": struktur,
        "zeitlicher_verlauf": verlauf,
        "ereignisse": finde_ereignisse(m),
        "kurven": berechne_kurven(m, scfg.kurven_aufloesung_s),
        "glossar": GLOSSAR,
        "methodik": METHODIK,
        "konfiguration": {"features": {k: v for k, v in asdict(cfg).items()},
                          "semantik": asdict(scfg)},
    }
    bericht["zusammenfassung_fuer_llm"] = _zusammenfassung(bericht)
    # Zusammenfassung nach vorn sortieren (liest sich besser)
    reihenfolge = ["schema", "hinweise_fuer_llm", "zusammenfassung_fuer_llm", "metadaten",
                   "struktur", "zeitlicher_verlauf", "ereignisse", "kurven", "glossar",
                   "methodik", "konfiguration"]
    progress(1.0, "Bericht fertig")
    return {k: bericht[k] for k in reihenfolge}


def _text_feld(t: Optional[dict]) -> Optional[dict]:
    if not t:
        return None
    return {"themen": t["themen"], "wirkung": vo.beschreibe_text_wirkung(t),
            "perspektive": t["perspektive"], "vortragsdichte": t["vortragsdichte"],
            "enthaelt_hook": bool(t["hook_zeilen"]),
            "messwerte": {"woerter": t["woerter"], "silben": t["silben"],
                          "silben_pro_s": _r(t["silben_pro_s"], 2), "ausrufe": t["ausrufe"],
                          "fragen": t["fragen"], "text_valenz_0_1": _r(t["valenz"]),
                          "text_erregung_0_1": _r(t["erregung"]),
                          "wortfeld_treffer": {k: v for k, v in t["treffer"].items() if v}}}


def _spannungsbogen(energie: np.ndarray, segs) -> str:
    n = len(energie)
    if n < 3:
        return "zu kurz für einen Spannungsbogen"
    hoch = int(np.argmax(energie))
    lage = hoch / (n - 1)
    spann = energie.max() - energie.min()
    if spann < 3:
        return ("gleichbleibendes Energieniveau ohne klaren Höhepunkt – "
                "eher Loop, Groove oder Zustand als Erzählung")
    teile = []
    if lage < 0.25:
        teile.append("Höhepunkt früh – der Song startet stark und lässt dann nach oder hält das Niveau")
    elif lage > 0.75:
        teile.append("Höhepunkt spät – lange Steigerung bis zum Finale")
    else:
        teile.append("Höhepunkt in der Mitte – klassischer Bogen aus Aufbau, Höhepunkt, Abklingen")
    wechsel = np.sum(np.abs(np.diff(energie)) > 3)
    if wechsel >= max(3, n // 2):
        teile.append("häufiger Wechsel zwischen ruhigen und energiereichen Teilen (Strophe/Refrain-Kontrast)")
    if energie[-1] < energie.max() - 6:
        teile.append("klingt am Ende deutlich ab")
    elif energie[-1] >= energie.max() - 1.5:
        teile.append("endet auf hohem Energieniveau")
    return "; ".join(teile) + f" (Energiespanne {spann:.1f} dB)."


def _zusammenfassung(b: dict) -> str:
    md, st = b["metadaten"], b["struktur"]
    t, k, dyn = md["tempo"], md["tonart"], md["gesamtdynamik"]
    em, kl, rh, ha = md["emotionale_gesamtwirkung"], md["klangcharakter"], md["rhythmus"], md["harmonik"]
    s = [f"Das Stück „{md['datei']}“ dauert {md['dauer']['text']} Minuten."]
    s.append(f"Mit etwa {t['bpm']:.0f} BPM ist es {t['stufe']} ({t['italienisch']}) – {t['gefuehl']}.")
    if t.get("alternative_wahrnehmung"):
        s.append(t["alternative_wahrnehmung"])
    if k.get("name") and k["name"] != "unbestimmt":
        s.append(f"Die Tonart ist {k['sicherheit']} {k['name']} ({k['international']}); "
                 f"{md['tongeschlecht_wirkung'].split(': ')[-1]}.")
    s.append(f"Insgesamt {dyn['bezeichnung']} ({dyn['stufe']}): {dyn['beschreibung']}; {dyn['kompression']}. "
             f"Laut-Leise: {dyn['laut_leise_kontraste']}.")
    s.append(f"Klanglich {kl['helligkeit']}; {kl['bass_vs_hoehen']}. Textur: {kl['klangtextur']}.")
    s.append(f"Rhythmisch {rh['dichte']}, {rh['puls']}; {rh['synkopierung']}; {rh['perkussivitaet']}. "
             f"Tanzbarkeit: {rh['tanzbarkeit']['beschreibung']}.")
    s.append(f"Harmonisch {ha['bewegung']}; {ha['tonalitaet']}.")
    if ha["akkordvorrat_geschaetzt"]:
        s.append(f"Häufigste (geschätzte) Akkorde: {', '.join(ha['akkordvorrat_geschaetzt'])}.")
    s.append(f"Form: {st['formschema']} ({st['anzahl_segmente']} Abschnitte). {st['spannungsbogen']} "
             f"Höhepunkt bei {st['hoehepunkt']['zeit']}, ruhigster Teil bei {st['ruhigster_teil']['zeit']}.")
    ges = md.get("gesang", {})
    if ges.get("vorhanden"):
        s.append(f"Gesang (Anteil ≈ {100 * (ges.get('gesangsanteil_im_song') or 0):.0f} %): {ges['gesangs_charakter']}")
    ly = md.get("lyrics", {})
    if ly.get("quelle"):
        s.append(f"Lyrics ({ly['format']}, {ly['zeilen']} Zeilen): Themen {', '.join(ly.get('themen') or ['unklar'])}; "
                 f"Wirkung {ly.get('wirkung')}; {ly.get('perspektive')}.")
    s.append(f"Emotionale Gesamtwirkung (geschätzt): {em['stimmung']} – {em['assoziationen']}.")
    drops = [e for e in b["ereignisse"] if e["typ"] == "Einsatz/Drop"]
    if drops:
        s.append("Markante Einsätze bei " + ", ".join(e["zeit"] for e in drops) + ".")
    return " ".join(s)


# --------------------------------------------------------------------------- #
# 9. EXPORT
# --------------------------------------------------------------------------- #
def to_json(bericht: dict, kompakt: bool = False) -> str:
    """kompakt=True lässt Kurven und Ähnlichkeitsmatrix weg (spart Tokens)."""
    b = bericht
    if kompakt:
        b = json.loads(json.dumps(bericht))
        b.pop("kurven", None)
        b.pop("konfiguration", None)
        b["struktur"].pop("aehnlichkeitsmatrix", None)
        for s in b["zeitlicher_verlauf"]:
            s["frequenz_charakter"].pop("frequenzbaender", None)
    return json.dumps(b, ensure_ascii=False, indent=2)


def to_markdown(b: dict) -> str:
    """Gut lesbarer Fließtext zum direkten Einfügen in einen Chat."""
    md = b["metadaten"]
    zeilen = [f"# Hörbild: {md['datei']}", "", "## Zusammenfassung", b["zusammenfassung_fuer_llm"], "",
              "## Eckdaten",
              f"- Dauer: {md['dauer']['text']}",
              f"- Tempo: {md['tempo']['bpm']} BPM – {md['tempo']['stufe']}, {md['tempo']['gefuehl']}",
              f"- Tonart: {md['tonart'].get('name')} ({md['tonart'].get('sicherheit', '')})",
              f"- Dynamik: {md['gesamtdynamik']['bezeichnung']} – {md['gesamtdynamik']['kompression']}",
              f"- Klang: {md['klangcharakter']['zusammenfassung']}",
              f"- Stimmung: {md['emotionale_gesamtwirkung']['stimmung']} – {md['emotionale_gesamtwirkung']['assoziationen']}",
              f"- Form: {b['struktur']['formschema']}", "",
              "## Verlauf"]
    impression = lis.markdown_abschnitt(b)
    if impression:
        zeilen[5:5] = [impression]
    for s in b["zeitlicher_verlauf"]:
        zeilen.append(f"### {s['zeitspanne']['text']} · Teil {s['struktur']['label']} · "
                      f"{s['struktur']['rolle_vermutet']}")
        zeilen.append(s["beschreibung"])
        zeilen.append(f"*Lyrics:* {s['gesungene_lyrics']}")
        zeilen.append(f"*Text/Musik:* {s['text_musik_synergie']['beschreibung']}")
        zeilen.append(f"*Veränderung:* {s['veraenderung_zum_vorherigen']}")
        zeilen.append("")
    if b["ereignisse"]:
        zeilen.append("## Ereignisse")
        zeilen += [f"- {e['zeit']} – {e['typ']}: {e['beschreibung']}" for e in b["ereignisse"]]
        zeilen.append("")
    zeilen.append("## Grenzen der Analyse")
    zeilen += [f"- {x}" for x in b["methodik"]]
    return "\n".join(zeilen)


def save_report(bericht: dict, json_pfad: Path, md_pfad: Optional[Path] = None) -> None:
    Path(json_pfad).write_text(to_json(bericht), encoding="utf-8")
    if md_pfad:
        Path(md_pfad).write_text(to_markdown(bericht), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Kommandozeile
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    pa.make_stdout_safe()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    p = argparse.ArgumentParser(
        description="Audio als semantisches JSON / Describe an audio file in JSON for language models",
        epilog="Beispiel / Example: python semantics.py clip.wav --kompakt --out report.json")
    p.add_argument("input", type=Path, help="Audiodatei / Input audio file")
    p.add_argument("--out", type=Path, help="Ziel-JSON / JSON output (default: <name>_llm.json; .md is reserved for Markdown)")
    p.add_argument("--fenster", type=float, help="Feste Fenster in Sekunden / Fixed window in seconds (must be positive; default: automatic)")
    p.add_argument("--lyrics", type=Path, help="Liedtext / Lyrics file (.lrc, .srt or .txt; default: same name next to the audio)")
    impression = p.add_mutually_exclusive_group()
    impression.add_argument("--impression", type=Path, help="Höreindruck aus JSON laden / Read a listener impression from this JSON file")
    impression.add_argument("--no-impression", action="store_true", help="Höreindruck überspringen / Skip the listener impression sidecar")
    p.add_argument("--kompakt", action="store_true", help="Ohne Kurven und Matrix / Omit curves and matrix to reduce token use")
    a = p.parse_args(argv)
    if a.out is not None and a.out.suffix.lower() == ".md":
        p.error("--out: .md ist für Markdown reserviert. Bitte einen JSON-Dateinamen angeben.")
    if a.fenster is not None and (not np.isfinite(a.fenster) or a.fenster <= 0):
        p.error("--fenster muss eine endliche Zahl größer als 0 sein.")
    out = a.out or a.input.with_name(a.input.stem + "_llm.json")
    md_out = out.with_suffix(".md")
    lp = a.lyrics or vo.finde_passende_lyrics(a.input)
    imp_path = a.impression if a.impression is not None else (
        lis.pfad_fuer(a.input) if not a.no_impression and lis.pfad_fuer(a.input).is_file() else None
    )
    resolved_inputs = {path.resolve() for path in (a.input, lp, imp_path) if path is not None}
    for target in (out, md_out):
        if target.resolve() in resolved_inputs:
            p.error(f"--out: Zieldatei darf keine Eingabedatei überschreiben: {target}")
    eindruck = None
    if a.impression is not None:
        eindruck = lis.laden(a.input, quelle=a.impression)
        if eindruck is None:
            p.error(f"--impression: Datei nicht lesbar oder ungültig: {a.impression}")
    if a.lyrics is not None and not a.lyrics.is_file():
        p.error(f"--lyrics: Datei nicht gefunden: {a.lyrics}")
    if a.out is not None:
        try:
            a.out.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            p.error(f"--out: {exc}")
    try:
        cfg = pa.FeatureConfig()
        scfg = SemanticConfig() if a.fenster is None else SemanticConfig(segment_modus="fest", fenster_s=a.fenster)
        feats = pa.extract_features(a.input, cfg, lambda f, msg: log.info("Features %3d%% %s", f * 100, msg))
        ly = None
        if lp:
            ly = vo.lade_lyrics(lp)
            log.info("Lyrics: %s (%s, %d Zeilen)", lp, ly.format, len(ly.zeilen))
        bericht = build_report(feats, cfg, scfg, lambda f, msg: log.info("Semantik %3d%% %s", f * 100, msg), ly)
        if not a.no_impression:
            if a.impression is None:
                eindruck = lis.laden(a.input)
            lis.in_bericht(bericht, eindruck)
        out.write_text(to_json(bericht, a.kompakt), encoding="utf-8")
        md_out.write_text(to_markdown(bericht), encoding="utf-8")
        log.info("Gespeichert: %s, %s", out, md_out)
    except (FileNotFoundError, IsADirectoryError, ValueError, RuntimeError) as exc:
        log.error("%s", exc)
        return 1
    # Outside the try: a console problem is not a failed analysis.
    print(bericht["zusammenfassung_fuer_llm"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
