"""
psychoacoustics.py – Analyse-Kern

Wandelt eine Audiodatei (MP3, WAV, FLAC, OGG ...) in Merkmale um, die sich an
der menschlichen Hörwahrnehmung orientieren, und bereitet sie als Eingabe für
neuronale Netze (CNN/Transformer) auf.

Pipeline:
    1. Laden (Mono, feste Sample-Rate)
    2. STFT + A-Gewichtung (Kurven gleicher Lautheit, angenähert)
    3. Mel-Spektrogramm + Dezibel-Skala
    4. Chromagramm (12 Halbtöne, oktavunabhängig)
    5. Onset-Stärke, Tempo (BPM), Beat-Positionen

Kann auch ohne Oberfläche genutzt werden:
    python psychoacoustics.py song.mp3 --plot
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import librosa
import soundfile as sf

log = logging.getLogger("psychoacoustics")

# Typ für Fortschritts-Rückmeldungen: (Anteil 0..1, Text)
ProgressFn = Callable[[float, str], None]

MIN_AUDIO_DURATION_S = 1.0
SILENCE_PEAK_THRESHOLD = 1e-6


def _noop(_p: float, _msg: str) -> None:
    pass


# --------------------------------------------------------------------------- #
# Konfiguration und Ergebnis-Container
# --------------------------------------------------------------------------- #
@dataclass
class FeatureConfig:
    """Alle Parameter an einer Stelle. Gleiche hop_length für alle Features,
    damit die Zeitachsen (Frames) exakt übereinanderliegen."""
    sr: int = 22050            # Ziel-Sample-Rate in Hz
    mono: bool = True          # Stereo -> Mono mischen
    n_fft: int = 2048          # FFT-Fenster (~93 ms bei 22050 Hz)
    hop_length: int = 512      # Schrittweite (~23 ms)
    n_mels: int = 128          # Anzahl Mel-Bänder
    fmin: float = 20.0         # untere Hörgrenze
    fmax: Optional[float] = None  # None = Nyquist (sr/2)
    top_db: float = 80.0       # Dynamikbereich für die dB-Umrechnung
    a_weighting: bool = True   # A-Gewichtung an/aus (zum Vergleich)
    offset: float = 0.0        # Startpunkt in Sekunden
    max_duration: Optional[float] = None  # Sekunden, None = ganze Datei


@dataclass
class PerceptualFeatures:
    mel_db: np.ndarray          # (n_mels, T) Mel-Spektrogramm in dB
    chroma: np.ndarray          # (12, T) Chromagramm
    onset_env: np.ndarray       # (T,) Onset-Stärke
    tempo_bpm: float            # globales Tempo
    beat_frames: np.ndarray     # Beat-Positionen als Frame-Index
    beat_times: np.ndarray      # Beat-Positionen in Sekunden
    sr: int
    hop_length: int
    duration_s: float
    y: Optional[np.ndarray] = None   # vorverarbeitetes Signal (für WAV-Export)
    meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# 1. Laden
# --------------------------------------------------------------------------- #
def load_audio(path: Path, cfg: FeatureConfig) -> Tuple[np.ndarray, int]:
    """Lädt die Datei als Mono-Signal mit fester Sample-Rate."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Datei nicht gefunden: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"Kein Dateipfad: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Datei ist leer: {path}")

    try:
        y, sr = librosa.load(str(path), sr=cfg.sr, mono=cfg.mono,
                             offset=cfg.offset, duration=cfg.max_duration)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Audio konnte nicht dekodiert werden: {exc}") from exc

    if y.ndim > 1:  # falls mono=False gewählt wurde
        y = np.mean(y, axis=0)
    if not np.all(np.isfinite(y)):
        y = np.nan_to_num(y)
    return y.astype(np.float32), sr


# --------------------------------------------------------------------------- #
# 2. A-Gewichtung
# --------------------------------------------------------------------------- #
def perceptual_weighted_power(y: np.ndarray, sr: int,
                              cfg: FeatureConfig) -> np.ndarray:
    """STFT-Leistungsspektrum mit A-Gewichtung.

    Die A-Kurve nähert die 40-phon-Kurve gleicher Lautheit (ISO 226) an:
    tiefe (< ~500 Hz) und sehr hohe (> ~10 kHz) Frequenzen werden gedämpft,
    1–5 kHz (größte Empfindlichkeit des Ohrs) bleibt nahezu unverändert.
    """
    stft = librosa.stft(y, n_fft=cfg.n_fft, hop_length=cfg.hop_length,
                        window="hann", center=True)
    power = np.abs(stft) ** 2
    if not cfg.a_weighting:
        return power
    freqs = librosa.fft_frequencies(sr=sr, n_fft=cfg.n_fft)
    with np.errstate(divide="ignore"):  # 0 Hz -> log(0)
        a_db = librosa.A_weighting(freqs, min_db=-80.0)
    return power * librosa.db_to_power(a_db)[:, np.newaxis]


# --------------------------------------------------------------------------- #
# 3. Mel + dB
# --------------------------------------------------------------------------- #
def mel_spectrogram_db(weighted_power: np.ndarray, sr: int,
                       cfg: FeatureConfig) -> np.ndarray:
    """Mel-Skala (wahrgenommene Tonhöhe) + Log-Skala (wahrgenommene Lautheit)."""
    mel = librosa.feature.melspectrogram(
        S=weighted_power, sr=sr, n_fft=cfg.n_fft, n_mels=cfg.n_mels,
        fmin=cfg.fmin, fmax=cfg.fmax or sr / 2, power=2.0)
    return librosa.power_to_db(mel, ref=np.max, top_db=cfg.top_db)


# --------------------------------------------------------------------------- #
# 4. Chroma
# --------------------------------------------------------------------------- #
def chromagram(y: np.ndarray, sr: int, cfg: FeatureConfig) -> np.ndarray:
    """12 Tonklassen. Vorher harmonischen Anteil abtrennen (HPSS), damit
    Schlagzeug die Akkorderkennung nicht verwischt."""
    y_harm = librosa.effects.harmonic(y, margin=3.0)
    try:
        return librosa.feature.chroma_cqt(y=y_harm, sr=sr,
                                          hop_length=cfg.hop_length)
    except Exception as exc:  # noqa: BLE001
        log.warning("chroma_cqt fehlgeschlagen (%s), nutze chroma_stft.", exc)
        return librosa.feature.chroma_stft(y=y_harm, sr=sr, n_fft=cfg.n_fft,
                                           hop_length=cfg.hop_length)


# --------------------------------------------------------------------------- #
# 5. Rhythmus
# --------------------------------------------------------------------------- #
def rhythm_features(y: np.ndarray, sr: int, cfg: FeatureConfig):
    onset_env = librosa.onset.onset_strength(y=y, sr=sr,
                                             hop_length=cfg.hop_length)
    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env, sr=sr, hop_length=cfg.hop_length,
        units="frames")
    tempo_bpm = float(np.atleast_1d(tempo)[0])  # neuere librosa: Array
    beat_times = librosa.frames_to_time(beat_frames, sr=sr,
                                        hop_length=cfg.hop_length)
    return onset_env, tempo_bpm, np.asarray(beat_frames), beat_times


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def extract_features(path: Path, cfg: FeatureConfig,
                     progress: ProgressFn = _noop) -> PerceptualFeatures:
    progress(0.05, "Lade Audio …")
    y, sr = load_audio(path, cfg)
    duration = len(y) / sr
    if duration < MIN_AUDIO_DURATION_S:
        raise ValueError(
            f"Audio is too short ({duration:.1f} s, minimum {MIN_AUDIO_DURATION_S:g} s)."
        )
    if np.max(np.abs(y)) <= SILENCE_PEAK_THRESHOLD:
        raise ValueError("Audio is silent; no signal to analyse.")

    progress(0.25, "STFT + A-Gewichtung …")
    weighted = perceptual_weighted_power(y, sr, cfg)

    progress(0.40, "Mel-Spektrogramm …")
    mel_db = mel_spectrogram_db(weighted, sr, cfg)

    progress(0.55, "Chromagramm (Harmonie) …")
    chroma = chromagram(y, sr, cfg)

    progress(0.80, "Onsets, Tempo, Beats …")
    onset_env, tempo, beat_frames, beat_times = rhythm_features(y, sr, cfg)

    # Alle Zeitachsen auf gleiche Länge bringen
    t = min(mel_db.shape[-1], chroma.shape[-1], onset_env.shape[-1])
    mel_db, chroma, onset_env = mel_db[:, :t], chroma[:, :t], onset_env[:t]
    keep = beat_frames < t

    progress(1.0, "Fertig")
    return PerceptualFeatures(
        mel_db=mel_db.astype(np.float32),
        chroma=chroma.astype(np.float32),
        onset_env=onset_env.astype(np.float32),
        tempo_bpm=tempo,
        beat_frames=beat_frames[keep].astype(np.int32),
        beat_times=beat_times[keep].astype(np.float32),
        sr=sr, hop_length=cfg.hop_length, duration_s=duration, y=y,
        meta={"source": str(path), "n_fft": cfg.n_fft, "n_mels": cfg.n_mels,
              "a_weighting": cfg.a_weighting},
    )


# --------------------------------------------------------------------------- #
# NN-Aufbereitung und Export
# --------------------------------------------------------------------------- #
def to_model_input(feats: PerceptualFeatures,
                   layout: str = "cnn") -> dict[str, np.ndarray]:
    """cnn:         mel (1, n_mels, T), chroma (1, 12, T)
    transformer: mel (T, n_mels),    chroma (T, 12)
    Dazu: onset (T,), beat_mask (T,), tempo_bpm (1,). Alles auf [0, 1]."""
    mel = (feats.mel_db - feats.mel_db.min()) / (np.ptp(feats.mel_db) + 1e-8)
    chroma = feats.chroma
    onset = feats.onset_env / (feats.onset_env.max() + 1e-8)
    beat_mask = np.zeros(mel.shape[-1], dtype=np.float32)
    beat_mask[feats.beat_frames] = 1.0

    if layout == "transformer":
        mel_out, chroma_out = mel.T, chroma.T
    elif layout == "cnn":
        mel_out, chroma_out = mel[np.newaxis], chroma[np.newaxis]
    else:
        raise ValueError(f"Unbekanntes Layout: {layout!r}")

    return {"mel": mel_out.astype(np.float32),
            "chroma": chroma_out.astype(np.float32),
            "onset": onset.astype(np.float32),
            "beat_mask": beat_mask,
            "tempo_bpm": np.array([feats.tempo_bpm], dtype=np.float32)}


def save_npz(feats: PerceptualFeatures, model_input: dict, out: Path) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, mel_db=feats.mel_db, chroma_raw=feats.chroma,
        onset_env=feats.onset_env, beat_frames=feats.beat_frames,
        beat_times=feats.beat_times, sr=feats.sr,
        hop_length=feats.hop_length, duration_s=feats.duration_s,
        **{f"nn_{k}": v for k, v in model_input.items()})


def save_wav(feats: PerceptualFeatures, out: Path) -> None:
    if feats.y is None:
        raise ValueError("Kein Signal vorhanden.")
    sf.write(str(out), feats.y, feats.sr)


# --------------------------------------------------------------------------- #
# Visualisierung (zeichnet in eine übergebene matplotlib-Figure)
# --------------------------------------------------------------------------- #
def draw_features(fig, feats: PerceptualFeatures, dark: bool = True) -> None:
    import librosa.display

    fg = "#e8e6e1" if dark else "#1a1a1a"
    fig.clear()
    gs = fig.add_gridspec(3, 2, height_ratios=[3, 1.4, 1],
                          width_ratios=[40, 1], hspace=0.45, wspace=0.03)
    ax_mel = fig.add_subplot(gs[0, 0])
    ax_chr = fig.add_subplot(gs[1, 0], sharex=ax_mel)
    ax_on = fig.add_subplot(gs[2, 0], sharex=ax_mel)
    cax1, cax2 = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])

    img = librosa.display.specshow(
        feats.mel_db, sr=feats.sr, hop_length=feats.hop_length,
        x_axis="time", y_axis="mel", fmax=feats.sr / 2, cmap="magma",
        ax=ax_mel)
    title = "Mel-Spektrogramm (A-gewichtet, dB)" if feats.meta.get(
        "a_weighting", True) else "Mel-Spektrogramm (ungewichtet, dB)"
    ax_mel.set_title(title, loc="left", color=fg)
    fig.colorbar(img, cax=cax1, format="%+2.0f dB")

    img2 = librosa.display.specshow(
        feats.chroma, sr=feats.sr, hop_length=feats.hop_length,
        x_axis="time", y_axis="chroma", cmap="viridis", ax=ax_chr)
    ax_chr.set_title("Chromagramm – 12 Halbtöne", loc="left", color=fg)
    fig.colorbar(img2, cax=cax2)

    times = librosa.times_like(feats.onset_env, sr=feats.sr,
                               hop_length=feats.hop_length)
    ax_on.plot(times, feats.onset_env, lw=0.8, color="#7fd1b9")
    ax_on.vlines(feats.beat_times, 0, feats.onset_env.max(),
                 color="#ff6b4a", alpha=0.55, lw=0.8)
    ax_on.set_title(f"Rhythmus – Onsets & Beats · {feats.tempo_bpm:.1f} BPM",
                    loc="left", color=fg)
    ax_on.set_xlabel("Zeit (s)")

    for ax in (ax_mel, ax_chr):
        ax.set_xlabel("")
        ax.tick_params(labelbottom=False)
    for ax in (ax_mel, ax_chr, ax_on, cax1, cax2):
        ax.tick_params(colors=fg, labelsize=8)
        ax.xaxis.label.set_color(fg)
        ax.yaxis.label.set_color(fg)
        for s in ax.spines.values():
            s.set_color("#444" if dark else "#bbb")
    if dark:
        ax_on.set_facecolor("#16161a")


# --------------------------------------------------------------------------- #
# Kommandozeile (optional)
# --------------------------------------------------------------------------- #
def make_stdout_safe() -> None:
    """Print "?" for characters the console cannot show instead of crashing."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="replace")


def main(argv=None) -> int:
    make_stdout_safe()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    p = argparse.ArgumentParser(
        description="Psychoakustische Feature-Extraktion / Extract psychoacoustic features from audio",
        epilog="Beispiel / Example: python psychoacoustics.py clip.wav --out features.npz")
    p.add_argument("input", type=Path, help="Audiodatei / Input audio file")
    p.add_argument("--out", type=Path, help="Zieldatei / Output file (default: <name>_features.npz)")
    p.add_argument("--layout", choices=["cnn", "transformer"], default="cnn",
                   help="Anordnung der Modelldaten / Model input layout (default: cnn)")
    p.add_argument("--plot", action="store_true", help="Diagramm anzeigen / Show a plot of the features")
    a = p.parse_args(argv)
    try:
        feats = extract_features(a.input, FeatureConfig(),
                                 lambda f, m: log.info("%3d%% %s", f * 100, m))
        out = a.out or a.input.with_name(a.input.stem + "_features.npz")
        save_npz(feats, to_model_input(feats, a.layout), out)
        log.info("Gespeichert: %s  (Tempo %.1f BPM)", out, feats.tempo_bpm)
        if a.plot:
            import matplotlib.pyplot as plt
            fig = plt.figure(figsize=(12, 8), facecolor="#0e0e10")
            draw_features(fig, feats)
            plt.show()
    except (FileNotFoundError, IsADirectoryError, ValueError,
            RuntimeError) as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
