<p align="center"><img src="assets/icon.png" width="96" alt="Hörbild icon"></p>

<h1 align="center">Hörbild</h1>
<p align="center"><em>Analyse audio, vocals and lyrics the way a human hears them — and turn it into text an LLM can understand.</em></p>

![Hörbild main window](docs/screenshot_main.png)

Hörbild ("listening picture") is a Windows desktop app that takes an MP3, measures it with **psychoacoustic** methods (what the ear actually perceives, not just raw signal), and produces:

- a **semantic report** (JSON + Markdown) that describes the song in words, section by section — ready to paste into an LLM or to use as training data,
- **numeric feature arrays** (`.npz`) shaped for CNNs or Transformers,
- **plots** of the Mel spectrogram, chromagram and rhythm,
- and, optionally, **your own impression** of the song, entered with faders and buttons instead of typing.

The interface is styled like a DJ deck: play/cue buttons, a pitch-fader-style seek bar, VU meters, a volume knob and hot-cue pads.

---

## What it does

![Pipeline](docs/pipeline.png)

| Step | Module | What happens |
|---|---|---|
| 1. Hearing | `psychoacoustics.py` | Loads the audio (mono, 22 050 Hz), STFT with **A-weighting** (ear sensitivity curve), Mel spectrogram in dB, chroma (CQT on the harmonic part), onset strength, tempo and beats. |
| 2. Voice | `vocals.py` | Detects where someone sings (syllable modulation 3–8 Hz + pitch tracking with pYIN), estimates vocal range and style (rap, belting, shouting, whisper…), parses lyrics (LRC with word timestamps, SRT, plain text with or without times). |
| 3. Meaning | `semantics.py` | Splits the song into sections (Foote novelty + energy), labels the form (A B B C …), finds key (Krumhansl–Schmuckler), chords (template matching + Viterbi smoothing), mood (valence/arousal after Russell), notable events, and writes everything in plain language. |
| 4. You | `listener.py` | Stores your impression: 8 faders (energy, mood, tension, danceability…), tag chips, and time-stamped moments (goosebumps, favourite part, climax…). It is merged into the report as `hoerer_eindruck`. |

### Example of the LLM output (shortened)

```json
{
  "metadaten": { "dauer_s": 127.4, "tempo_bpm": 95.7, "tonart": "D-Moll", "form": "A B B C B D B' C B B" },
  "zeitlicher_verlauf": [
    {
      "zeitspanne": "0:21 – 0:42",
      "rolle": "Refrain/Hook-Kandidat (wiederkehrend, energiereich)",
      "dynamisches_level": "laut, druckvoll",
      "frequenz_charakter": "basslastig mit präsenten Höhen",
      "rhythmische_aktivitaet": "dicht, treibend",
      "harmonische_wirkung": "düster, Moll-geprägt",
      "gesangs_charakter": { "praesenz": "durchgehend", "stil": "Rap", "stimmlage": "hoher Tenor/Mezzosopran" },
      "gesungene_lyrics": ["…"],
      "text_musik_synergie": "…"
    }
  ],
  "hoerer_eindruck": { "regler": { "energie": "deutlich energiegeladen" }, "tags": ["euphorisch", "Party"] }
}
```

> The report field names are German, because the app was built for a German-speaking user. The structure is stable, so any LLM handles it fine.

---

## The interface

### Player and timeline
- **Play / Pause / Cue** like on a CDJ, `Space` to toggle.
- A **playhead** runs through all plots; click anywhere in the picture to jump there.
- The current **section** and **lyric line** are highlighted live (bar under the pads).
- Coloured **section strip** above the seek bar shows the song form at a glance.

### Lyrics tab
- Load an `.lrc` / `.srt` / `.txt` file, or fetch synced lyrics online from **lrclib.net** (artist and title are read from the MP3 tags).
- Fix timing by hand: **Ctrl+click** a line to set it to the current playback time, nudge by ±0.5 s, undo, and save as `.lrc`.

### My impression tab

![Impression tab](docs/screenshot_impression.png)

- **8 channel faders** with LCD readouts (energy, mood, tension, danceability, emotional strength, complexity, closeness, liking). An untouched fader stays “–” and is left out of the report.
- **Tag chips** in four groups (mood, fits to, sound, voice/text).
- **Hot-cue pads 1–8** mark moments at the current time (goosebumps, favourite part, climax, surprise, lyric moment, sing-along, boring, annoying). They show up as markers in the plot and in the matching section of the report.
- Everything is saved automatically next to the song as `<song>.eindruck.json`.

### Startup
A splash screen with a loading bar shows while the heavy libraries load.

<p align="center"><img src="assets/splash.png" width="560" alt="Splash screen"></p>

---

## Installation

Requires **Python 3.10+** on Windows (the analysis modules also run on macOS/Linux; the launcher uses Windows features for the taskbar icon).

```powershell
pip install -r requirements.txt
```

Dependencies: `librosa`, `soundfile`, `numpy`, `matplotlib`, `sounddevice`, `mutagen`.

## Start

```powershell
pythonw start.py
```

or double-click **`Hoerbild starten.bat`**. Optionally pass an MP3 path to open it right away.

### Command line (without GUI)

```powershell
python psychoacoustics.py song.mp3 --plot     # features (.npz) + plot
python semantics.py song.mp3 --lyrics song.lrc   # LLM report (JSON + Markdown)
python semantics.py song.mp3 --kompakt           # shorter JSON (fewer tokens)
python semantics.py song.mp3 --impression notes.json  # use a specific listener impression
python semantics.py song.mp3 --no-impression     # ignore the sidecar
```

The report includes `song.eindruck.json` automatically when present next to
the audio. Use `--impression PATH` to select another file or `--no-impression`
to omit the listener impression.

---

## Project structure

| File | Purpose |
|---|---|
| `start.py` | Launcher: splash screen, step-by-step imports, taskbar icon |
| `hoerbild_app.py` | Main window (tkinter + Matplotlib), tabs, playback sync, exports |
| `psychoacoustics.py` | Feature extraction, NN input layouts, plotting |
| `semantics.py` | Segmentation, music theory heuristics, LLM report |
| `vocals.py` | Lyrics parsers, vocal detection and description, text analysis |
| `listener.py` | Listener impression model and report merge |
| `player.py` | Audio playback (sounddevice) with seek and position |
| `lyrics_sync.py` | lrclib.net lookup, timestamp helpers |
| `pult.py`, `uikit.py` | Custom DJ-style widgets (faders, knobs, pads, VU meters, LCDs) |
| `assets/` | Icon and splash (generated by `assets/make_assets.py`) |
| `docs/` | README images (`docs/make_diagram.py` draws the pipeline) |

## Limits

- The descriptions come from **heuristics**, not from a trained model. Thresholds were tuned on a handful of real pop/rap songs; other genres may get less fitting words.
- Vocal detection is acoustic: heavily processed or very quiet vocals can be missed.
- Chord detection knows major, minor and a few seventh/sus types only.
- Online lyrics depend on lrclib.net having the song. No lyrics are stored in this repository.

## Contribute

New to open source? Pick a [good first issue](https://github.com/clean09/hoerbild/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22), leave a comment there, and follow [CONTRIBUTING.md](CONTRIBUTING.md). Many tasks can be tested without the GUI.

Thanks to everyone who has made Hörbild better:

<a href="https://github.com/clean09/hoerbild/graphs/contributors"><img src="https://contrib.rocks/image?repo=clean09/hoerbild" alt="Contributors"></a>

Like audio and code? [Segue](https://github.com/clean09/segue-mixer) mixes your songs in the browser, and [video-sense](https://github.com/clean09/video-sense) does for videos what Hörbild does for songs. Both have beginner tasks too.

## License

MIT, see [LICENSE](LICENSE).

Lyrics fetched online come from [LRCLIB](https://lrclib.net) at runtime and stay on your computer; they are not part of this project or its license.
