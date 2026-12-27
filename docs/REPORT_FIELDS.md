# Hörbild JSON report fields

Hörbild keeps its JSON field names in German on purpose. The English names
below explain the fields. Use the German keys when reading a report in code,
and check `schema.version` when consuming reports from different versions.

Numbers and descriptive labels are estimates derived from the audio. They can
vary with the input and analysis settings. A JSON `null` indicates an
unavailable value where applicable.

## Top level

| JSON key | English name | JSON type | Meaning |
| --- | --- | --- | --- |
| `schema` | Schema | Object | Report format name, format version, and language code. |
| `hinweise_fuer_llm` | Guidance for language models | String | Instructions for interpreting the report and its estimates. |
| `zusammenfassung_fuer_llm` | Summary for language models | String | Prose overview of the track and its main changes. |
| `metadaten` | Track metadata | Object | File information, analysis settings, and track-wide measurements and descriptions. |
| `struktur` | Structure | Object | Estimated form, section labels, energy changes, and section similarity. |
| `zeitlicher_verlauf` | Timeline | Array of objects | One entry per segment in playback order. |
| `ereignisse` | Events | Array of objects | Detected changes, such as transitions in loudness or texture, with their times. |
| `kurven` | Curves | Object | Measurements sampled at regular intervals across the track. |
| `glossar` | Glossary | Object | Definitions of terms used in the report. |
| `methodik` | Methodology | Array of strings | Notes on what is measured and how to interpret the results. |
| `konfiguration` | Configuration | Object | Complete feature extraction and semantic analysis settings used for the report. |
| `hoerer_eindruck` | Listener impression | Optional object | Listener ratings, tags, marked moments, and comparisons when an impression is included. |

`--kompakt` omits `kurven` and `konfiguration` at the top level,
`aehnlichkeitsmatrix` in `struktur`, and `frequenzbaender` inside each
segment's `frequenz_charakter`.

## Track metadata (`metadaten`)

| JSON key | English name | JSON type | Meaning |
| --- | --- | --- | --- |
| `datei` | File | String | Basename of the source audio file. |
| `dauer` | Duration | Object | Track length in seconds and as formatted playback time. |
| `analyse` | Analysis | Object | Analysis timestamp, sample rate, A-weighting setting, and segmentation method. |
| `tempo` | Tempo | Object | Estimated tempo, beat count, and a description of tempo stability across segments. |
| `tonart` | Musical key | Object | Estimated key and mode, with supporting measurements. |
| `tongeschlecht_wirkung` | Character associated with the mode | String | A description based on the estimated major or minor mode, or an undetermined result. |
| `gesamtdynamik` | Overall dynamics | Object | Loudness level, compression, and quiet-to-loud contrast, with measured values. |
| `klangcharakter` | Sound character | Object | Track-wide spectral balance and notable sound characteristics. |
| `rhythmus` | Rhythm | Object | Track-wide estimates of pulse, rhythmic activity, and related features. |
| `harmonik` | Harmony | Object | Estimated chord vocabulary, harmonic motion, tonal clarity, and tension. |
| `emotionale_gesamtwirkung` | Overall emotional character | Object | Heuristic description and scores for the track as a whole. |
| `gesang` | Vocals | Object | Estimated presence and characteristics of vocals, including the share of the track flagged as vocal. |
| `lyrics` | Lyrics | Object | Lyric source, timing method, and text analysis when lyrics are loaded. Otherwise `quelle` is `null` and `hinweis` explains the missing input. |

## A timeline entry (`zeitlicher_verlauf[]`)

| JSON key | English name | JSON type | Meaning |
| --- | --- | --- | --- |
| `index` | Segment index | Integer | One-based position in the timeline. |
| `zeitspanne` | Time range | Object | Segment boundaries, formatted labels, and numeric start, end, and duration in seconds. |
| `struktur` | Section structure | Object | Estimated section role and a label used in the track's form. |
| `dynamisches_level` | Dynamic level | Object | Loudness and dynamics of the segment, compared with the track overall. |
| `frequenz_charakter` | Frequency character | Object | Spectral balance and notable frequencies relative to the whole track. |
| `rhythmische_aktivitaet` | Rhythmic activity | Object | Pulse and rhythmic activity in the segment, with supporting measurements. |
| `harmonische_wirkung` | Harmonic character | Object | Local key and chord information, harmonic motion, and estimated tension. |
| `emotionale_wirkung` | Emotional character | Object | Heuristic description and scores for the segment's estimated character. |
| `veraenderung_zum_vorherigen` | Change from previous segment | String | Describes changes from the preceding segment. The first entry identifies the start of the track. |
| `gesungene_lyrics` | Sung lyrics | String | Joined lyric lines assigned to the segment, or an explanation when no lines are available. |
| `lyrics_details` | Lyric line details | Array of objects | Lyric lines with timing and overlap information. The array is empty when no lines are assigned. |
| `gesangs_charakter` | Vocal character | String | Short description of the detected voice or its absence. |
| `gesang_details` | Vocal details | Object | Detailed estimates of vocal presence and characteristics. |
| `text_analyse` | Text analysis | Object or null | Themes, perspective, and related estimates when lyric lines are available. |
| `text_musik_synergie` | Relationship between lyrics and music | Object | Describes how the music, voice, and lyrics reinforce or contrast with each other, when those signals are available. |
| `beschreibung` | Description | String | Prose summary of the segment. |
| `hoerer_markierungen` | Listener markers | Optional array of objects | User-marked moments that fall inside this segment. |

## Example from the generated demo

From the repository root, generate the synthetic demo and analyze it:

```sh
python docs/make_demo.py
python semantics.py docs/demo/hoerbild_demo.wav --kompakt
```

This excerpt uses values from the generated report. Unrelated fields are
omitted for clarity.

```json
{
  "schema": {
    "name": "hoerbild-llm",
    "version": "2.0",
    "sprache": "de"
  },
  "metadaten": {
    "datei": "hoerbild_demo.wav",
    "dauer": {
      "sekunden": 113.0,
      "text": "1:53"
    }
  },
  "zeitlicher_verlauf": [
    {
      "index": 1,
      "zeitspanne": {
        "start": "0:00",
        "ende": "0:15",
        "text": "0:00–0:15",
        "start_s": 0.0,
        "ende_s": 15.02,
        "dauer_s": 15.02
      },
      "veraenderung_zum_vorherigen": "Beginn des Stücks."
    }
  ]
}
```
