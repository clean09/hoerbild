import json
from pathlib import Path

import listener


def _lade(tmp_path, daten):
    quelle = tmp_path / "song.eindruck.json"
    quelle.write_text(json.dumps(daten), encoding="utf-8")
    return listener.laden(Path("song.mp3"), quelle=quelle)


def test_valid_file_loads_unchanged(tmp_path):
    daten = {
        "regler": {"energie": 80, "stimmung": None},
        "tags": ["melancholisch"],
        "markierungen": [{"zeit_s": 37.4, "art": "gaensehaut"}],
        "notiz": "stark",
    }
    assert _lade(tmp_path, daten) == daten


def test_non_dict_top_level_returns_none(tmp_path):
    assert _lade(tmp_path, [1, 2]) is None
    assert _lade(tmp_path, "kaputt") is None


def test_damaged_fields_fall_back_to_defaults(tmp_path):
    ergebnis = _lade(tmp_path, {
        "regler": {"energie": "laut", "stimmung": 150, "spannung": 50},
        "tags": "melancholisch",
        "markierungen": [{"zeit_s": "spaet", "art": "gaensehaut"},
                         {"zeit_s": 3, "art": "unbekannt"}, "x"],
        "notiz": 42,
    })
    assert ergebnis == {"regler": {"spannung": 50}, "tags": [],
                        "markierungen": [], "notiz": ""}


def test_wrong_container_types_do_not_raise(tmp_path):
    ergebnis = _lade(tmp_path, {"regler": [1], "tags": ["ok", 3],
                                "markierungen": {"a": 1}, "notiz": None})
    assert ergebnis == {"regler": {}, "tags": ["ok"],
                        "markierungen": [], "notiz": ""}
