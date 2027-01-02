import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import impression_i18n as i18n
import listener


def test_all_impression_choices_have_english_labels():
    labels = {"Mein Eindruck", "MARKIERUNGEN", "SCHLAGWÖRTER", "Notiz (optional)",
              "Klick springt · Entf löscht"}
    for choices in listener.REGLER.values():
        labels.update(choices)
    for group, tags in listener.TAG_GRUPPEN.items():
        labels.add(group)
        labels.update(tags)
    labels.update(name for name, _symbol, _meaning in listener.MOMENTE.values())
    assert labels <= i18n.ENGLISH.keys()
    assert all(i18n.translate(label, "de") == label for label in labels)


def test_language_setting_is_separate_and_preserves_other_settings(tmp_path):
    settings = tmp_path / "config" / "settings.json"
    assert i18n.load_language(settings) == "de"
    i18n.save_language("en", settings)
    assert i18n.load_language(settings) == "en"
    data = json.loads(settings.read_text(encoding="utf-8"))
    data["other_setting"] = 12
    settings.write_text(json.dumps(data), encoding="utf-8")
    i18n.save_language("de", settings)
    assert json.loads(settings.read_text(encoding="utf-8")) == {
        "impression_language": "de", "other_setting": 12}


@pytest.mark.parametrize("content", ["not json", "[]", '{"impression_language": "xx"}',
                                      '{"impression_language": []}'])
def test_invalid_settings_fall_back_to_german(tmp_path, content):
    settings = tmp_path / "settings.json"
    settings.write_text(content, encoding="utf-8")
    assert i18n.load_language(settings) == "de"
    with pytest.raises(ValueError):
        i18n.save_language("xx", settings)


def test_translating_labels_does_not_change_report_fields(tmp_path):
    audio = tmp_path / "sample.wav"
    impression = {"regler": {"energie": 75}, "tags": ["fröhlich"],
                  "markierungen": [{"zeit_s": 2.5, "art": "gaensehaut"}], "notiz": ""}
    i18n.save_language("en", tmp_path / "settings.json")
    assert i18n.translate(impression["tags"][0], "en") == "cheerful"
    listener.speichern(impression, audio)
    assert listener.laden(audio) == impression
    report = {"zeitlicher_verlauf": []}
    listener.in_bericht(report, impression)
    assert "fröhlich" in json.dumps(report, ensure_ascii=False)
