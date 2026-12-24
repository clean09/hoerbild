"""Unit tests for listener.in_bericht()."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import listener


def _bericht_with_lyrics(lyrics_details):
    return {
        "zeitlicher_verlauf": [
            {
                "index": 1,
                "struktur": {"label": "A"},
                "zeitspanne": {"start_s": 0, "ende_s": 12, "text": "0:00-0:12"},
                "lyrics_details": lyrics_details,
            }
        ]
    }


class ListenerMarkLyricsTests(unittest.TestCase):
    def test_running_line_wins_over_previous_line_grace_second(self):
        bericht = _bericht_with_lyrics([
            {"zeit_s": 0, "ende_s": 5, "text": "first line"},
            {"zeit_s": 5, "ende_s": 10, "text": "second line"},
        ])
        listener.in_bericht(
            bericht,
            {"markierungen": [{"zeit_s": 5.5, "art": "textstelle"}]},
        )
        moment = bericht["hoerer_eindruck"]["markierte_momente"][0]
        self.assertEqual(moment["lyrics_in_dem_moment"], "second line")

    def test_grace_second_still_matches_when_no_new_line_is_running(self):
        bericht = _bericht_with_lyrics([
            {"zeit_s": 0, "ende_s": 5, "text": "first line"},
            {"zeit_s": 8, "ende_s": 12, "text": "second line"},
        ])
        listener.in_bericht(
            bericht,
            {"markierungen": [{"zeit_s": 5.5, "art": "textstelle"}]},
        )
        moment = bericht["hoerer_eindruck"]["markierte_momente"][0]
        self.assertEqual(moment["lyrics_in_dem_moment"], "first line")
