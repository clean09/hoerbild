"""Unit tests for the lyrics parsers.

Pure text in, structured lines out: no audio file, no sound card and no
real song text. Every lyric below is invented ("la la la" and friends).

Run from the repository root with:
    python -m unittest discover -s tests -v
"""

import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# vocals.py imports the audio stack at module level, but the lyrics parsers
# never touch it. Stub the heavy modules when they are not installed so
# these tests also run in a plain Python environment without audio support.
for _name in ("librosa", "numpy"):
    try:
        __import__(_name)
    except ImportError:
        _stub = types.ModuleType(_name)
        if _name == "numpy":
            _stub.inf = float("inf")  # used at module level in vocals.py
        sys.modules[_name] = _stub

import lyrics_sync
import vocals


class PlainTimestampTests(unittest.TestCase):
    def test_hours_and_minutes_in_plain_text(self):
        ly = vocals.parse_lyrics(
            "0:00:05 first line\n0:01:15 second line\n"
            "2:30 third line\n1:02:03.5 fourth line\n"
        )
        self.assertEqual(
            [(z.start, z.text) for z in ly.zeilen],
            [(5, "first line"), (75, "second line"),
             (150, "third line"), (3723.5, "fourth line")],
        )


class ParseLyricsLrcTests(unittest.TestCase):
    def test_two_time_tags_on_one_line_give_two_lines(self):
        ly = vocals.parse_lyrics(
            "[00:01.00][00:05.00]la la la\n"
            "[00:09.00]na na\n"
        )
        self.assertEqual(ly.format, "lrc")
        self.assertEqual([z.text for z in ly.zeilen],
                         ["la la la", "la la la", "na na"])
        self.assertEqual([z.start for z in ly.zeilen], [1.0, 5.0, 9.0])

    def test_offset_moves_lines_earlier_and_clamps_at_zero(self):
        ly = vocals.parse_lyrics(
            "[offset:+500]\n"
            "[00:01.00]la la\n"
            "[00:00.20]na na\n"
        )
        self.assertEqual(ly.format, "lrc")
        self.assertEqual(ly.meta.get("offset"), "+500")
        # Sorted by start: 0.20 s minus 0.5 s clamps to 0, 1.00 s becomes 0.5 s.
        self.assertEqual([z.text for z in ly.zeilen], ["na na", "la la"])
        self.assertEqual([z.start for z in ly.zeilen], [0.0, 0.5])

    def test_word_tags_are_removed_from_text_but_kept_as_word_times(self):
        ly = vocals.parse_lyrics(
            "[00:12.00]<00:12.00>la <00:12.50>la <00:13.00>la\n"
        )
        self.assertEqual(ly.format, "lrc")
        self.assertEqual(len(ly.zeilen), 1)
        line = ly.zeilen[0]
        self.assertEqual(line.text, "la la la")
        self.assertNotIn("<", line.text)
        self.assertEqual(line.woerter,
                         [(12.0, "la"), (12.5, "la"), (13.0, "la")])

    def test_meta_and_section_are_kept(self):
        ly = vocals.parse_lyrics(
            "[ar:Invented Singer]\n"
            "[Chorus]\n"
            "[00:01.00]la la\n"
        )
        self.assertEqual(ly.meta.get("ar"), "Invented Singer")
        self.assertEqual(len(ly.zeilen), 1)
        self.assertEqual(ly.zeilen[0].abschnitt, "Chorus")


class ParseLyricsOtherFormatsTests(unittest.TestCase):
    def test_srt_hour_field_and_html_tags(self):
        ly = vocals.parse_lyrics(
            "1\n"
            "01:00:00,000 --> 01:00:02,500\n"
            "<i>la la</i> la\n"
        )
        self.assertEqual(ly.format, "srt")
        self.assertEqual(len(ly.zeilen), 1)
        self.assertEqual(ly.zeilen[0].start, 3600.0)
        self.assertEqual(ly.zeilen[0].ende, 3602.5)
        self.assertEqual(ly.zeilen[0].text, "la la la")

    def test_srt_override_tags_are_removed_and_ordinary_braces_stay(self):
        ly = vocals.parse_lyrics(
            "1\n"
            "00:00:01,000 --> 00:00:03,000\n"
            "{\\an8}la la\n"
            "\n"
            "2\n"
            "00:00:04,000 --> 00:00:06,000\n"
            "{chorus} na na\n"
        )
        self.assertEqual(ly.format, "srt")
        self.assertEqual([z.text for z in ly.zeilen], ["la la", "{chorus} na na"])

    def test_text_with_rough_times(self):
        ly = vocals.parse_lyrics("0:01 la la\n0:05 na na\n")
        self.assertEqual(ly.format, "text_mit_zeiten")
        self.assertEqual([z.start for z in ly.zeilen], [1.0, 5.0])
        self.assertEqual([z.text for z in ly.zeilen], ["la la", "na na"])

    def test_text_without_timestamps(self):
        ly = vocals.parse_lyrics("la la la\nna na na\n")
        self.assertEqual(ly.format, "text_ohne_zeiten")
        self.assertEqual([z.text for z in ly.zeilen], ["la la la", "na na na"])
        self.assertEqual([z.start for z in ly.zeilen], [None, None])
        self.assertTrue(all(z.zeit_geschaetzt for z in ly.zeilen))

    def test_empty_text(self):
        ly = vocals.parse_lyrics("   \n\n")
        self.assertEqual(ly.format, "leer")
        self.assertEqual(ly.zeilen, [])


class LyricsSyncHelperTests(unittest.TestCase):
    def test_parenthesized_text_keeps_its_section_and_timeline_row(self):
        for tag in ("", "[00:05.00]"):
            with self.subTest(tag=tag):
                text = f"[Strophe 1]\n{tag}(echo)\nnext\n(Chorus)\nlast"
                parsed = vocals.parse_lyrics(text)
                self.assertEqual([(z.text, z.abschnitt) for z in parsed.zeilen], [
                    ("(echo)", "Strophe 1"), ("next", "Strophe 1"), ("last", "Chorus"),
                ])
        _, timeline = lyrics_sync.build_timeline("[Chorus]\n[00:05.00](echo)\n[00:08.00]next")
        self.assertEqual([(entry["row"], entry["text"]) for entry in timeline],
                         [(2, "(echo)"), (3, "next")])
        self.assertEqual(lyrics_sync.set_anchor_in_line("(echo)", 5), "[00:05.00](echo)")
        for heading in ("Verse 2", "Vers 1", "Part 2", "Zwischenspiel", "Brücke"):
            with self.subTest(heading=heading):
                self.assertIsNone(lyrics_sync.set_anchor_in_line(f"({heading})", 5))

    def test_fmt_tag(self):
        self.assertEqual(lyrics_sync.fmt_tag(59.999), "[01:00.00]")
        self.assertEqual(lyrics_sync.fmt_tag(0), "[00:00.00]")
        self.assertEqual(lyrics_sync.fmt_tag(-3), "[00:00.00]")
        self.assertEqual(lyrics_sync.fmt_tag(61.5, "<>"), "<01:01.50>")

    def test_shift_line_clamps_at_zero(self):
        self.assertEqual(lyrics_sync.shift_line("[00:01.00]x", -5),
                         "[00:00.00]x")

    def test_shift_line_moves_word_tags_too(self):
        self.assertEqual(
            lyrics_sync.shift_line("[00:01.00]<00:01.50>la", 1.5),
            "[00:02.50]<00:03.00>la",
        )

    def test_set_anchor_in_line(self):
        self.assertEqual(
            lyrics_sync.set_anchor_in_line("[00:01.00]la la", 3.25),
            "[00:03.25]la la",
        )
        self.assertIsNone(lyrics_sync.set_anchor_in_line("[offset:+500]", 1.0))
        self.assertIsNone(lyrics_sync.set_anchor_in_line("[Chorus]", 1.0))
        self.assertIsNone(lyrics_sync.set_anchor_in_line("", 1.0))

    def test_build_timeline_from_lrc(self):
        ly, timeline = lyrics_sync.build_timeline(
            "[00:01.00]la la\n[00:05.00]na na\n"
        )
        self.assertEqual(ly.format, "lrc")
        self.assertEqual([d["t"] for d in timeline], [1.0, 5.0])
        self.assertEqual([d["row"] for d in timeline], [1, 2])
        self.assertEqual([d["text"] for d in timeline], ["la la", "na na"])

    def test_build_timeline_without_timestamps_is_empty(self):
        ly, timeline = lyrics_sync.build_timeline("la la la\nna na na\n")
        self.assertEqual(ly.format, "text_ohne_zeiten")
        self.assertEqual(timeline, [])


if __name__ == "__main__":
    unittest.main()
