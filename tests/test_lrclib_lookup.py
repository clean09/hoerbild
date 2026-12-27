"""Length check for lyrics found on lrclib.net. No network access."""

import unittest
import urllib.error
from unittest import mock

import lyrics_sync as ls

SONG = 180.0  # 3:00


def hit(duration, title="T"):
    return {"artistName": "A", "trackName": title, "duration": duration,
            "syncedLyrics": "[00:01.00]x"}


def lookup(hits, duration=SONG, exact=None):
    def fake(path, _params):
        if path == "/api/search":
            return hits
        if exact is None:
            raise urllib.error.HTTPError(path, 404, "Not Found", None, None)
        return exact

    with mock.patch.object(ls, "_http_json", fake):
        return ls.lrclib_lookup("A", "T", duration)


class LrclibLengthTests(unittest.TestCase):
    def test_hit_within_8_seconds_is_a_normal_success(self):
        for length in (180, 172, 188, 187.9):
            with self.subTest(length=length):
                text, info = lookup([hit(length)])
                self.assertEqual(text, "[00:01.00]x")
                self.assertIs(info["laenge_passt"], True)
                self.assertIsNone(ls.length_warning(info))

    def test_hit_with_another_length_is_returned_with_a_warning(self):
        for length in (412, 171.9, 188.1):
            with self.subTest(length=length):
                text, info = lookup([hit(length, "T (Extended)")])
                self.assertEqual(text, "[00:01.00]x")
                self.assertEqual(info["title"], "T (Extended)")
                self.assertIs(info["laenge_passt"], False)
        warning = ls.length_warning(lookup([hit(412)])[1])
        self.assertIn("Version mit 6:52", warning)
        self.assertIn("dein Song hat 3:00", warning)

    def test_closest_hit_wins(self):
        _, info = lookup([hit(None), hit(412), hit(183), hit(170)])
        self.assertEqual(info["duration"], 183)
        self.assertIs(info["laenge_passt"], True)

    def test_unknown_length_gives_no_warning(self):
        for hits, duration in (([hit(None)], SONG), ([hit(0)], SONG), ([hit("3:00")], SONG),
                               ([hit(412)], None), ([hit(412)], 0)):
            with self.subTest(hits=hits, duration=duration):
                text, info = lookup(hits, duration)
                self.assertEqual(text, "[00:01.00]x")
                self.assertIsNone(info["laenge_passt"])
                self.assertIsNone(ls.length_warning(info))

    def test_exact_match_is_checked_too(self):
        _, info = lookup([], exact=hit(181))
        self.assertIs(info["laenge_passt"], True)

    def test_no_hit(self):
        self.assertIsNone(lookup([]))


if __name__ == "__main__":
    unittest.main()
