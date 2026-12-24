"""An LRC line with several time stamps appears once per time stamp."""

import unittest

import lyrics_sync


class LrcRepeatedTimestampTests(unittest.TestCase):
    def test_line_with_two_time_stamps_gets_both_entries(self):
        text = "[00:10.00][00:50.00]la la\n[00:30.00]na na\n"
        _, entries = lyrics_sync.build_timeline(text)
        self.assertEqual([(d["t"], d["text"], d["row"]) for d in entries], [
            (10.0, "la la", 1),
            (30.0, "na na", 2),
            (50.0, "la la", 1),
        ])
