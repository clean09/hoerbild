"""Source rows for subtitle cues in the timeline."""

import unittest

import lyrics_sync


class SubtitleTimelineTests(unittest.TestCase):
    def test_multiline_and_tagged_cues_use_first_text_row(self):
        text = (
            "1\n00:00:01,000 --> 00:00:03,000\nFirst\nsecond\n\n"
            "2\n00:00:04,000 --> 00:00:06,000\n<i>Third</i> fourth\n\n"
            "3\n00:00:07,000 --> 00:00:09,000\nLast\n"
        )
        _, entries = lyrics_sync.build_timeline(text)
        self.assertEqual(entries, [
            {"t": 1.0, "e": 3.0, "text": "First second", "row": 3},
            {"t": 4.0, "e": 6.0, "text": "Third fourth", "row": 8},
            {"t": 7.0, "e": 9.0, "text": "Last", "row": 12},
        ])

    def test_repeated_text_keeps_source_rows_after_sorting(self):
        text = (
            "\n1\n00:00:05,000 --> 00:00:06,000\nSame\n\n\n"
            "2\n00:00:01,000 --> 00:00:02,000\nSame\n"
        )
        _, entries = lyrics_sync.build_timeline(text.replace("\n", "\r\n"))
        self.assertEqual([(e["t"], e["row"]) for e in entries], [(1.0, 9), (5.0, 4)])

    def test_rough_times_keep_their_rows(self):
        _, entries = lyrics_sync.build_timeline("0:05 first\n0:10 second")
        self.assertEqual([e["row"] for e in entries], [1, 2])
