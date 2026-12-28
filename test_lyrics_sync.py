import unittest

from lyrics_sync import clean_title, guess_meta


class CleanTitleTests(unittest.TestCase):
    def test_removes_noise_brackets(self):
        cases = [
            ("Song (Official Audio)", "Song"),
            ("Song [Lyrics]", "Song"),
            ("Song (Official Video)", "Song"),
            ("Song (Official Music Video)", "Song"),
            ("Song (Lyric Video)", "Song"),
            ("Song (Lyrics)", "Song"),
            ("Song [Official Audio]", "Song"),
            ("Song (Audio)", "Song"),
            ("Song (Visualizer)", "Song"),
            ("Song (HD)", "Song"),
            ("Song (Official Lyric Video)", "Song"),
            ("Song (Official Lyrics Video)", "Song"),
            ("Song (Official HD Video)", "Song"),
            ("Song [Official Video]", "Song"),
            ("Song (Official Visualizer)", "Song"),
            ("Song (4K Video)", "Song"),
            ("Song (official audio)", "Song"),
        ]
        for title, expected in cases:
            with self.subTest(title=title):
                self.assertEqual(clean_title(title), expected)

    def test_keeps_meaningful_brackets(self):
        self.assertEqual(clean_title("Song (Live)"), "Song (Live)")
        self.assertEqual(clean_title("Song (Remix)"), "Song (Remix)")
        self.assertEqual(clean_title("Song (Remastered 2011)"), "Song (Remastered 2011)")
        self.assertEqual(clean_title("Song (Video Killed the Radio Star)"), "Song (Video Killed the Radio Star)")
        self.assertEqual(clean_title("Song (Offizielles Musikvideo)"), "Song (Offizielles Musikvideo)")

    def test_existing_cases_still_work(self):
        self.assertEqual(clean_title("01 - Song (feat. X)"), "Song")
        self.assertEqual(clean_title("Song ft. Y"), "Song")

    def test_removes_track_numbers(self):
        # A separator or a leading zero marks a track number.
        for title in ("01 - Song", "01. Song", "01 Song", "001 Song", "1. Song",
                      "7 - Song", "12) Song", "12_ Song", "101 - Song",
                      "01 – Song", "12 – Song", "12 — Song"):
            with self.subTest(title=title):
                self.assertEqual(clean_title(title), "Song")

    def test_keeps_numbers_that_belong_to_the_title(self):
        for title in ("99 Luftballons", "7 Years", "24 Hours", "500 Miles", "1999", "22"):
            with self.subTest(title=title):
                self.assertEqual(clean_title(title), title)

    def test_removes_only_the_track_number_before_a_number(self):
        self.assertEqual(clean_title("02 - 99 Luftballons"), "99 Luftballons")
        self.assertEqual(clean_title("02 99 Luftballons"), "99 Luftballons")


class GuessMetaTests(unittest.TestCase):
    def test_reads_artist_and_title_from_the_file_name(self):
        cases = [
            ("Nena - 99 Luftballons.mp3", ("Nena", "99 Luftballons")),
            ("03 - Nena - 99 Luftballons.mp3", ("Nena", "99 Luftballons")),
            ("03 Nena - 99 Luftballons.mp3", ("Nena", "99 Luftballons")),
            ("3. Nena - 99 Luftballons.mp3", ("Nena", "99 Luftballons")),
            ("12 – Nena – 99 Luftballons.mp3", ("Nena", "99 Luftballons")),
            ("12 — Nena — 99 Luftballons.mp3", ("Nena", "99 Luftballons")),
            ("50 Cent - In da Club.mp3", ("50 Cent", "In da Club")),
        ]
        for name, expected in cases:
            with self.subTest(name=name):
                self.assertEqual(guess_meta(name)[:2], expected)

    def test_track_number_before_a_long_dash_is_not_the_artist(self):
        self.assertEqual(guess_meta("Nena/Album/12 – Song.mp3")[:2], ("Nena", "Song"))


if __name__ == "__main__":
    unittest.main()
