"""Unit tests for the word lists behind the text mood.

No audio file and no real song text: every sentence below is invented.

Run from the repository root with:
    python -m unittest discover -s tests -v
"""

import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Same stubs as in test_lyrics.py: vocals.py imports the audio stack at module
# level, but counting words never touches it.
for _name in ("librosa", "numpy"):
    try:
        __import__(_name)
    except ImportError:
        _stub = types.ModuleType(_name)
        if _name == "numpy":
            _stub.inf = float("inf")
        sys.modules[_name] = _stub

import vocals


def hits(text: str) -> dict:
    return {category: n for category, n in vocals._treffer(text).items() if n}


class TextWordsTests(unittest.TestCase):
    def test_german_war_die_and_hell_are_no_mood_words(self):
        self.assertEqual(hits("Ich war hier und die Sonne war hell"), {"freude": 1})
        self.assertEqual(hits("Die Nacht war kurz, der Himmel hell"), {})

    def test_english_war_die_and_hell_still_count(self):
        self.assertEqual(hits("the war will never die"), {"aggression": 1, "trauer": 2})
        self.assertEqual(hits("This is hell and I will die"), {"aggression": 1, "trauer": 1})

    def test_other_words_still_count_in_german_text(self):
        self.assertEqual(hits("Der Krieg war hell und ich bin allein"), {"aggression": 1, "trauer": 1})

    def test_a_single_english_word_does_not_make_a_german_text_english(self):
        self.assertEqual(hits("Baby, ich war bei dir und die Welt war hell, yeah"), {"liebe": 1, "freude": 1})

    def test_common_words_with_the_same_beginning_do_not_count(self):
        self.assertEqual(hits("I feel better in winter, the wind is at my window"), {})
        self.assertEqual(hits("We start to stare at Richard and Betty"), {})
        self.assertEqual(hits("Das ist bestimmt richtig, wir starten im Winter"), {})
        self.assertEqual(hits("Der Richter besteht auf Bestellung, der Bettler winkt"), {})

    def test_status_and_bed_words_still_count_in_all_forms(self):
        for word in ("star", "stars", "star's", "stardom", "starred", "starring", "win", "wins", "winner", "winners",
                     "winning", "winnin'", "rich", "richer", "richest", "riches", "richly", "richness",
                     "best", "beste", "besten", "bester", "bestes", "bestem", "bestseller", "Bestform", "Bestzeit", "Bestleistung"):
            with self.subTest(word=word):
                self.assertEqual(hits(word), {"staerke": 1})
        for word in ("Bett", "Bettes", "Betten", "Bettchen", "Bettdecke", "Bettlaken", "Bettkante", "Bettwäsche"):
            with self.subTest(word=word):
                self.assertEqual(hits(word), {"provokation": 1})

    def test_the_two_word_lists_do_not_overlap(self):
        self.assertFalse(vocals._DEUTSCHE_WOERTER & vocals._ENGLISCHE_WOERTER)


if __name__ == "__main__":
    unittest.main()
