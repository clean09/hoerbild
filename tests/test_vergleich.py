"""Spelling of the "change to the previous section" sentence."""

import unittest

import semantics


def _werte(rms, perkussiv, tonart):
    return {
        "dyn": {"rms_dbfs": rms},
        "freq": {"centroid_hz": 2000, "bass_hoehen_db": 0},
        "rhy": {"onsets_pro_s": 2, "perkussiv_anteil": perkussiv},
        "har": {"wechsel_pro_takt": 0.5, "tonart": {"name": tonart, "korrelation": 0.8}},
    }


class VergleichTests(unittest.TestCase):
    def test_only_the_first_letter_changes(self):
        self.assertEqual(
            semantics._vergleich(_werte(-20, 0.3, "C-Dur"), _werte(-10, 0.5, "G-Dur")),
            "Schlagartig lauter (+10.0 dB) – wirkt wie ein Ausbruch/Drop, "
            "Drums treten stärker hervor, Tonartwechsel C-Dur → G-Dur.",
        )

    def test_no_change_keeps_its_sentence(self):
        werte = _werte(-20, 0.3, "C-Dur")
        self.assertEqual(
            semantics._vergleich(werte, werte),
            "Kaum Veränderung – setzt das Vorherige fort.",
        )


if __name__ == "__main__":
    unittest.main()
