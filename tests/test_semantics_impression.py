import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONUTF8": "1"}


class ImpressionCliTests(unittest.TestCase):
    def test_sidecar_override_and_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            audio = folder / "tone.wav"
            rate = 22050
            with wave.open(str(audio), "wb") as wav:
                wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                wav.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / rate)))
                                         for i in range(rate * 4)))
            sidecar = audio.with_suffix(".eindruck.json")
            override = folder / "override.json"
            sidecar.write_text(json.dumps({"notiz": "Sidecar note"}), encoding="utf-8")
            override.write_text(json.dumps({"notiz": "Override note"}), encoding="utf-8")

            for args, expected in (([], "Sidecar note"), (["--impression", str(override)], "Override note"),
                                   (["--no-impression"], None)):
                with self.subTest(args=args):
                    result = subprocess.run([sys.executable, str(ROOT / "semantics.py"), str(audio),
                                             "--kompakt", *args], capture_output=True, text=True,
                                            encoding="utf-8", env=ENV)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    report = json.loads((folder / "tone_llm.json").read_text(encoding="utf-8"))
                    markdown = (folder / "tone_llm.md").read_text(encoding="utf-8")
                    if expected:
                        self.assertEqual(report["hoerer_eindruck"]["notiz"], expected)
                        self.assertIn(expected, markdown)
                    else:
                        self.assertNotIn("hoerer_eindruck", report)
                        self.assertNotIn("## Mein Eindruck", markdown)
            sidecar.unlink()
            result = subprocess.run([sys.executable, str(ROOT / "semantics.py"), str(audio), "--kompakt"],
                                    capture_output=True, text=True, encoding="utf-8", env=ENV)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("hoerer_eindruck", json.loads((folder / "tone_llm.json").read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
