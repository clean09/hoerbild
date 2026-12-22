import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import semantics


class SemanticsCliTests(unittest.TestCase):
    def test_invalid_arguments_stop_before_analysis(self):
        with patch.object(semantics.pa, "extract_features", side_effect=AssertionError("unexpected analysis")):
            for args in (["--out", "report.md"], ["--out", "report.MD"],
                         ["--fenster", "0"], ["--fenster=-5"], ["--fenster", "nan"],
                         ["--fenster", "inf"]):
                with self.subTest(args=args), redirect_stderr(io.StringIO()) as err:
                    with self.assertRaises(SystemExit) as exit_info:
                        semantics.main(["song.wav", *args])
                    self.assertEqual(exit_info.exception.code, 2)
                    self.assertIn(args[0].split("=")[0], err.getvalue().splitlines()[-1])

    def test_distinct_outputs(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.json"
            report = {"zusammenfassung_fuer_llm": "Summary"}
            with patch.object(semantics.pa, "extract_features"), \
                 patch.object(semantics, "build_report", return_value=report), \
                 patch.object(semantics, "to_markdown", return_value="# Report"), \
                 redirect_stdout(io.StringIO()):
                result = semantics.main([str(out.with_suffix(".wav")), "--out", str(out)])
            self.assertEqual(result, 0)
            self.assertEqual(out.read_text(encoding="utf-8"), semantics.to_json(report))
            self.assertEqual(out.with_suffix(".md").read_text(encoding="utf-8"), "# Report")
