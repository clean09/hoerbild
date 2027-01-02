import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import semantics


def console(encoding):
    return io.TextIOWrapper(io.BytesIO(), encoding=encoding, newline="\n")


def printed(stream):
    stream.flush()
    return stream.buffer.getvalue().decode(stream.encoding)


class SemanticsCliTests(unittest.TestCase):
    def test_missing_explicit_impression_stops_before_analysis(self):
        with TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.json"
            with patch.object(semantics.pa, "extract_features", side_effect=AssertionError("unexpected analysis")):
                with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as exit_info:
                    semantics.main(["song.wav", "--impression", str(missing)])
                self.assertEqual(exit_info.exception.code, 2)
                self.assertIn("--impression", err.getvalue())
                self.assertIn(str(missing), err.getvalue())
    def test_help_works_on_legacy_consoles(self):
        for module in (semantics, semantics.pa):
            for encoding in ("cp1252", "cp850", "ascii"):
                with self.subTest(module=module.__name__, encoding=encoding), \
                     redirect_stdout(console(encoding)) as out:
                    with self.assertRaises(SystemExit) as exit_info:
                        module.main(["--help"])
                    self.assertEqual(exit_info.exception.code, 0)
                    help_text = printed(out)
                    self.assertIn("usage:", help_text)
                    self.assertIn("Input audio file", help_text)
                    self.assertIn(f"Example: python {module.__name__}.py", help_text)

    def test_summary_prints_on_any_console(self):
        report = {"zusammenfassung_fuer_llm": "Tempo \u2248 120 BPM"}
        for encoding, expected in (("cp1252", "Tempo ? 120 BPM\n"), ("utf-8", "Tempo \u2248 120 BPM\n")):
            with self.subTest(encoding=encoding), TemporaryDirectory() as tmp, \
                 patch.object(semantics.pa, "extract_features"), \
                 patch.object(semantics, "build_report", return_value=report), \
                 patch.object(semantics, "to_markdown", return_value="# Report"), \
                 redirect_stdout(console(encoding)) as out:
                self.assertEqual(semantics.main([str(Path(tmp) / "song.wav")]), 0)
                self.assertEqual(printed(out), expected)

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

    def test_missing_lyrics_stops_before_analysis(self):
        with TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.lrc"
            with patch.object(semantics.pa, "extract_features") as extract:
                with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as exit_info:
                    semantics.main(["song.wav", "--lyrics", str(missing)])
                extract.assert_not_called()
                self.assertEqual(exit_info.exception.code, 2)
                self.assertIn("--lyrics", err.getvalue())
                self.assertIn(str(missing), err.getvalue())

    def test_distinct_outputs_in_new_folder(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "new" / "reports" / "report.json"
            report = {"zusammenfassung_fuer_llm": "Summary"}
            with patch.object(semantics.pa, "extract_features"), \
                 patch.object(semantics, "build_report", return_value=report), \
                 patch.object(semantics, "to_markdown", return_value="# Report"), \
                 redirect_stdout(io.StringIO()):
                result = semantics.main([str(Path(tmp) / "song.wav"), "--out", str(out)])
            self.assertEqual(result, 0)
            self.assertEqual(out.read_text(encoding="utf-8"), semantics.to_json(report))
            self.assertEqual(out.with_suffix(".md").read_text(encoding="utf-8"), "# Report")

    def test_out_refuses_to_overwrite_input_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "song.wav"
            lyrics = root / "song.lrc"
            impression = root / "impression.json"
            audio.write_bytes(b"RIFFaudio")
            lyrics.write_text("[00:01.00] hello", encoding="utf-8")
            impression.write_text('{"stimmung": "ruhig"}', encoding="utf-8")

            cases = [
                ("audio", audio, ["--out", str(audio)]),
                ("lyrics", lyrics, ["--lyrics", str(lyrics), "--out", str(lyrics)]),
                ("impression", impression, ["--impression", str(impression), "--out", str(impression)]),
            ]
            with patch.object(semantics.pa, "extract_features", side_effect=AssertionError("unexpected analysis")):
                for name, target, extra_args in cases:
                    with self.subTest(case=name), redirect_stderr(io.StringIO()) as err:
                        before = target.read_bytes()
                        with self.assertRaises(SystemExit) as exit_info:
                            semantics.main([str(audio), *extra_args])
                        self.assertEqual(exit_info.exception.code, 2)
                        self.assertIn("--out", err.getvalue())
                        self.assertEqual(target.read_bytes(), before)
