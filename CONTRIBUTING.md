# Contributing to Hörbild

Thanks for your interest! Bug reports, ideas and pull requests are welcome.

## Getting started

```powershell
git clone https://github.com/clean09/hoerbild.git
cd hoerbild
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pythonw start.py
```

Python 3.10 or newer is required.

## Before you open a pull request

- Keep changes focused: one fix or feature per pull request.
- Make sure every file still compiles: `python -m py_compile *.py`
- Run all tests: `pip install pytest`, then `python -m pytest -q`. You need no audio files.
  The same tests run on GitHub for every pull request, on Linux and Windows.
- Run an analysis from the command line on any audio file to check nothing broke:
  `python semantics.py some_file.wav --kompakt`
- If you change the GUI, add a screenshot to the pull request.

## Code style

- Plain Python, no extra frameworks. Keep new dependencies to a minimum.
- Many identifiers and report fields are German (`zeitlicher_verlauf`, `gesangs_charakter`, …).
  Keep existing names stable, because LLM prompts and datasets may depend on them.
  New code and comments may be in English.

## Please do not commit

- Audio files (MP3, WAV, …) or song lyrics. Use self-made test tones or
  royalty-free material instead.
- Analysis output (`*_llm.json`, `*.npz`, `*.eindruck.json`).

## Reporting bugs

Open an issue with your OS, Python version, the steps to reproduce, and the
error message or a screenshot. Do not attach copyrighted audio.

By contributing you agree that your contribution is licensed under the MIT License.
