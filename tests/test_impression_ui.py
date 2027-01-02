import copy
import sys
import tkinter as tk
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_switching_language_keeps_impression_keys_and_selections(tmp_path, monkeypatch):
    try:
        probe = tk.Tk()
        probe.destroy()
    except tk.TclError:
        pytest.skip("Tk display unavailable")

    import impression_i18n as i18n
    from hoerbild_app import HoerbildApp

    settings = tmp_path / "settings.json"
    monkeypatch.setattr(i18n, "settings_path", lambda: settings)
    app = HoerbildApp()
    try:
        app.nb.select(2)
        app.update()

        def assert_tags_reachable():
            canvas = app._tag_canvas
            first, *_, last = app._tag_chips.values()

            def tag_y(chip):
                y = 0
                widget = chip
                while widget is not app._impression_content:
                    y += widget.winfo_y()
                    widget = widget.master
                return y

            canvas.yview_moveto(tag_y(first) / canvas.bbox("all")[3])
            app.update()
            # Canvas coordinates avoid window-manager timing differences on Windows.
            assert canvas.canvasy(0) <= tag_y(first) < canvas.canvasy(canvas.winfo_height())
            canvas.yview_moveto(1)
            app.update()
            assert tag_y(last) + last.winfo_height() <= canvas.canvasy(canvas.winfo_height())
            assert tag_y(last) >= canvas.canvasy(0)
            canvas.yview_moveto(0)
            app.update()

        app.eindruck = {"regler": {"energie": 75}, "tags": ["fröhlich"],
                        "markierungen": [{"zeit_s": 2.5, "art": "gaensehaut"}],
                        "notiz": "Test"}
        app._apply_eindruck_to_ui()
        original = copy.deepcopy(app.eindruck)
        chip = app._tag_chips["fröhlich"]
        assert chip.active and chip.text == "fröhlich"
        assert_tags_reachable()

        app._language_choice.focus_force()
        app.update()
        app._language_var.set("English")
        app._language_choice.event_generate("<<ComboboxSelected>>")
        app.update()
        assert app.focus_get() is app and not app._typing()
        assert_tags_reachable()
        assert chip.active and chip.text == "fröhlich" and chip._label == "cheerful"
        assert "Goosebumps" in app.mark_list.get(0)
        assert app.eindruck == original
        assert i18n.load_language(settings) == "en"

        app._language_var.set("Deutsch")
        app._change_impression_language()
        app.update()
        assert_tags_reachable()
        assert chip.active and chip._label == "fröhlich"
        assert "Gänsehaut" in app.mark_list.get(0)
        assert app.eindruck == original
        assert i18n.load_language(settings) == "de"
        app.geometry("1000x640")
        app.update()
        assert_tags_reachable()
    finally:
        app.destroy()
