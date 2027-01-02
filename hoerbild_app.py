"""
hoerbild_app.py – Desktop-Oberfläche für die psychoakustische Analyse

Start:  python hoerbild_app.py [optional: datei.mp3]

Ablauf in der App:
    1. "Datei öffnen" → MP3/WAV/FLAC/OGG wählen
    2. Einstellungen anpassen (Sample-Rate, Mel-Bänder, A-Gewichtung …)
    3. "Analysieren" → Hörbild erscheint rechts, Kennzahlen links
    4. Exportieren: Features (.npz) für das neuronale Netz, Grafik (.png),
       vorverarbeitetes Mono-Signal (.wav)
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import traceback
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,
                                               NavigationToolbar2Tk)

import tkinter.font as tkfont

import matplotlib.patheffects as pe

import numpy as np

import psychoacoustics as pa
from player import Player
import semantics as sem
import vocals as voc
import lyrics_sync as ls
import listener as lis
import impression_i18n as ii
from uikit import (RoundBtn, Slider, Chip, FlowFrame, mix)
from pult import (Fader, Knob, CdjBtn, Lcd, VuMeter, Pad, add_screws, GOLD)

# --------------------------------------------------------------------------- #
# Farben und Schriften
# --------------------------------------------------------------------------- #
BG = "#0e0e10"        # Fensterhintergrund
PANEL = "#16161a"     # Seitenleiste
LINE = "#2a2a30"      # Trennlinien
FG = "#e8e6e1"        # Haupttext
MUTED = "#8a8893"     # Nebentext
ACCENT = "#ff6b4a"    # Akzent (Buttons, BPM)
ACCENT_HOVER = "#ff866a"

FONT = "Segoe UI"
SEG_COLORS = {"A": ACCENT, "B": "#7fd1b9", "C": "#e8c170", "D": "#a99cf0",
              "E": "#6fb3e0", "F": "#d79ac0", "G": "#9db58a", "H": "#c9a08a"}
MINT = "#7fd1b9"
NEG_MOMENTE = {"langweilig", "stoert"}
AUDIO_TYPES = [("Audiodateien", "*.mp3 *.wav *.flac *.ogg *.m4a *.aiff"),
               ("Alle Dateien", "*.*")]


class HoerbildApp(tk.Tk):
    # Test-/Sonderfall: fester Pfad für die Eindruck-Datei (statt <stem>.eindruck.json)
    eindruck_pfad_override: Path | None = None

    def __init__(self, initial_file: str | None = None):
        super().__init__()
        self.title("Hörbild – Audio, Gesang und Text so analysieren, wie der Mensch hört")
        self.geometry("1440x920")
        self.minsize(1000, 640)
        self.configure(bg=BG)

        self.file: Path | None = None
        self.feats: pa.PerceptualFeatures | None = None
        self.bericht: dict | None = None
        self.worker: threading.Thread | None = None
        self.events: queue.Queue = queue.Queue()

        # Player / Mitlaufen
        self.player: Player | None = None
        self._audio_gen = 0
        self._seeking = False
        self._run_offset = 0.0
        self._offset = 0.0
        self._bg = None
        self._lines: list = []
        self._main_axes: list = []
        self._segs: list[dict] = []
        self._lyr_lines: list[dict] = []
        self._seg_ranges: list[tuple[str, str] | None] = []
        self._cur_seg = -2
        self._cur_lyr = -2
        self._lyr_idx: dict[int, str] = {}
        self._tx_lines: list[dict] = []     # Zeiten aus dem Lyrics-Textfeld
        self._tx_mode = False
        self._tx_job = None
        self.eindruck = lis.leerer_eindruck()
        self.impression_language = ii.load_language()
        self._eind_loading = False
        self._eind_save_job = None
        self._eind_rep_job = None
        self._mark_artists: list = []
        self._mel_ax = None
        self._kpi_full: dict = {}
        self._beat_i = -2
        self._levels = None
        self.vu_ignore_volume = False
        self._now_texts = ("", "")
        self._last_key = None
        self._force_redraw = True

        self._init_style()
        self._build_ui()
        self.after(80, self._poll_events)
        self.after(40, self._tick)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        if initial_file:
            self._set_file(Path(initial_file))

    # ------------------------------------------------------------------ Stil
    def _init_style(self) -> None:
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=PANEL, foreground=FG, fieldbackground=BG,
                    bordercolor=LINE, lightcolor=PANEL, darkcolor=PANEL,
                    font=(FONT, 10))
        s.configure("TLabel", background=PANEL, foreground=FG)
        s.configure("Muted.TLabel", foreground=MUTED, font=(FONT, 9))
        s.configure("Head.TLabel", font=(FONT, 9, "bold"), foreground=MUTED)
        s.configure("Title.TLabel", font=(FONT, 22, "bold"))
        s.configure("Big.TLabel", font=(FONT, 38, "bold"), foreground=ACCENT)
        s.configure("TFrame", background=PANEL)
        s.configure("Bg.TFrame", background=BG)
        s.configure("TCheckbutton", background=PANEL, foreground=FG)
        s.map("TCheckbutton", background=[("active", PANEL)])
        s.configure("TRadiobutton", background=PANEL, foreground=FG)
        s.map("TRadiobutton", background=[("active", PANEL)])
        s.configure("TCombobox", arrowcolor=FG, foreground=FG,
                    selectbackground=BG, selectforeground=FG)
        s.map("TCombobox", fieldbackground=[("readonly", BG)])
        s.configure("TEntry", foreground=FG, insertcolor=FG)
        s.configure("Horizontal.TProgressbar", troughcolor=BG,
                    background=ACCENT, bordercolor=BG, thickness=6)

        # Buttons
        s.configure("Accent.TButton", background=ACCENT, foreground="#111",
                    font=(FONT, 11, "bold"), padding=(14, 10), borderwidth=0)
        s.map("Accent.TButton",
              background=[("disabled", LINE), ("active", ACCENT_HOVER)],
              foreground=[("disabled", MUTED)])
        s.configure("Ghost.TButton", background=PANEL, foreground=FG,
                    padding=(12, 7), borderwidth=1, bordercolor="#3a3a42",
                    lightcolor=PANEL, darkcolor=PANEL, relief="flat",
                    focuscolor=PANEL)
        s.map("Ghost.TButton",
              background=[("disabled", PANEL), ("pressed", "#121215"),
                          ("active", "#1d1d22")],
              bordercolor=[("disabled", LINE), ("pressed", "#4a4a52"),
                           ("active", "#5a5a64")],
              lightcolor=[("pressed", "#121215"), ("active", "#1d1d22")],
              darkcolor=[("pressed", "#121215"), ("active", "#1d1d22")],
              foreground=[("disabled", "#55555d"), ("active", "#ffffff")])
        s.layout("Dark.Vertical.TScrollbar", [
            ("Vertical.Scrollbar.trough", {"sticky": "ns", "children": [
                ("Vertical.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"})]})])
        s.configure("Dark.Vertical.TScrollbar", troughcolor=BG, background="#2e2e35",
                    bordercolor=BG, lightcolor="#2e2e35", darkcolor="#2e2e35",
                    gripcount=0, width=8, borderwidth=0)
        s.map("Dark.Vertical.TScrollbar",
              background=[("pressed", "#4a4a52"), ("active", "#3a3a42")],
              lightcolor=[("pressed", "#4a4a52"), ("active", "#3a3a42")],
              darkcolor=[("pressed", "#4a4a52"), ("active", "#3a3a42")])
        s.configure("Time.TLabel", background=BG, foreground=FG,
                    font=("Consolas", 11))
        s.configure("Now.TLabel", background=BG, foreground=ACCENT,
                    font=(FONT, 9, "bold"))
        s.configure("Line.TLabel", background=BG, foreground=FG,
                    font=(FONT, 14))
        s.configure("Kpi.TLabel", background=BG, foreground=FG,
                    font=(FONT, 22, "bold"))
        s.configure("KpiAccent.TLabel", background=BG, foreground=ACCENT,
                    font=(FONT, 22, "bold"))
        s.configure("KpiHead.TLabel", background=BG, foreground=MUTED,
                    font=(FONT, 9))
        s.configure("BgMuted.TLabel", background=BG, foreground=MUTED,
                    font=(FONT, 9))
        s.configure("Bg.TCheckbutton", background=BG, foreground=FG)
        s.map("Bg.TCheckbutton", background=[("active", BG)])
        s.configure("Flat.TNotebook", background=BG, borderwidth=0,
                    tabmargins=(0, 0, 0, 0), lightcolor=BG, darkcolor=BG,
                    bordercolor=BG)
        s.layout("Flat.TNotebook.Tab", [])
        self.option_add("*TCombobox*Listbox.background", BG)
        self.option_add("*TCombobox*Listbox.foreground", FG)
        self.option_add("*TCombobox*Listbox.selectBackground", ACCENT)

    # ------------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        side = ttk.Frame(self, padding=(22, 20), width=330)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        tk.Frame(self, bg=LINE, width=1).pack(side="left", fill="y")

        main = ttk.Frame(self, style="Bg.TFrame")
        main.pack(side="left", fill="both", expand=True)

        # --- Kopf
        ttk.Label(side, text="Hörbild", style="Title.TLabel").pack(anchor="w")
        ttk.Label(side, text="Audio, Gesang und Text so analysieren,\nwie der Mensch hört",
                  style="Muted.TLabel").pack(anchor="w", pady=(0, 14))

        # --- Datei
        self._section(side, "DATEI", first=True)
        ttk.Button(side, text="Datei öffnen …", style="Ghost.TButton",
                   command=self._choose_file).pack(fill="x")
        self.file_lbl = ttk.Label(side, text="Keine Datei gewählt",
                                  style="Muted.TLabel", wraplength=280)
        self.file_lbl.pack(anchor="w", pady=(6, 0))

        # --- Einstellungen
        self._section(side, "EINSTELLUNGEN")
        grid = ttk.Frame(side)
        grid.pack(fill="x")
        grid.columnconfigure(1, weight=1)

        self.sr_var = tk.StringVar(value="22050")
        self.mels_var = tk.StringVar(value="128")
        self.hop_var = tk.StringVar(value="512")
        self.offset_var = tk.StringVar(value="0")
        self.dur_var = tk.StringVar(value="")
        self.seg_var = tk.StringVar(value="Automatisch")
        self.win_var = tk.StringVar(value="15")
        self.aw_var = tk.BooleanVar(value=True)
        self.layout_var = tk.StringVar(value="cnn")

        self._combo(grid, 0, "Sample-Rate (Hz)", self.sr_var,
                    ["16000", "22050", "32000", "44100"])
        self._combo(grid, 1, "Mel-Bänder", self.mels_var,
                    ["64", "96", "128", "256"])
        self._combo(grid, 2, "Hop-Länge", self.hop_var,
                    ["256", "512", "1024"])
        self._entry(grid, 3, "Start (s)", self.offset_var)
        self._entry(grid, 4, "Länge (s, leer = alles)", self.dur_var)
        self._combo(grid, 5, "Segmente", self.seg_var,
                    ["Automatisch", "Feste Fenster"])
        self._entry(grid, 6, "Fenster (s)", self.win_var)

        ttk.Checkbutton(side, text="A-Gewichtung (Gehörkurve)",
                        variable=self.aw_var).pack(anchor="w", pady=(8, 4))
        lay = ttk.Frame(side)
        lay.pack(anchor="w", pady=(2, 0))
        ttk.Label(lay, text="NN-Layout:").pack(side="left", padx=(0, 8))
        ttk.Radiobutton(lay, text="CNN", value="cnn",
                        variable=self.layout_var).pack(side="left")
        ttk.Radiobutton(lay, text="Transformer", value="transformer",
                        variable=self.layout_var).pack(side="left", padx=8)

        # --- Analyse
        self.run_btn = ttk.Button(side, text="Analysieren", state="disabled",
                                  style="Accent.TButton", command=self._run)
        self.run_btn.pack(fill="x", pady=(16, 8))
        self.progress = ttk.Progressbar(side, mode="determinate", maximum=1.0)
        self.progress.pack(fill="x")
        self.status_lbl = ttk.Label(side, text="Bereit", style="Muted.TLabel",
                                    wraplength=285)
        self.status_lbl.pack(anchor="w", pady=(4, 0))

        # --- Export (unten verankert, zwei Reihen)
        exp = ttk.Frame(side)
        exp.pack(side="bottom", fill="x")
        exp.columnconfigure((0, 1, 2), weight=1, uniform="e")
        self.export_btns = []
        self.report_btns = []
        specs = (("Features", self._export_npz, 0, 0, False),
                 ("Grafik", self._export_png, 0, 1, False),
                 ("Audio", self._export_wav, 0, 2, False),
                 ("JSON", self._export_json, 1, 0, True),
                 ("Text (.md)", self._export_md, 1, 1, True))
        for text, cmd, r, c, rep in specs:
            b = ttk.Button(exp, text=text, style="Ghost.TButton",
                           state="disabled", command=cmd)
            b.grid(row=r, column=c, sticky="ew", padx=(0, 8), pady=(0, 8))
            (self.report_btns if rep else self.export_btns).append(b)
        exp_head = ttk.Frame(side)
        exp_head.pack(side="bottom", fill="x", pady=(16, 8))
        ttk.Label(exp_head, text="EXPORT", style="Head.TLabel").pack(side="left")
        tk.Frame(exp_head, bg=LINE, height=1).pack(side="left", fill="x",
                                                   expand=True, padx=(8, 0))

        # --- Ergebnis-Leiste (rechts oben)
        bar = ttk.Frame(main, style="Bg.TFrame", padding=(24, 16, 24, 8))
        bar.pack(side="top", fill="x")
        self.kpi_bar = bar
        self._kpi_font = tkfont.Font(family=FONT, size=22, weight="bold")
        self.kpi = {}
        for i, (key, head, style) in enumerate((
                ("tempo", "TEMPO", "KpiAccent.TLabel"),
                ("tonart", "TONART", "Kpi.TLabel"),
                ("stimmung", "STIMMUNG", "Kpi.TLabel"),
                ("form", "FORM", "Kpi.TLabel"),
                ("stimme", "STIMME", "Kpi.TLabel"))):
            col = ttk.Frame(bar, style="Bg.TFrame")
            col.grid(row=0, column=i, sticky="w", padx=(0, 28))
            if key == "tempo":
                lcd = Lcd(col, "BPM", "–", ACCENT, size=22, width=4)
                lcd.pack(anchor="w")
                self.kpi[key] = lcd.val
                continue
            ttk.Label(col, text=head, style="KpiHead.TLabel").pack(
                anchor="w", pady=(0, 2))
            lbl = ttk.Label(col, text="–", style=style)
            lbl.pack(anchor="w")
            self.kpi[key] = lbl
        bar.bind("<Configure>", lambda e: self._fit_kpis())
        tk.Frame(main, bg=LINE, height=1).pack(side="top", fill="x")

        # --- Transportleiste (Deck-Panel)
        tr = tk.Frame(main, bg=BG, highlightthickness=1,
                      highlightbackground=LINE)
        tr.pack(side="top", fill="x", padx=16, pady=(12, 0))
        inner = tk.Frame(tr, bg=BG)
        inner.pack(fill="x", padx=20, pady=(10, 8))
        row = tk.Frame(inner, bg=BG)
        row.pack(fill="x")
        self.stop_btn = CdjBtn(row, "■", "CUE", self._stop_play, ring=GOLD,
                               always_lit=True)
        self.stop_btn.configure(state="disabled")
        self.stop_btn.pack(side="left")
        self.play_btn = CdjBtn(row, "▶", "PLAY / PAUSE", self._toggle_play)
        self.play_btn.configure(state="disabled")
        self.play_btn.pack(side="left", padx=(8, 16))
        self.elapsed_lcd = Lcd(row, "ELAPSED", "0:00", MINT, size=16, width=5)
        self.elapsed_lcd.pack(side="left")
        self.total_lcd = Lcd(row, "TOTAL", "0:00", mix(MINT, BG, 0.45),
                             size=16, width=5)
        self.total_lcd.pack(side="left", padx=(8, 0))
        self.vu = VuMeter(row)
        self.vu.pack(side="right", padx=(8, 0))
        self.vol_scale = Knob(row, value=0.8, label="VOL", default=0.8,
                              command=self._on_volume)
        self.vol_scale.pack(side="right", padx=(16, 0))
        self.seek_scale = Fader(row, "h", value=0.0, command=self._seek_cmd,
                                press=self._seek_press,
                                release=self._seek_release, fill=True,
                                step=0.01)
        self.seek_scale.pack(side="left", fill="x", expand=True, padx=(20, 0))
        # Hot-Cue-Pads (Tasten 1-8)
        self.moment_flow = FlowFrame(inner, bg=BG, hgap=6, vgap=6)
        self.moment_flow.configure(height=38)
        self.moment_flow.pack(fill="x", pady=(8, 0))
        self._moment_chips = {}
        for i, (k, (name, sym, _b)) in enumerate(lis.MOMENTE.items(), 1):
            col = MUTED if k in NEG_MOMENTE else (
                ACCENT if k in ("gaensehaut", "lieblingsstelle", "hoehepunkt")
                else MINT)
            c = Pad(self.moment_flow, i, sym, self._tr(name), col,
                    lambda k=k: self._add_mark(k))
            self.moment_flow.add(c)
            self._moment_chips[k] = c
        self.now_part = ttk.Label(inner, text="", style="Now.TLabel")
        self.now_part.pack(fill="x", anchor="w", pady=(8, 0))
        self.now_line = ttk.Label(inner, text="", style="Line.TLabel")
        self.now_line.pack(fill="x", anchor="w")
        self._font_line = tkfont.Font(family=FONT, size=14)
        self._font_part = tkfont.Font(family=FONT, size=9, weight="bold")
        self.now_line.bind("<Configure>", lambda e: self._render_now())
        add_screws(tr)

        # --- Notebook mit eigener flacher Tab-Leiste
        self.tabbar = tk.Frame(main, bg=BG)
        self.tabbar.pack(side="top", fill="x", padx=(24, 24), pady=(16, 0))
        tk.Frame(main, bg=LINE, height=1).pack(side="top", fill="x",
                                               padx=(24, 24))
        self.nb = ttk.Notebook(main, style="Flat.TNotebook")
        self.nb.pack(fill="both", expand=True, padx=(12, 12), pady=(8, 16))
        tab_bild = ttk.Frame(self.nb, style="Bg.TFrame")
        tab_lyr = ttk.Frame(self.nb, style="Bg.TFrame")
        tab_eind = ttk.Frame(self.nb, style="Bg.TFrame")
        tab_txt = ttk.Frame(self.nb, style="Bg.TFrame")
        tab_json = ttk.Frame(self.nb, style="Bg.TFrame")
        tab_nn = ttk.Frame(self.nb, style="Bg.TFrame")
        names = ("Hörbild", "Lyrics", self._tr("Mein Eindruck"), "LLM-Text", "LLM-JSON",
                 "NN-Input")
        for t, name in zip((tab_bild, tab_lyr, tab_eind, tab_txt, tab_json,
                            tab_nn), names):
            self.nb.add(t, text=name)
        self._tab_items = []
        for i, name in enumerate(names):
            box = tk.Frame(self.tabbar, bg=BG, cursor="hand2")
            box.pack(side="left", padx=(0, 24))
            lb = tk.Label(box, text=name, bg=BG, fg=MUTED, font=(FONT, 10),
                          pady=8)
            lb.pack()
            ul = tk.Frame(box, bg=BG, height=2)
            ul.pack(fill="x")
            for w in (box, lb):
                w.bind("<Button-1>", lambda e, i=i: self.nb.select(i))
                w.bind("<Enter>", lambda e, i=i: self._tab_hover(i, True))
                w.bind("<Leave>", lambda e, i=i: self._tab_hover(i, False))
            self._tab_items.append((lb, ul))
        self.nb.bind("<<NotebookTabChanged>>", lambda e: self._sync_tabbar())
        self._sync_tabbar()

        # Hörbild
        self.fig = Figure(figsize=(10, 8), dpi=100, facecolor=BG)
        self.canvas = FigureCanvasTkAgg(self.fig, master=tab_bild)
        bar_frame = tk.Frame(tab_bild, bg=BG)
        bar_frame.pack(side="bottom", fill="x")
        toolbar = NavigationToolbar2Tk(self.canvas, bar_frame,
                                       pack_toolbar=False)
        toolbar.pack(side="left", padx=8, pady=6)
        self.toolbar = toolbar
        self.canvas.mpl_connect("draw_event", self._on_draw)
        self.canvas.mpl_connect("button_press_event", self._on_plot_click)
        self.canvas.get_tk_widget().bind(
            "<Configure>", lambda e: setattr(self, "_bg", None), add="+")
        self.canvas.get_tk_widget().configure(bg=BG, highlightthickness=0)
        self.canvas.get_tk_widget().pack(fill="both", expand=True,
                                         padx=8, pady=(8, 0))
        self._draw_placeholder()

        # Lyrics
        lbar = ttk.Frame(tab_lyr, style="Bg.TFrame")
        lbar.pack(side="top", fill="x", padx=8, pady=(10, 2))
        lbar2 = ttk.Frame(tab_lyr, style="Bg.TFrame")
        lbar2.pack(side="top", fill="x", padx=8, pady=(0, 6))
        for bar, items in ((lbar, (
                ("Lyrics laden …", self._load_lyrics_dialog),
                ("Leeren", lambda: self.lyrics_txt.delete("1.0", "end")),
                ("Online synchronisieren …", self._sync_online_dialog),
                ("Rückgängig", self._lyrics_undo))),
                (lbar2, (
                ("Zeile beginnt jetzt", self._anchor_at_cursor),
                ("−0,5 s", lambda: self._shift_times(-0.5)),
                ("+0,5 s", lambda: self._shift_times(0.5)),
                ("Als .lrc speichern", self._save_lrc)))):
            for txt, cmd in items:
                ttk.Button(bar, text=txt, style="Ghost.TButton",
                           command=cmd).pack(side="left", padx=(0, 8))
        ttk.Label(tab_lyr, style="BgMuted.TLabel", wraplength=1100,
                  text="Ungenau? „Online synchronisieren“ oder beim Abspielen "
                       "Strg+Klick auf die Zeile, die gerade beginnt. Danach "
                       "„Als .lrc speichern“.").pack(side="bottom", anchor="w",
                                                    padx=10, pady=(4, 8))
        self.lyrics_txt = self._text_area(tab_lyr, readonly=False)

        self._build_eindruck(tab_eind)

        # LLM-Text
        self.md_txt = self._text_area(tab_txt, readonly=True)

        # LLM-JSON
        jbar = ttk.Frame(tab_json, style="Bg.TFrame")
        jbar.pack(side="top", fill="x", padx=8, pady=(10, 6))
        self.compact_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(jbar, text="kompakt", variable=self.compact_var,
                        style="Bg.TCheckbutton",
                        command=self._refresh_json).pack(side="left")
        self.json_txt = self._text_area(tab_json, readonly=True)

        # NN-Input
        self.nn_txt = self._text_area(tab_nn, readonly=True)
        self._set_text(self.nn_txt, "Noch keine Analyse.")

        self.md_txt.tag_configure("seg_cur", background="#2a1d1a")
        self.md_txt.tag_configure("seg_head", background="#2a1d1a",
                                  foreground=ACCENT)
        self.lyrics_txt.tag_configure("lyr_cur", background="#2a1d1a",
                                      foreground=ACCENT)
        self.lyrics_txt.configure(undo=True, autoseparators=True, maxundo=-1)
        self.lyrics_txt.bind("<Control-Button-1>", self._on_lyrics_ctrl_click)
        self.lyrics_txt.bind("<<Modified>>", self._on_lyrics_modified)
        for tw in (self.md_txt, self.lyrics_txt):
            tw.tag_raise("sel")
        for w in (self.play_btn, self.stop_btn):
            w.configure(takefocus=False)
        for w in (self.nb, self.seek_scale, self.vol_scale):
            w.bind("<space>", self._key_space)
            w.bind("<Left>", lambda e: self._key_seek(-5))
            w.bind("<Right>", lambda e: self._key_seek(5))
        self.bind("<space>", self._key_space)
        self.bind("<Left>", lambda e: self._key_seek(-5))
        self.bind("<Right>", lambda e: self._key_seek(5))
        self.bind("<Control-o>", lambda e: self._choose_file())
        self.bind("<Key>", self._on_key_moment, add="+")
        self.bind("<Return>", lambda e: self._run()
                  if not isinstance(self.focus_get(), tk.Text) else None)

    def _text_area(self, parent, readonly: bool) -> tk.Text:
        fr = ttk.Frame(parent, style="Bg.TFrame")
        fr.pack(fill="both", expand=True, padx=8, pady=(0, 6))
        sb = ttk.Scrollbar(fr, orient="vertical", style="Dark.Vertical.TScrollbar")
        sb.pack(side="right", fill="y")
        t = tk.Text(fr, bg=PANEL, fg=FG, insertbackground=FG,
                    selectbackground=ACCENT, selectforeground="#111",
                    font=("Consolas", 10), relief="flat", wrap="word",
                    highlightthickness=1, highlightbackground=LINE,
                    highlightcolor=LINE, padx=10, pady=8,
                    yscrollcommand=sb.set)
        t.pack(side="left", fill="both", expand=True)
        sb.configure(command=t.yview)
        if readonly:
            t.configure(state="disabled")
        return t

    @staticmethod
    def _set_text(t: tk.Text, text: str) -> None:
        ro = str(t.cget("state")) == "disabled"
        t.configure(state="normal")
        t.delete("1.0", "end")
        t.insert("1.0", text)
        if ro:
            t.configure(state="disabled")

    def _section(self, parent, text: str, first: bool = False) -> None:
        f = ttk.Frame(parent)
        f.pack(fill="x", pady=(8 if first else 24, 8))
        ttk.Label(f, text=text, style="Head.TLabel").pack(side="left")
        tk.Frame(f, bg=LINE, height=1).pack(side="left", fill="x",
                                            expand=True, padx=(8, 0))

    def _combo(self, grid, row, label, var, values) -> None:
        ttk.Label(grid, text=label).grid(row=row, column=0, sticky="w", pady=3)
        ttk.Combobox(grid, textvariable=var, values=values, width=9).grid(
            row=row, column=1, sticky="e", pady=3)

    def _entry(self, grid, row, label, var) -> None:
        ttk.Label(grid, text=label).grid(row=row, column=0, sticky="w", pady=3)
        ttk.Entry(grid, textvariable=var, width=11).grid(
            row=row, column=1, sticky="e", pady=3)

    def _draw_placeholder(self) -> None:
        self.fig.clear()
        self.fig.text(0.5, 0.54, "Hörbild", ha="center", va="center",
                      fontsize=64, fontweight="bold", color="#25252b")
        self.fig.text(0.5, 0.44, "Datei öffnen (Strg+O) und analysieren",
                      ha="center", color=MUTED, fontsize=12)
        self.canvas.draw_idle()

    # -------------------------------------------------------------- Aktionen
    def _choose_file(self) -> None:
        path = filedialog.askopenfilename(title="Audiodatei wählen",
                                          filetypes=AUDIO_TYPES)
        if path:
            self._set_file(Path(path))

    def _set_file(self, path: Path) -> None:
        if not path.is_file():
            messagebox.showerror("Datei nicht gefunden", str(path))
            return
        self.file = path
        size_mb = path.stat().st_size / 1e6
        self.file_lbl.configure(text=f"{path.name}\n{size_mb:.1f} MB",
                                foreground=FG)
        self.run_btn.configure(state="normal")
        self.status_lbl.configure(text="Bereit – „Analysieren“ drücken")
        self._load_audio(path)
        try:
            e = lis.laden(path, quelle=self.eindruck_pfad_override)
            self.eindruck = e or lis.leerer_eindruck()
            self._apply_eindruck_to_ui()
            self._redraw_marks()
            if e:
                self.status_lbl.configure(text=self._tr("Eindruck geladen"))
        except Exception as exc:  # noqa: BLE001
            self.status_lbl.configure(text=f"{self._tr('Eindruck nicht lesbar')}: {exc}")
        try:
            lp = voc.finde_passende_lyrics(path)
            if lp and not self.lyrics_txt.get("1.0", "end").strip():
                self.lyrics_txt.insert("1.0", self._read_text_file(Path(lp)))
                self.status_lbl.configure(text=f"Lyrics geladen: {Path(lp).name}")
        except Exception as exc:  # noqa: BLE001
            self.status_lbl.configure(text=f"Lyrics nicht lesbar: {exc}")

    @staticmethod
    def _read_text_file(p: Path) -> str:
        try:
            return p.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            return p.read_text(encoding="cp1252")

    def _load_lyrics_dialog(self) -> None:
        path = filedialog.askopenfilename(
            title="Lyrics wählen",
            filetypes=[("Lyrics", "*.lrc *.srt *.txt"), ("Alle Dateien", "*.*")])
        if not path:
            return
        try:
            txt = self._read_text_file(Path(path))
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Lyrics laden fehlgeschlagen", str(exc))
            return
        self.lyrics_txt.delete("1.0", "end")
        self.lyrics_txt.insert("1.0", txt)
        self.status_lbl.configure(text=f"Lyrics geladen: {Path(path).name}")

    # ------------------------------------------------- Lyrics: Sync & Anker
    def _on_lyrics_modified(self, _e=None) -> None:
        t = self.lyrics_txt
        if not t.edit_modified():
            return
        t.edit_modified(False)
        if self._tx_job is not None:
            self.after_cancel(self._tx_job)
        self._tx_job = self.after(400, self._reparse_lyrics)

    def _reparse_lyrics(self) -> None:
        self._tx_job = None
        text = self.lyrics_txt.get("1.0", "end-1c")
        try:
            _ly, lines = ls.build_timeline(text) if text.strip() else (None, [])
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            lines = []
        self._tx_lines = lines
        self._tx_mode = bool(lines)
        self._cur_lyr = -2
        self.lyrics_txt.tag_remove("lyr_cur", "1.0", "end")

    def _group_begin(self) -> None:
        """Mehrere Änderungen = ein Undo-Schritt."""
        t = self.lyrics_txt
        t.edit_separator()
        t.configure(autoseparators=False)

    def _group_end(self) -> None:
        t = self.lyrics_txt
        t.edit_separator()
        t.configure(autoseparators=True)

    def _lyrics_undo(self) -> None:
        try:
            self.lyrics_txt.edit_undo()
        except tk.TclError:
            self.status_lbl.configure(text="Nichts zum Rückgängigmachen")

    def _on_lyrics_ctrl_click(self, e) -> str:
        row = int(self.lyrics_txt.index(f"@{e.x},{e.y}").split(".")[0])
        self._set_anchor_line(row)
        return "break"

    def _anchor_at_cursor(self) -> None:
        row = int(self.lyrics_txt.index("insert").split(".")[0])
        self._set_anchor_line(row)

    def _set_anchor_line(self, row: int) -> bool:
        if self.player is None:
            self.status_lbl.configure(text="Erst eine Audiodatei öffnen")
            return False
        t = self.lyrics_txt
        pos = float(self.player.position)
        offset = ls.lrc_offset_seconds(t.get("1.0", "end-1c"))
        new = ls.set_anchor_in_line(t.get(f"{row}.0", f"{row}.end"), pos + offset)
        if new is None:
            self.status_lbl.configure(
                text="Anker nicht möglich: leere Zeile oder Abschnittsmarke")
            return False
        self._group_begin()
        t.delete(f"{row}.0", f"{row}.end")
        t.insert(f"{row}.0", new)
        self._group_end()
        cs = int(round(pos * 100))
        self.status_lbl.configure(
            text=f"Anker gesetzt: {cs // 6000}:{(cs % 6000) / 100:05.2f}")
        return True

    def _shift_times(self, delta: float) -> None:
        t = self.lyrics_txt
        last = int(t.index("end-1c").split(".")[0])
        self._group_begin()
        for r in range(1, last + 1):
            old = t.get(f"{r}.0", f"{r}.end")
            new = ls.shift_line(old, delta)
            if new != old:
                t.delete(f"{r}.0", f"{r}.end")
                t.insert(f"{r}.0", new)
        self._group_end()
        self.status_lbl.configure(
            text=f"Zeiten um {delta:+.1f} s verschoben".replace(".", ","))

    def _save_lrc(self, path: Path | None = None, interactive: bool = True) -> bool:
        text = self.lyrics_txt.get("1.0", "end-1c")
        if not text.strip():
            if interactive:
                messagebox.showinfo("Als .lrc speichern", "Das Textfeld ist leer.")
            return False
        if path is None:
            if self.file is None:
                messagebox.showinfo("Als .lrc speichern",
                                    "Erst eine Audiodatei öffnen.")
                return False
            path = self.file.with_suffix(".lrc")
        path = Path(path)
        if interactive:
            if not ls.TAG_RE.search(text) and not messagebox.askyesno(
                    "Keine Zeitstempel",
                    "Der Text enthält keine Zeitstempel. Trotzdem als .lrc "
                    "speichern?"):
                return False
            if path.exists() and not messagebox.askyesno(
                    "Datei vorhanden", f"{path.name} existiert bereits. "
                    "Überschreiben?"):
                return False
        try:
            path.write_text(text, encoding="utf-8", newline="\n")
        except OSError as exc:
            messagebox.showerror("Speichern fehlgeschlagen", str(exc))
            return False
        self.status_lbl.configure(text=f"Gespeichert: {path.name}")
        return True

    def _sync_online_dialog(self) -> None:
        if self.file is None:
            messagebox.showinfo("Online synchronisieren",
                                "Erst eine Audiodatei öffnen.")
            return
        artist, title, _ = ls.guess_meta(self.file)
        res = self._ask_artist_title(artist, title)
        if not res:
            return
        dur = self.player.duration if self.player else None
        self.status_lbl.configure(text="Suche bei lrclib.net …")
        threading.Thread(target=self._sync_worker, args=(res[0], res[1], dur),
                         daemon=True).start()

    def _sync_worker(self, artist: str, title: str, dur) -> None:
        try:
            r = ls.lrclib_lookup(artist, title, dur)
            self.events.put(("sync", r, None))
        except Exception as exc:  # noqa: BLE001
            self.events.put(("sync", None, exc))

    def _sync_done(self, res, exc) -> None:
        if exc is not None:
            self.status_lbl.configure(
                text=f"Online-Suche fehlgeschlagen (Netzwerk?): {exc}")
            return
        if not res:
            self.status_lbl.configure(
                text="Keine synchronisierten Lyrics bei lrclib.net gefunden – "
                     "Künstler/Titel prüfen")
            return
        self._apply_synced(res[0])
        self.status_lbl.configure(
            text=ls.length_warning(res[1])
            or "Synchronisierte Lyrics geladen (lrclib.net) – für den "
               "LLM-Bericht neu analysieren")

    def _apply_synced(self, lrc: str) -> None:
        t = self.lyrics_txt
        self._group_begin()         # alter Inhalt bleibt per Rückgängig erreichbar
        t.delete("1.0", "end")
        t.insert("1.0", lrc.replace("\r\n", "\n"))
        self._group_end()

    def _ask_artist_title(self, artist: str, title: str):
        dlg = tk.Toplevel(self)
        dlg.title("Online synchronisieren")
        dlg.configure(bg=PANEL)
        dlg.transient(self)
        dlg.resizable(False, False)
        out: list = []
        fr = ttk.Frame(dlg, padding=16)
        fr.pack(fill="both", expand=True)
        va, vt = tk.StringVar(value=artist), tk.StringVar(value=title)
        ttk.Label(fr, text="Künstler").grid(row=0, column=0, sticky="w")
        ea = ttk.Entry(fr, textvariable=va, width=40)
        ea.grid(row=1, column=0, columnspan=2, pady=(2, 8))
        ttk.Label(fr, text="Titel").grid(row=2, column=0, sticky="w")
        et = ttk.Entry(fr, textvariable=vt, width=40)
        et.grid(row=3, column=0, columnspan=2, pady=(2, 12))

        def ok(_e=None):
            if va.get().strip() and vt.get().strip():
                out.append((va.get().strip(), vt.get().strip()))
                dlg.destroy()
        ttk.Button(fr, text="OK", style="Accent.TButton", command=ok
                   ).grid(row=4, column=0, sticky="e", padx=(0, 6))
        ttk.Button(fr, text="Abbrechen", style="Ghost.TButton",
                   command=dlg.destroy).grid(row=4, column=1, sticky="w")
        dlg.bind("<Return>", ok)
        dlg.bind("<Escape>", lambda e: dlg.destroy())
        dlg.update_idletasks()
        x = self.winfo_rootx() + (self.winfo_width() - dlg.winfo_width()) // 2
        y = self.winfo_rooty() + 120
        dlg.geometry(f"+{max(0, x)}+{y}")
        dlg.grab_set()
        et.focus_set()
        self.wait_window(dlg)
        return out[0] if out else None

    # ------------------------------------------------------ Mein Eindruck
    def _tr(self, text: str) -> str:
        return ii.translate(text, self.impression_language)

    def _change_impression_language(self, _event=None) -> None:
        self.focus_set()
        language = next((key for key, label in ii.LANGUAGES.items()
                         if label == self._language_var.get()), None)
        if language is None or language == self.impression_language:
            return
        self.impression_language = language
        title = self._tr("Mein Eindruck")
        self.nb.tab(2, text=title)
        self._tab_items[2][0].configure(text=title)
        for widget, original in self._impression_labels:
            widget.configure(text=self._tr(original))
        for text, chip in self._tag_chips.items():
            chip.set_label(self._tr(text))
        for flow in self._tag_flows:
            flow.relayout()
        for key, pad in self._moment_chips.items():
            name, symbol, _ = lis.MOMENTE[key]
            pad.set_name(symbol, self._tr(name))
        self._refresh_mark_list()
        try:
            ii.save_language(language)
        except OSError as exc:
            self.status_lbl.configure(
                text=f"{self._tr('Spracheinstellung konnte nicht gespeichert werden')}: {exc}")

    def _build_eindruck(self, tab) -> None:
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(0, weight=1)
        viewport = tk.Frame(tab, bg=BG)
        viewport.grid(row=0, column=0, sticky="nsew", padx=16, pady=(8, 0))
        viewport.columnconfigure(0, weight=1)
        viewport.rowconfigure(0, weight=1)
        impression_canvas = tk.Canvas(viewport, bg=BG, highlightthickness=0, height=1)
        impression_canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(viewport, orient="vertical", command=impression_canvas.yview,
                                  style="Dark.Vertical.TScrollbar")
        scrollbar.grid(row=0, column=1, sticky="ns")
        impression_canvas.configure(yscrollcommand=scrollbar.set)
        content = tk.Frame(impression_canvas, bg=BG, pady=4)
        window = impression_canvas.create_window(0, 0, window=content, anchor="nw")
        impression_canvas.bind("<Configure>", lambda e: impression_canvas.itemconfigure(window, width=e.width))
        content.bind("<Configure>", lambda e: impression_canvas.configure(scrollregion=impression_canvas.bbox("all")))
        self._tag_canvas = impression_canvas
        self._impression_content = content
        self._impression_labels = []
        self._tag_flows = []

        def label(parent, text, **options):
            widget = tk.Label(parent, text=self._tr(text), **options)
            self._impression_labels.append((widget, text))
            return widget

        def head(parent, text, top=0):
            f = tk.Frame(parent, bg=BG)
            f.pack(fill="x", pady=(top, 8))
            label(f, text, bg=BG, fg=MUTED,
                  font=(FONT, 9, "bold")).pack(side="left")
            tk.Frame(f, bg=LINE, height=1).pack(side="left", fill="x",
                                                expand=True, padx=(8, 0))

        top = tk.Frame(content, bg=BG)
        top.pack(fill="x")

        # Mixer: 8 Kanalzüge nebeneinander
        chan = tk.Frame(top, bg=BG, highlightthickness=1,
                        highlightbackground=LINE)
        chan.pack(side="left")
        self._regler_ui = {}
        for i, (key, (titel, lo, hi)) in enumerate(lis.REGLER.items()):
            if i:
                tk.Frame(chan, bg=LINE, width=1).pack(side="left", fill="y",
                                                      pady=10)
            st = tk.Frame(chan, bg=BG, width=84, height=248)
            st.pack(side="left")
            st.pack_propagate(False)
            label(st, titel, bg=BG, fg=FG, font=(FONT, 9, "bold"),
                  wraplength=78, height=2).pack(pady=(12, 4))
            lcd = Lcd(st, "LEVEL", "—", MUTED, size=13, width=3)
            lcd.pack()
            label(st, hi, bg=BG, fg=MUTED, font=(FONT, 7),
                  wraplength=78, height=2).pack(pady=(6, 0))
            fd = Fader(st, "v", value=None, default="unset", length=68,
                       ticks=11, tick_sides=("a", "b"), step=0.05,
                       command=lambda v, k=key: self._on_regler(k, v))
            fd.pack()
            label(st, lo, bg=BG, fg=MUTED, font=(FONT, 7),
                  wraplength=78, height=2).pack()
            x = tk.Label(st, text="×", bg=BG, fg=MUTED, font=(FONT, 11),
                         cursor="hand2")
            x.pack()
            x.bind("<Button-1>", lambda e, k=key: self._reset_regler(k))
            x.bind("<Enter>", lambda e, w=x: w.configure(fg=ACCENT))
            x.bind("<Leave>", lambda e, w=x: w.configure(fg=MUTED))
            self._regler_ui[key] = (fd, lcd.val)
        add_screws(chan)

        # Markierungen rechts neben dem Mixer
        mkf = tk.Frame(top, bg=BG)
        mkf.pack(side="left", fill="both", expand=True, padx=(16, 0))
        head(mkf, "MARKIERUNGEN")
        lf = tk.Frame(mkf, bg=BG)
        lf.pack(fill="both", expand=True)
        self.mark_list = tk.Listbox(
            lf, bg=PANEL, fg=FG, selectbackground=ACCENT,
            selectforeground="#111", relief="flat", highlightthickness=1,
            highlightbackground=LINE, highlightcolor=LINE, activestyle="none",
            exportselection=False, height=5, font=("Segoe UI Symbol", 10))
        self.mark_list.pack(side="left", fill="both", expand=True)
        ttk.Button(lf, text="×", style="Ghost.TButton", width=3,
                   command=self._delete_mark).pack(side="left", padx=(8, 0),
                                                   anchor="n")
        label(mkf, "Klick springt · Entf löscht", bg=BG, fg=MUTED,
              font=(FONT, 8)).pack(anchor="w", pady=(4, 0))
        self.mark_list.bind("<<ListboxSelect>>", self._mark_jump)
        self.mark_list.bind("<Delete>", lambda e: self._delete_mark())
        self.mark_list.bind("<BackSpace>", lambda e: self._delete_mark())

        # Schlagwörter: je Gruppe eine Zeile
        tags = tk.Frame(content, bg=BG, pady=4)
        tags.pack(fill="x", pady=(8, 0))
        head(tags, "SCHLAGWÖRTER")
        self._tag_chips = {}
        for gname, tl in lis.TAG_GRUPPEN.items():
            gr = tk.Frame(tags, bg=BG)
            gr.pack(fill="x", pady=(0, 2))
            label(gr, gname, bg=BG, fg=MUTED, font=(FONT, 9),
                  width=11, anchor="nw").pack(side="left", anchor="n")
            fl = FlowFrame(gr, bg=BG, hgap=5, vgap=3)
            fl.configure(height=22)
            fl.pack(side="left", fill="x", expand=True)
            self._tag_flows.append(fl)
            for t in tl:
                c = Chip(fl, t, command=self._on_tag, height=22, padx=10,
                         label=self._tr(t))
                fl.add(c)
                self._tag_chips[t] = c

        def scroll_tags(event):
            direction = -1 if getattr(event, "num", None) == 4 or getattr(event, "delta", 0) > 0 else 1
            impression_canvas.yview_scroll(direction, "units")
            return "break"

        def bind_tag_scroll(widget):
            for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                widget.bind(sequence, scroll_tags)
            for child in widget.winfo_children():
                bind_tag_scroll(child)

        bind_tag_scroll(tags)

        # Notiz
        nf = tk.Frame(tab, bg=BG)
        nf.grid(row=1, column=0, sticky="ew", padx=16, pady=(2, 6))
        label(nf, "Notiz (optional)", bg=BG, fg=MUTED,
              font=(FONT, 9)).pack(side="left", padx=(0, 12))
        language_bar = tk.Frame(nf, bg=BG)
        language_bar.pack(side="right", padx=(12, 0))
        label(language_bar, "Sprache / Language", bg=BG, fg=MUTED,
              font=(FONT, 9)).pack(side="left", padx=(0, 8))
        self._language_var = tk.StringVar(value=ii.LANGUAGES[self.impression_language])
        self._language_choice = ttk.Combobox(
            language_bar, textvariable=self._language_var,
            values=tuple(ii.LANGUAGES.values()), state="readonly", width=10)
        self._language_choice.pack(side="left")
        self._language_choice.bind("<<ComboboxSelected>>", self._change_impression_language)
        self.notiz_var = tk.StringVar()
        ttk.Entry(nf, textvariable=self.notiz_var).pack(side="left", fill="x",
                                                        expand=True)
        self.notiz_var.trace_add("write", self._on_notiz)

    def _apply_eindruck_to_ui(self) -> None:
        self._eind_loading = True
        try:
            e = self.eindruck
            for key, (sl, val) in self._regler_ui.items():
                v = e["regler"].get(key)
                sl.set(None if v is None else v / 100.0)
                val.configure(text="—" if v is None else f"{int(v)}",
                              fg=MUTED if v is None else MINT)
            tags = set(e.get("tags") or [])
            for t, c in self._tag_chips.items():
                c.set_active(t in tags)
            self.notiz_var.set(e.get("notiz") or "")
            self._refresh_mark_list()
        finally:
            self._eind_loading = False

    def _refresh_mark_list(self) -> None:
        lb = self.mark_list
        lb.delete(0, "end")
        for m in self.eindruck["markierungen"]:
            name, sym, _b = lis.MOMENTE.get(m["art"], (m["art"], "?", ""))
            lb.insert("end", f"{self._mmss(m['zeit_s'])}  ·  {sym} {self._tr(name)}")

    def _eind_dirty(self) -> None:
        if self._eind_loading:
            return
        self._redraw_marks()
        if self._eind_rep_job is not None:
            self.after_cancel(self._eind_rep_job)
        self._eind_rep_job = self.after(500, self._refresh_report_views)
        if self._eind_save_job is not None:
            self.after_cancel(self._eind_save_job)
        self._eind_save_job = self.after(1000, self._eind_save)

    def _eind_save(self) -> None:
        self._eind_save_job = None
        if self.file is None:
            return
        ziel = self.eindruck_pfad_override
        pf = Path(ziel) if ziel else lis.pfad_fuer(self.file)
        if lis.ist_leer(self.eindruck) and not pf.exists():
            return
        try:
            lis.speichern(self.eindruck, self.file, ziel=ziel)
        except OSError as exc:
            self.status_lbl.configure(text=f"{self._tr('Eindruck nicht gespeichert')}: {exc}")

    def _on_regler(self, key: str, v) -> None:
        if v is None:
            self._reset_regler(key)
            return
        val = int(round(float(v) * 100))
        self.eindruck["regler"][key] = val
        self._regler_ui[key][1].configure(text=str(val), fg=MINT)
        self._eind_dirty()

    def _reset_regler(self, key: str) -> None:
        self.eindruck["regler"].pop(key, None)
        sl, val = self._regler_ui[key]
        sl.set(None)
        val.configure(text="—", fg=MUTED)
        self._eind_dirty()

    def _on_tag(self, chip) -> None:
        tags = [t for t in self.eindruck["tags"] if t != chip.text]
        if chip.active:
            tags.append(chip.text)
        self.eindruck["tags"] = tags
        self._eind_dirty()

    def _on_notiz(self, *_a) -> None:
        if self._eind_loading:
            return
        self.eindruck["notiz"] = self.notiz_var.get()
        self._eind_dirty()

    def _add_mark(self, art: str) -> bool:
        chip = self._moment_chips.get(art)
        if self.player is None:
            self.status_lbl.configure(text=self._tr("Erst eine Audiodatei öffnen"))
            return False
        pos = round(float(self.player.position), 2)
        self.eindruck["markierungen"].append({"zeit_s": pos, "art": art})
        self.eindruck["markierungen"].sort(key=lambda m: m["zeit_s"])
        if chip is not None:
            chip.flash()
        name, sym, _b = lis.MOMENTE[art]
        self.status_lbl.configure(text=f"{self._tr('Markiert')}: {sym} {self._tr(name)} "
                                       f"{self._tr('bei')} {self._mmss(pos)}")
        self._refresh_mark_list()
        self._eind_dirty()
        return True

    def _on_key_moment(self, e) -> None:
        if e.char and e.char in "12345678" and not self._typing():
            keys = list(lis.MOMENTE)
            i = int(e.char) - 1
            if i < len(keys):
                self._add_mark(keys[i])

    def _mark_jump(self, _e=None) -> None:
        sel = self.mark_list.curselection()
        if sel and self.player:
            m = self.eindruck["markierungen"][sel[0]]
            self.player.seek(float(m["zeit_s"]))
            self._force_redraw = True

    def _delete_mark(self) -> None:
        sel = self.mark_list.curselection()
        if not sel:
            return
        del self.eindruck["markierungen"][sel[0]]
        self._refresh_mark_list()
        self._eind_dirty()

    def _read_sem_config(self) -> sem.SemanticConfig:
        modus = "fest" if self.seg_var.get().startswith("Fest") else "auto"
        try:
            win = float(self.win_var.get().replace(",", "."))
        except ValueError:
            raise ValueError("Fenster (s): bitte eine Zahl eingeben.")
        if not 2 <= win <= 120:
            raise ValueError("Fenster (s): erlaubt sind 2–120.")
        return sem.SemanticConfig(segment_modus=modus, fenster_s=win)

    def _read_config(self) -> pa.FeatureConfig:
        """Liest die Eingabefelder und prüft sie."""
        def to_int(var, name, lo, hi):
            try:
                v = int(float(var.get()))
            except ValueError:
                raise ValueError(f"{name}: bitte eine Zahl eingeben.")
            if not lo <= v <= hi:
                raise ValueError(f"{name}: erlaubt sind {lo}–{hi}.")
            return v

        sr = to_int(self.sr_var, "Sample-Rate", 8000, 96000)
        mels = to_int(self.mels_var, "Mel-Bänder", 16, 512)
        hop = to_int(self.hop_var, "Hop-Länge", 64, 4096)
        try:
            offset = float(self.offset_var.get() or 0)
            dur = float(self.dur_var.get()) if self.dur_var.get().strip() else None
        except ValueError:
            raise ValueError("Start/Länge: bitte Zahlen in Sekunden eingeben.")
        if offset < 0 or (dur is not None and dur <= 0):
            raise ValueError("Start muss ≥ 0 und Länge > 0 sein.")
        return pa.FeatureConfig(sr=sr, n_mels=mels, hop_length=hop,
                                a_weighting=self.aw_var.get(),
                                offset=offset, max_duration=dur)

    def _run(self) -> None:
        if not self.file or (self.worker and self.worker.is_alive()):
            return
        try:
            cfg = self._read_config()
            scfg = self._read_sem_config()
        except ValueError as exc:
            messagebox.showwarning("Ungültige Einstellung", str(exc))
            return

        # Tk-Widgets nur im Hauptthread lesen
        lyr_text = self.lyrics_txt.get("1.0", "end").strip()
        file = self.file
        self._run_offset = cfg.offset

        self.run_btn.configure(state="disabled", text="Analysiere …")
        for b in self.export_btns + self.report_btns:
            b.configure(state="disabled")
        self.progress["value"] = 0

        def job():
            try:
                feats = pa.extract_features(
                    file, cfg,
                    lambda p, m: self.events.put(("progress", p * 0.45, m)))
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                self.events.put(("error", exc))
                return
            bericht, err = None, None
            try:
                lyrics = voc.parse_lyrics(lyr_text, str(file)) if lyr_text else None
                bericht = sem.build_report(
                    feats, cfg, scfg,
                    lambda p, m: self.events.put(
                        ("progress", 0.45 + p * 0.55, m)),
                    lyrics=lyrics)
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                err = exc
            self.events.put(("done", feats, bericht, err))

        # Rechnen im Hintergrund, damit das Fenster bedienbar bleibt
        self.worker = threading.Thread(target=job, daemon=True)
        self.worker.start()

    def _poll_events(self) -> None:
        """Holt Meldungen des Hintergrund-Threads ab (Tk ist nicht threadsicher)."""
        try:
            while True:
                ev = self.events.get_nowait()
                if ev[0] == "progress":
                    self.progress["value"] = ev[1]
                    self.status_lbl.configure(text=ev[2])
                elif ev[0] == "done":
                    self._show_result(ev[1], ev[2], ev[3])
                elif ev[0] == "error":
                    self._show_error(ev[1])
                elif ev[0] == "audio":
                    self._audio_ready(ev[1], ev[2], ev[3], ev[4])
                elif ev[0] == "sync":
                    self._sync_done(ev[1], ev[2])
                elif ev[0] == "audio_err":
                    self._audio_failed(ev[1], ev[2])
        except queue.Empty:
            pass
        self.after(80, self._poll_events)

    @staticmethod
    def _dig(d, *keys, default="–"):
        for k in keys:
            if not isinstance(d, dict) or k not in d:
                return default
            d = d[k]
        return default if d in (None, "") else d

    def _set_kpi(self, key: str, text: str) -> None:
        self._kpi_full[key] = text
        self.kpi[key].configure(text=text)

    def _fit_kpis(self) -> None:
        full = self._kpi_full.get("form")
        bar_w = self.kpi_bar.winfo_width()
        if full is None or bar_w < 100:
            return
        others = sum(self.kpi[k].winfo_reqwidth() for k in self.kpi
                     if k != "form")
        avail = bar_w - 48 - others - 28 * 5 - 8
        f, text = self._kpi_font, full
        if f.measure(text) > avail:
            while text and f.measure(text + "…") > avail:
                text = text[:-1]
            text = text.rstrip() + "…"
        if self.kpi["form"].cget("text") != text:
            self.kpi["form"].configure(text=text)

    def _fade_label(self, lbl, target: str, step: int = 0, steps: int = 6) -> None:
        lbl.configure(foreground=mix(MUTED, target, step / steps))
        if step < steps:
            self.after(50, lambda: self._fade_label(lbl, target, step + 1, steps))

    def _fill_kpis(self, feats, b) -> None:
        d = self._dig
        self._set_kpi("tempo", f"{feats.tempo_bpm:.0f}")
        if not b:
            for key in ("tonart", "stimmung", "form", "stimme"):
                self._set_kpi(key, "–")
        else:
            self._set_kpi("tonart", str(d(b, "metadaten", "tonart", "name")))
            self._set_kpi("stimmung", str(d(
                b, "metadaten", "emotionale_gesamtwirkung", "stimmung")))
            self._set_kpi("form", str(d(b, "struktur", "formschema")))
            self._set_kpi("stimme", str(d(
                b, "metadaten", "gesang", "stimmlage", "name")))
        self._fit_kpis()
        for key, lbl in self.kpi.items():
            self._fade_label(lbl, ACCENT if key == "tempo" else FG)

    def _flash_bpm(self) -> None:
        lbl = self.kpi["tempo"]
        for dt, t in ((0, 0.55), (70, 0.3), (140, 0.12), (210, 0.0)):
            self.after(dt, lambda t=t: lbl.configure(
                foreground=mix(ACCENT, "#ffffff", t)))

    def _beat_pulse(self, rel: float) -> None:
        bt = self.feats.beat_times
        if len(bt) == 0:
            return
        i = int(np.searchsorted(bt, rel, side="right")) - 1
        if i != self._beat_i:
            self._beat_i = i
            if i >= 0 and rel - float(bt[i]) < 0.2:
                self._flash_bpm()

    def _sync_tabbar(self) -> None:
        cur = self.nb.index(self.nb.select())
        for i, (lb, ul) in enumerate(self._tab_items):
            lb.configure(fg=FG if i == cur else MUTED)
            ul.configure(bg=ACCENT if i == cur else BG)

    def _tab_hover(self, i: int, over: bool) -> None:
        lb, _ul = self._tab_items[i]
        cur = self.nb.index(self.nb.select())
        lb.configure(fg=FG if (over or i == cur) else MUTED)

    def _refresh_json(self) -> None:
        if self.bericht:
            lis.in_bericht(self.bericht, self.eindruck)
            y = self.json_txt.yview()[0]
            self._set_text(self.json_txt, sem.to_json(
                self.bericht, kompakt=self.compact_var.get()))
            self.json_txt.yview_moveto(y)

    @staticmethod
    def _markdown_full(b: dict) -> str:
        return sem.to_markdown(b)

    def _refresh_report_views(self) -> None:
        self._eind_rep_job = None
        if not self.bericht:
            return
        lis.in_bericht(self.bericht, self.eindruck)
        y = self.md_txt.yview()[0]
        self._set_text(self.md_txt, self._markdown_full(self.bericht))
        self.md_txt.yview_moveto(y)
        self._refresh_json()
        self._prepare_follow(self.bericht)

    def _style_axes(self) -> None:
        for a in self.fig.axes:
            title = a.get_title(loc="left")
            a.tick_params(colors=MUTED, labelsize=8)
            for sp in ("top", "right", "left"):
                a.spines[sp].set_visible(False)
            if title:
                a.set_title(title, loc="left", fontsize=9, color="#c9c7c2",
                            pad=18 if a is self.fig.axes[0] else 6)
            else:
                for sp in a.spines.values():
                    sp.set_visible(False)

    def _mark_segments(self, bericht) -> None:
        if not self.fig.axes:
            return
        from matplotlib.patches import Rectangle
        from mpl_toolkits.axes_grid1 import make_axes_locatable
        ax = self.fig.axes[0]
        xl = ax.get_xlim()
        band = make_axes_locatable(ax).append_axes("top", size=0.15, pad=0.04,
                                                   sharex=ax)
        band.set_facecolor(BG)
        band.axis("off")
        band.set_autoscale_on(False)
        band.set_ylim(0, 1)
        for seg in bericht.get("zeitlicher_verlauf", []):
            try:
                t0 = float(seg["zeitspanne"]["start_s"])
                t1 = float(seg["zeitspanne"]["ende_s"])
                label = str(seg["struktur"]["label"])
            except (KeyError, TypeError, ValueError):
                continue
            base = SEG_COLORS.get(label[:1].upper(), MUTED)
            if "'" in label or "\u2032" in label:
                base = mix(base, BG, 0.35)
            band.add_patch(Rectangle((t0, 0), t1 - t0, 1, facecolor=base,
                                     edgecolor=BG, linewidth=1))
            band.text((t0 + t1) / 2, 0.5, label, color="#111111", fontsize=7.5,
                      ha="center", va="center", fontweight="bold",
                      clip_on=True)
            if t0 > 0:
                ax.axvline(t0, color="white", alpha=0.25, linewidth=0.6)
        ax.set_xlim(xl)

    def _set_seek_markers(self, bericht) -> None:
        mk = []
        dur = self.player.duration if self.player else (
            float(self.feats.duration_s) + float(self._run_offset or 0.0))
        if bericht and dur > 0:
            off = float(self._run_offset or 0.0)
            for seg in bericht.get("zeitlicher_verlauf", []):
                try:
                    t0 = float(seg["zeitspanne"]["start_s"]) + off
                    t1 = float(seg["zeitspanne"]["ende_s"]) + off
                    label = str(seg["struktur"]["label"])
                except (KeyError, TypeError, ValueError):
                    continue
                col = SEG_COLORS.get(label[:1].upper(), MUTED)
                if "'" in label:
                    col = mix(col, BG, 0.35)
                mk.append((t0 / dur, t1 / dur, col))
        self.seek_scale.set_markers(mk)

    def _redraw_marks(self) -> None:
        """Markierungen als statische Symbole oben im Mel-Plot (Blitting-Cache
        wird über draw_event neu angelegt)."""
        for a in self._mark_artists:
            try:
                a.remove()
            except Exception:  # noqa: BLE001
                pass
        self._mark_artists = []
        ax = self._mel_ax
        if ax is None or not self.feats or ax not in self.fig.axes:
            return
        dur = float(self.feats.duration_s)
        for m in self.eindruck.get("markierungen", []):
            art = m.get("art")
            if art not in lis.MOMENTE:
                continue
            x = float(m["zeit_s"]) - self._offset
            if not 0.0 <= x <= dur:
                continue
            color = MUTED if art in NEG_MOMENTE else (
                ACCENT if art in ("gaensehaut", "lieblingsstelle", "hoehepunkt")
                else MINT)
            self._mark_artists.append(ax.text(
                x, 0.97, lis.MOMENTE[art][1], transform=ax.get_xaxis_transform(),
                color=color, fontsize=11, ha="center", va="top",
                fontfamily=["Segoe UI Symbol", "DejaVu Sans"],
                path_effects=[pe.withStroke(linewidth=2.5, foreground="black",
                                            alpha=0.8)]))
        self._bg = None
        self.canvas.draw_idle()

    def _show_result(self, feats, bericht, err) -> None:
        self.feats = feats
        self.bericht = bericht
        self.run_btn.configure(state="normal", text="Analysieren")
        for b in self.export_btns:
            b.configure(state="normal")
        for b in self.report_btns:
            b.configure(state="normal" if bericht else "disabled")
        self._fill_kpis(feats, bericht)

        nn = pa.to_model_input(feats, self.layout_var.get())
        lines = [f"Dauer   {feats.duration_s:7.1f} s",
                 f"Beats   {len(feats.beat_times):7d}",
                 "", f"NN-Input (Layout: {self.layout_var.get()})"]
        lines += [f"  {k:<12}{str(v.shape):>18}" for k, v in nn.items()]
        lines += ["", "Das sind die Arrays, die als .npz exportiert werden und "
                  "direkt in ein neuronales Netz (CNN oder Transformer) "
                  "eingespeist werden können."]
        self._set_text(self.nn_txt, "\n".join(lines))

        if bericht:
            lis.in_bericht(bericht, self.eindruck)
            self._set_text(self.md_txt, self._markdown_full(bericht))
            self._refresh_json()
            self.status_lbl.configure(text=f"Fertig – {self.file.name}")
        else:
            self._set_text(self.md_txt, "")
            self._set_text(self.json_txt, "")
            self.status_lbl.configure(text="Bericht fehlgeschlagen")

        pa.draw_features(self.fig, feats, dark=True)
        self.fig.subplots_adjust(left=0.07, right=0.94, top=0.91, bottom=0.11)
        self._style_axes()
        self._mel_ax = self.fig.axes[0]
        if bericht:
            self._mark_segments(bericht)
        self._offset = float(self._run_offset or 0.0)
        self._set_seek_markers(bericht)
        self._setup_playhead()
        self._prepare_follow(bericht)
        self._mark_artists = []
        self._redraw_marks()
        self.canvas.draw_idle()
        if not bericht:
            messagebox.showerror("Bericht fehlgeschlagen",
                                 "Das Hörbild wurde berechnet, der "
                                 f"Textbericht aber nicht:\n{err}")

    def _show_error(self, exc: Exception) -> None:
        self.run_btn.configure(state="normal", text="Analysieren")
        self.progress["value"] = 0
        self.status_lbl.configure(text="Fehler – siehe Meldung")
        hint = ""
        if isinstance(exc, RuntimeError) and "dekodiert" in str(exc):
            hint = ("\n\nTipp: Für manche Formate (z. B. .m4a) wird ffmpeg "
                    "benötigt.")
        messagebox.showerror("Analyse fehlgeschlagen", f"{exc}{hint}")

    # ---------------------------------------------------------------- Player
    def _load_audio(self, path: Path) -> None:
        self._close_player()
        self._audio_gen += 1
        gen = self._audio_gen
        self._set_time_lcd(0.0, 0.0)
        self.seek_scale.set(0)

        def job():
            try:
                import librosa
                y, sr = librosa.load(str(path), sr=None, mono=False)
                y = np.atleast_2d(y).T.astype(np.float32)  # (frames, kanaele)
                self.events.put(("audio", gen, y, int(sr),
                                 self._compute_levels(y, int(sr))))
            except Exception as exc:  # noqa: BLE001
                self.events.put(("audio_err", gen, f"Audio nicht ladbar: {exc}"))

        threading.Thread(target=job, daemon=True).start()

    @staticmethod
    def _compute_levels(y, sr: int):
        """RMS je ~50-ms-Block und Kanal (n, 2) für das VU-Meter."""
        blk = max(1, int(sr * 0.05))
        n = len(y) // blk
        if n == 0:
            return np.zeros((1, 2), np.float32)
        a = y[:n * blk]
        if a.shape[1] == 1:
            a = np.repeat(a, 2, axis=1)
        a = a[:, :2].reshape(n, blk, 2).astype(np.float32)
        return np.sqrt((a ** 2).mean(axis=1))

    def _audio_ready(self, gen: int, y, sr: int, levels=None) -> None:
        if gen != self._audio_gen:
            return
        self._levels = levels
        try:
            self.player = Player(
                y, sr, fake=os.environ.get("HOERBILD_FAKE_AUDIO") == "1")
        except Exception as exc:  # noqa: BLE001
            self.player = None
            self._audio_failed(gen, f"Kein Audiogerät: {exc}")
            return
        self.player.set_volume(float(self.vol_scale.get()))
        self._set_transport(True)
        self._update_time(0.0)
        self._force_redraw = True
        if not (self.worker and self.worker.is_alive()):
            self.status_lbl.configure(text="Audio bereit – Leertaste spielt ab")

    def _audio_failed(self, gen: int, msg: str) -> None:
        if gen != self._audio_gen:
            return
        self._set_transport(False)
        self.status_lbl.configure(text=msg)

    def _set_transport(self, on: bool) -> None:
        st = "normal" if on else "disabled"
        self.play_btn.configure(state=st, text="▶", lit=False)
        self.stop_btn.configure(state=st)
        self.seek_scale.state(["!disabled"] if on else ["disabled"])

    def _close_player(self) -> None:
        p, self.player = self.player, None
        if p is not None:
            p.close()
        self._set_transport(False)

    def _on_close(self) -> None:
        self._audio_gen += 1
        self._close_player()
        self.destroy()

    def _on_volume(self, _v=None) -> None:
        if self.player:
            self.player.set_volume(float(self.vol_scale.get()))

    def _toggle_play(self) -> None:
        if self.player:
            self.player.toggle()
            self._force_redraw = True

    def _stop_play(self) -> None:
        if self.player:
            self.player.stop()
            self._force_redraw = True

    def _typing(self) -> bool:
        try:
            w = self.focus_get()
        except Exception:  # noqa: BLE001
            return False
        return isinstance(w, (tk.Text, tk.Entry, ttk.Entry, ttk.Combobox,
                              tk.Spinbox))

    def _key_space(self, _e=None):
        if self._typing() or isinstance(self.focus_get(), ttk.Button):
            return None
        self._toggle_play()
        return "break"

    def _key_seek(self, delta: float):
        if self._typing():
            return None
        if self.player:
            self.player.seek(self.player.position + delta)
            self._force_redraw = True
        return "break"

    def _seek_cmd(self, f) -> None:
        if not self.player or f is None:
            return
        self.player.seek(float(f) * self.player.duration)
        self._update_time(self.player.position)
        self._force_redraw = True

    def _seek_press(self) -> None:
        self._seeking = True

    def _seek_release(self) -> None:
        self._seeking = False

    @staticmethod
    def _mmss(s: float) -> str:
        s = int(max(0, s))
        return f"{s // 60}:{s % 60:02d}"

    def _set_time_lcd(self, pos: float, dur: float) -> None:
        self.elapsed_lcd.set(self._mmss(pos))
        self.total_lcd.set(self._mmss(dur))

    def _update_time(self, pos: float) -> None:
        d = self.player.duration if self.player else 0.0
        self._set_time_lcd(pos, d)

    def _on_draw(self, _event=None) -> None:
        try:
            self._bg = self.canvas.copy_from_bbox(self.fig.bbox)
        except Exception:  # noqa: BLE001
            self._bg = None
        self._force_redraw = True

    def _setup_playhead(self) -> None:
        self._lines, self._main_axes, self._bg = [], [], None
        if not self.fig.axes:
            return
        ax0 = self.fig.axes[0]
        shared = ax0.get_shared_x_axes()
        self._main_axes = [a for a in self.fig.axes
                           if a is ax0 or shared.joined(ax0, a)][:3]
        for a in self._main_axes:
            xl = a.get_xlim()
            self._lines.append(a.axvline(0, color=ACCENT, linewidth=1.5,
                                         animated=True, visible=False,
                                         path_effects=[pe.withStroke(
                                             linewidth=3.5, foreground="black",
                                             alpha=0.7)]))
            a.set_xlim(xl)
        self._last_key = None
        self._force_redraw = True

    def _update_playhead(self, pos: float) -> None:
        if not self._lines or self._bg is None or not self.feats:
            return
        if not self.canvas.get_tk_widget().winfo_viewable():
            return
        x = pos - self._offset
        vis = 0.0 <= x <= float(self.feats.duration_s)
        key = (round(x, 3), vis)
        if key == self._last_key and not self._force_redraw:
            return
        self._last_key, self._force_redraw = key, False
        try:
            self.canvas.restore_region(self._bg)
            if vis:
                for ln in self._lines:
                    ln.set_xdata([x, x])
                    ln.set_visible(True)
                    ln.axes.draw_artist(ln)
            self.canvas.blit(self.fig.bbox)
        except Exception:  # noqa: BLE001
            self._bg = None

    def _seek_plot(self, xdata: float) -> None:
        if self.player:
            self.player.seek(float(xdata) + self._offset)
            self._force_redraw = True

    def _on_plot_click(self, event) -> None:
        if event.button != 1 or event.xdata is None:
            return
        if event.inaxes not in self._main_axes:
            return
        if str(getattr(self.toolbar, "mode", "")):
            return
        self._seek_plot(event.xdata)

    # --- Mitlaufen: Text und Jetzt-Zeile
    def _prepare_follow(self, bericht) -> None:
        self._segs, self._lyr_lines, self._seg_ranges = [], [], []
        self._cur_seg = self._cur_lyr = -2
        self._lyr_idx = {}
        if not bericht:
            return
        for seg in bericht.get("zeitlicher_verlauf", []):
            try:
                zs = seg["zeitspanne"]
                self._segs.append({
                    "t0": float(zs["start_s"]), "t1": float(zs["ende_s"]),
                    "head": f"### {zs['text']} · Teil",
                    "label": seg["struktur"]["label"],
                    "rolle": seg["struktur"].get("rolle_vermutet", "")})
            except (KeyError, TypeError, ValueError):
                continue
            for d in seg.get("lyrics_details") or []:
                try:
                    t = str(d.get("text", "")).strip()
                    z = float(d["zeit_s"])
                    e = d.get("ende_s")
                    e = float(e) if e is not None else z
                except (KeyError, TypeError, ValueError, AttributeError):
                    continue
                if t:
                    self._lyr_lines.append({"t": z, "e": e, "text": t})
        self._lyr_lines.sort(key=lambda d: d["t"])
        # Segment-Bereiche im LLM-Text einmalig suchen
        starts = []
        pos = "1.0"
        for s in self._segs:
            p = self.md_txt.search(s["head"], pos, stopindex="end")
            if p:
                p = f"{p} linestart"
                pos = f"{p} lineend"
            starts.append(p or None)
        self._seg_ranges = []
        for i, p in enumerate(starts):
            nxt = next((q for q in starts[i + 1:] if q), "end")
            self._seg_ranges.append((p, nxt) if p else None)
        # Lyrics-Zeilen der Reihe nach im Textfeld suchen
        pos = "1.0"
        for i, ln in enumerate(self._lyr_lines):
            p = self.lyrics_txt.search(ln["text"], pos, stopindex="end",
                                       nocase=True)
            if p:
                pos = f"{p}+{len(ln['text'])}c"
                self._lyr_idx[i] = p

    def _tick(self) -> None:
        try:
            self._tick_inner()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
        self.after(40, self._tick)

    def _tick_inner(self) -> None:
        p = self.player
        if p is None:
            return
        pos, playing = p.position, p.is_playing
        sym = "❚❚" if playing else "▶"
        if self.play_btn.cget("text") != sym or self.play_btn.lit != playing:
            self.play_btn.configure(text=sym, lit=playing)
        self._update_time(pos)
        if not self._seeking and p.duration > 0:
            self.seek_scale.set(pos / p.duration)
        if self._segs or self._lyr_lines or self._tx_mode:
            self._update_follow(pos - self._offset)
        self._update_playhead(pos)
        if playing and self.feats is not None:
            self._beat_pulse(pos - self._offset)
        self._update_vu(pos, playing)

    @staticmethod
    def _vu_level(x: float) -> float:
        if x <= 1e-5:
            return 0.0
        return min(1.0, max(0.0, (20 * np.log10(x) + 48.0) / 48.0))

    def _update_vu(self, pos: float, playing: bool) -> None:
        lv = self._levels
        if playing and lv is not None and len(lv):
            i = min(int(pos / 0.05), len(lv) - 1)
            gain = 1.0 if self.vu_ignore_volume else float(self.vol_scale.get())
            self.vu.set(self._vu_level(float(lv[i][0]) * gain),
                        self._vu_level(float(lv[i][1]) * gain))
        else:
            self.vu.set(0.0, 0.0)

    def _update_follow(self, rel: float) -> None:
        si = -1
        for i, s in enumerate(self._segs):
            if s["t0"] <= rel < s["t1"] or (
                    i == len(self._segs) - 1 and s["t0"] <= rel <= s["t1"]):
                si = i
                break
        li = -1
        L = self._follow_lines()
        if self._tx_mode:           # Textfeld-Zeiten sind absolute Songzeiten
            rel = rel + self._offset
        for i, ln in enumerate(L):
            if ln["t"] > rel:
                break
            nxt = L[i + 1]["t"] if i + 1 < len(L) else float("inf")
            if rel < min(nxt, max(ln["e"], ln["t"]) + 4.0):
                li = i
        changed = False
        if si != self._cur_seg:
            self._cur_seg = si
            self._tag_segment(si)
            changed = True
        if li != self._cur_lyr:
            self._cur_lyr = li
            self._tag_lyric(li)
            changed = True
        if changed:
            if si >= 0:
                s = self._segs[si]
                part = f"Teil {s['label']} · {s['rolle']}"
            else:
                part = ""
            line = f"»{L[li]['text']}«" if li >= 0 else "♪ instrumental"
            self._now_texts = (part, line)
            self._render_now()

    def _render_now(self) -> None:
        part, line = self._now_texts
        self.now_part.configure(text=part)
        w = max(40, self.now_line.winfo_width() - 6)
        f = self._font_line
        if f.measure(line) > w:
            while line and f.measure(line + "…") > w:
                line = line[:-1]
            line = line.rstrip() + "…"
        self.now_line.configure(text=line)

    def _tag_segment(self, idx: int) -> None:
        t = self.md_txt
        t.tag_remove("seg_cur", "1.0", "end")
        t.tag_remove("seg_head", "1.0", "end")
        if idx < 0 or idx >= len(self._seg_ranges) or not self._seg_ranges[idx]:
            return
        a, b = self._seg_ranges[idx]
        t.tag_add("seg_cur", a, b)
        t.tag_add("seg_head", a, f"{a} lineend")
        try:
            t.see(f"{b} -1c" if b != "end" else "end -1c")
            t.see(a)
        except tk.TclError:
            pass

    def _follow_lines(self) -> list[dict]:
        return self._tx_lines if self._tx_mode else self._lyr_lines

    def _tag_lyric(self, idx: int) -> None:
        t = self.lyrics_txt
        t.tag_remove("lyr_cur", "1.0", "end")
        L = self._follow_lines()
        if idx < 0 or idx >= len(L):
            return
        row = L[idx].get("row")
        if row:
            t.tag_add("lyr_cur", f"{row}.0", f"{row}.end+1c")
            t.see(f"{row}.0")
            return
        text = L[idx]["text"]
        n = len(text)
        p = self._lyr_idx.get(idx)
        # Nutzer kann editiert haben: Fundstelle prüfen, sonst neu suchen
        if not p or t.get(p, f"{p}+{n}c").casefold() != text.casefold():
            p = t.search(text, "1.0", stopindex="end", nocase=True)
            if p:
                self._lyr_idx[idx] = p
        if not p:
            return
        t.tag_add("lyr_cur", f"{p} linestart", f"{p} lineend+1c")
        t.see(p)

    # ---------------------------------------------------------------- Export
    def _ask_save(self, ext: str, label: str) -> Path | None:
        default = f"{self.file.stem}_hoerbild{ext}" if self.file else ""
        p = filedialog.asksaveasfilename(
            defaultextension=ext, initialfile=default,
            initialdir=str(self.file.parent) if self.file else None,
            filetypes=[(label, f"*{ext}")])
        return Path(p) if p else None

    def _export(self, ext, label, writer) -> None:
        if not self.feats:
            return
        out = self._ask_save(ext, label)
        if not out:
            return
        try:
            writer(out)
            self.status_lbl.configure(text=f"Gespeichert: {out.name}")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Speichern fehlgeschlagen", str(exc))

    def _export_npz(self) -> None:
        self._export(".npz", "NumPy-Archiv", lambda p: pa.save_npz(
            self.feats, pa.to_model_input(self.feats, self.layout_var.get()), p))

    def _export_png(self) -> None:
        self._export(".png", "PNG-Bild", lambda p: self.fig.savefig(
            p, dpi=150, facecolor=BG))

    def _export_json(self) -> None:
        if not self.bericht:
            return
        lis.in_bericht(self.bericht, self.eindruck)
        self._export(".json", "JSON", lambda p: p.write_text(
            sem.to_json(self.bericht, kompakt=self.compact_var.get()),
            encoding="utf-8"))

    def _export_md(self) -> None:
        if not self.bericht:
            return
        lis.in_bericht(self.bericht, self.eindruck)
        self._export(".md", "Markdown", lambda p: p.write_text(
            self._markdown_full(self.bericht), encoding="utf-8"))

    def _export_wav(self) -> None:
        self._export(".wav", "WAV-Audio", lambda p: pa.save_wav(self.feats, p))


def main() -> None:
    try:  # scharfe Darstellung auf HiDPI-Bildschirmen (Windows)
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:  # noqa: BLE001
        pass
    app = HoerbildApp(sys.argv[1] if len(sys.argv) > 1 else None)
    app.mainloop()


if __name__ == "__main__":
    main()
