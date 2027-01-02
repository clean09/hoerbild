"""
pult.py – DJ-Pult-Widgets im dunklen Hörbild-Design (Canvas-basiert):
Fader, Knob, CdjBtn, Lcd, VuMeter, Pad, add_screws.
"""

from __future__ import annotations

import math
import tkinter as tk

from uikit import (BG, LINE, FG, MUTED, ACCENT, mix, round_rect)

MINT = "#7fd1b9"
GOLD = "#e8c170"
CAP_TOP, CAP_BOT = "#44444b", "#24242a"
LCD_BG = "#0a0a0c"


class Fader(tk.Canvas):
    """Fader mit vertiefter Nut, Skala und gerillter Kappe. orient 'h' oder 'v'.
    Wert 0..1 (bei 'v' oben = 1) oder None = nicht bewertet.
    default: False = kein Doppelklick, 'unset' = zurücksetzen, Zahl = Zielwert."""

    def __init__(self, master, orient="h", value=0.0, command=None,
                 default=False, length=None, thickness=None, ticks=11,
                 tick_sides=("b",), bg=BG, press=None, release=None,
                 fill=False, step=0.02):
        self.orient = orient
        h = orient == "h"
        thick = thickness or (44 if h else 46)
        ln = length or (200 if h else 150)
        super().__init__(master, width=ln if h else thick,
                         height=thick if h else ln, bg=bg,
                         highlightthickness=0, bd=0)
        self.cap_t, self.cap_a = 22, (26 if h else 32)
        self._v, self._cmd, self._default = value, command, default
        self._ticks, self._sides = ticks, tick_sides
        self._press_cb, self._release_cb = press, release
        self._fill, self._step = fill, step
        self._markers, self._mk_ver = [], 0
        self._dis, self._key = False, None
        self.bind("<Configure>", lambda e: self._draw(True))
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_motion)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<MouseWheel>", self._on_wheel)
        self.bind("<Double-Button-1>", self._on_dbl)
        self._draw(True)

    # --- API
    def get(self):
        return 0.0 if self._v is None else self._v

    def value(self):
        return self._v

    def set(self, v):
        self._v = None if v is None else min(1.0, max(0.0, float(v)))
        self._draw()

    def user_set(self, v):
        self.set(v)
        if self._cmd:
            self._cmd(self._v)

    def set_markers(self, markers):
        self._markers = list(markers)
        self._mk_ver += 1
        self._draw()

    def state(self, spec):
        for s in spec:
            if s == "disabled":
                self._dis = True
            elif s == "!disabled":
                self._dis = False
        self._draw(True)

    # --- Ereignisse
    def _geom(self):
        W = self.winfo_width() if self.winfo_width() > 1 else int(self.cget("width"))
        H = self.winfo_height() if self.winfo_height() > 1 else int(self.cget("height"))
        horiz = self.orient == "h"
        L, B = (W, H) if horiz else (H, W)
        m = self.cap_t / 2 + 3
        return horiz, L, B, m, max(1.0, L - 2 * m)

    def _val_from(self, e):
        horiz, L, B, m, span = self._geom()
        f = ((e.x if horiz else e.y) - m) / span
        return min(1.0, max(0.0, f if horiz else 1 - f))

    def _on_press(self, e):
        if self._dis:
            return
        if self._press_cb:
            self._press_cb()
        self.user_set(self._val_from(e))

    def _on_motion(self, e):
        if not self._dis:
            self.user_set(self._val_from(e))

    def _on_release(self, _e):
        if self._release_cb and not self._dis:
            self._release_cb()

    def _on_wheel(self, e):
        if self._dis:
            return
        base = self._v if self._v is not None else (
            self._default if isinstance(self._default, float) else 0.5)
        self.user_set(base + (self._step if e.delta > 0 else -self._step))

    def _on_dbl(self, _e):
        if self._dis or self._default is False:
            return
        if self._default == "unset":
            self.set(None)
            if self._cmd:
                self._cmd(None)
        else:
            self.user_set(float(self._default))

    # --- Zeichnen
    def _draw(self, force=False):
        horiz, L, B, m, span = self._geom()
        v = self._v
        shown = 0.5 if v is None else v
        a = m + (shown if horiz else 1 - shown) * span
        key = (round(a), v is None, self._dis, L, B, self._mk_ver)
        if not force and key == self._key:
            return
        self._key = key
        self.delete("all")
        cb = B / 2 + (1 if self._markers else 0)

        def R(a0, b0, a1, b1):
            return (a0, b0, a1, b1) if horiz else (b0, a0, b1, a1)

        # Nut (vertieft, mit 1px Innenkante)
        self.create_rectangle(*R(m - 6, cb - 4, L - m + 6, cb + 4),
                              fill="#050507", outline="#2c2c33")
        self.create_rectangle(*R(m - 5, cb - 3, L - m + 5, cb + 3),
                              fill="#020203", outline="#000000")
        if self._fill and v is not None and not self._dis:
            x0 = m - 4
            self.create_rectangle(*R(x0, cb - 2, max(x0, a), cb + 2),
                                  fill=mix(ACCENT, "#020203", 0.5), outline="")
        # Skala
        n = self._ticks
        for i in range(n):
            ai = m + i / (n - 1) * span
            ln = 7 if i % 5 == 0 else 4
            col = "#5a5a64" if i % 5 == 0 else "#3a3a42"
            for side in self._sides:
                b0, b1 = (0, ln) if side == "a" else (B - ln, B)
                self.create_line(*R(ai, b0, ai, b1), fill=col)
        # Marker (Segmentfarben)
        for f0, f1, col in self._markers:
            a0 = m + f0 * span
            self.create_rectangle(*R(a0, 0, max(m + f1 * span - 1, a0 + 1), 3),
                                  fill=col, outline="")
        # Kappe mit Verlauf, Rillen und Mittellinie
        dim = v is None or self._dis
        x0, y0, x1, y1 = R(a - self.cap_t / 2, cb - self.cap_a / 2,
                           a + self.cap_t / 2, cb + self.cap_a / 2)
        for y in range(int(y0), int(y1) + 1):
            c = mix(CAP_TOP, CAP_BOT, (y - y0) / max(1, y1 - y0))
            self.create_line(x0, y, x1, y, fill=mix(c, BG, 0.55) if dim else c)
        for k in (-9, -6, -3, 3, 6, 9):
            o = a + k
            dark, light = "#101013", ("#303036" if dim else "#55555c")
            if horiz:
                self.create_line(o, y0 + 4, o, y1 - 3, fill=dark)
                self.create_line(o + 1, y0 + 4, o + 1, y1 - 3, fill=light)
            else:
                self.create_line(x0 + 4, o, x1 - 3, o, fill=dark)
                self.create_line(x0 + 4, o + 1, x1 - 3, o + 1, fill=light)
        mc = MUTED if dim else ACCENT
        if horiz:
            self.create_line(a, y0 + 1, a, y1, fill=mc, width=2)
        else:
            self.create_line(x0 + 1, a, x1, a, fill=mc, width=2)
        self.create_rectangle(x0, y0, x1, y1, outline="#0a0a0c")
        self.create_line(x0 + 1, y0 + 1, x1 - 1, y0 + 1,
                         fill="#33333a" if dim else "#62626a")


class Knob(tk.Canvas):
    """Drehknopf, 270° Weg, Wertebogen in ACCENT. Ziehen vertikal, Mausrad,
    Doppelklick = Standardwert."""

    def __init__(self, master, value=0.8, command=None, default=0.8, label="",
                 size=64, bg=BG, step=0.05):
        super().__init__(master, width=size, height=size + 14, bg=bg,
                         highlightthickness=0, bd=0, cursor="sb_v_double_arrow")
        self._size, self._v, self._cmd = size, value, command
        self._default, self._label, self._step = default, label, step
        self._y0 = self._v0 = None
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._motion)
        self.bind("<MouseWheel>", self._wheel)
        self.bind("<Double-Button-1>", lambda e: self.user_set(self._default))
        self._draw()

    def get(self):
        return self._v

    def set(self, v):
        self._v = min(1.0, max(0.0, float(v)))
        self._draw()

    def user_set(self, v):
        self.set(v)
        if self._cmd:
            self._cmd(self._v)

    def _press(self, e):
        self._y0, self._v0 = e.y, self._v

    def _motion(self, e):
        if self._y0 is not None:
            self.user_set(self._v0 + (self._y0 - e.y) / 150.0)

    def _wheel(self, e):
        self.user_set(self._v + (self._step if e.delta > 0 else -self._step))

    def _draw(self):
        self.delete("all")
        s = self._size
        cx = cy = s / 2
        R = s / 2 - 4
        v = self._v
        for i in range(11):
            ang = math.radians(225 - 270 * i / 10)
            x, y = cx + R * math.cos(ang), cy - R * math.sin(ang)
            on = i / 10 <= v + 1e-6
            self.create_oval(x - 1.6, y - 1.6, x + 1.6, y + 1.6,
                             fill=ACCENT if on else "#44444c", outline="")
        ra = R - 6
        box = (cx - ra, cy - ra, cx + ra, cy + ra)
        self.create_arc(*box, start=225, extent=-270, style="arc",
                        outline=LINE, width=3)
        if v > 0.003:
            self.create_arc(*box, start=225, extent=-270 * v, style="arc",
                            outline=ACCENT, width=3)
        rc = ra - 6
        self.create_oval(cx - rc - 1, cy - rc - 1, cx + rc + 1, cy + rc + 1,
                         fill="#0a0a0c", outline="#0a0a0c")
        for i in range(8):
            t = i / 7
            rr = rc * (1 - 0.8 * t)
            off = -2.4 * t
            self.create_oval(cx - rr + off, cy - rr + off, cx + rr + off,
                             cy + rr + off, fill=mix("#2a2a30", "#4a4a52", t),
                             outline="")
        ang = math.radians(225 - 270 * v)
        self.create_line(cx + rc * 0.25 * math.cos(ang), cy - rc * 0.25 * math.sin(ang),
                         cx + rc * 0.95 * math.cos(ang), cy - rc * 0.95 * math.sin(ang),
                         fill=ACCENT, width=3, capstyle="round")
        self.create_text(cx, s + 6, text=self._label, fill=MUTED,
                         font=("Segoe UI", 8, "bold"))


class CdjBtn(tk.Canvas):
    """Runde CDJ-Taste mit Ring-LED und kleiner Beschriftung.
    configure(state=, text=, lit=) und cget('text') wie ein Button."""

    def __init__(self, master, symbol, label, command, ring=ACCENT,
                 always_lit=False, size=52, bg=BG):
        super().__init__(master, width=size + 8, height=size + 18, bg=bg,
                         highlightthickness=0, bd=0, cursor="hand2")
        self._size, self._text, self._label = size, symbol, label
        self._cmd, self._ring, self._always, self._bgc = command, ring, always_lit, bg
        self._lit, self._state, self._over, self._down = False, "normal", False, False
        self.bind("<Enter>", lambda e: self._hov(True))
        self.bind("<Leave>", lambda e: self._hov(False))
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<ButtonRelease-1>", self._release)
        self._draw()

    @property
    def lit(self):
        return self._lit

    def configure(self, cnf=None, **kw):
        redraw = False
        for k, attr in (("state", "_state"), ("text", "_text"), ("lit", "_lit")):
            if k in kw:
                setattr(self, attr, kw.pop(k))
                redraw = True
        if cnf or kw:
            super().configure(cnf, **kw)
        if redraw:
            self._draw()

    config = configure

    def cget(self, key):
        return self._text if key == "text" else super().cget(key)

    def invoke(self):
        if self._state == "normal" and self._cmd:
            self._cmd()

    def _hov(self, v):
        self._over = v
        self._draw()

    def _press(self, _e):
        if self._state == "normal":
            self._down = True
            self._draw()

    def _release(self, e):
        was, self._down = self._down, False
        self._draw()
        w = self._size + 8
        if was and 0 <= e.x <= w and 0 <= e.y <= w:
            self.invoke()

    def _draw(self):
        self.delete("all")
        s = self._size
        cx = cy = (s + 8) / 2
        on = (self._lit or self._always) and self._state == "normal"
        ring = self._ring if on else mix(self._ring, self._bgc, 0.78)
        if on:
            self.create_oval(cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2,
                             outline=mix(self._ring, self._bgc, 0.65), width=2)
        r = s / 2 - 4
        self.create_oval(cx - r, cy - r, cx + r, cy + r, outline=ring, width=3,
                         fill="#0a0a0c")
        ri = r - 5
        base = "#34343a" if (self._over and self._state == "normal") else "#2a2a30"
        if self._down:
            base = "#1c1c21"
        for i in range(6):
            t = i / 5
            rr = ri * (1 - 0.35 * t)
            self.create_oval(cx - rr, cy - rr - 0.5 * t, cx + rr, cy + rr - 0.5 * t,
                             fill=mix(base, mix(base, "#ffffff", 0.12), t),
                             outline="")
        fg = FG if self._state == "normal" else "#4a4a52"
        self.create_text(cx + (1 if self._text == "▶" else 0), cy, text=self._text,
                         fill=fg, font=("Segoe UI Symbol", 13, "bold"))
        self.create_text(cx, s + 11, text=self._label, fill=MUTED,
                         font=("Segoe UI", 7, "bold"))


class Lcd(tk.Frame):
    """Display im LCD-Look: dunkler Kasten, kleines Label, leuchtender Wert."""

    def __init__(self, master, label, text="–", color=ACCENT, size=16,
                 width=None):
        super().__init__(master, bg=LCD_BG, highlightthickness=1,
                         highlightbackground=LINE, highlightcolor=LINE)
        tk.Label(self, text=label, bg=LCD_BG, fg=MUTED,
                 font=("Segoe UI", 7, "bold")).pack(anchor="w", padx=8,
                                                    pady=(4, 0))
        kw = {"width": width} if width else {}
        self.val = tk.Label(self, text=text, bg=LCD_BG, fg=color, anchor="w",
                            font=("Consolas", size, "bold"), **kw)
        self.val.pack(anchor="w", padx=8, pady=(0, 4))

    def set(self, text):
        if self.val.cget("text") != text:
            self.val.configure(text=text)


class VuMeter(tk.Canvas):
    """Zwei senkrechte LED-Ketten (L/R) mit Peak-Hold."""

    def __init__(self, master, segs=12, bg=BG):
        self.segs, self._sw, self._sh, self._gap = segs, 12, 3, 2
        w = 2 * self._sw + 6
        h = segs * (self._sh + self._gap) + 14
        super().__init__(master, width=w + 4, height=h, bg=bg,
                         highlightthickness=0, bd=0)
        self._cols = [MINT if i < 7 else (GOLD if i < 10 else ACCENT)
                      for i in range(segs)]
        self._ids = [[], []]
        for ch in range(2):
            x0 = 2 + ch * (self._sw + 6)
            for i in range(segs):
                y1 = 2 + (segs - i) * (self._sh + self._gap) - self._gap
                self._ids[ch].append(self.create_rectangle(
                    x0, y1 - self._sh, x0 + self._sw, y1,
                    fill=self._dim(i), outline=""))
        for ch, t in enumerate("LR"):
            self.create_text(2 + ch * (self._sw + 6) + self._sw / 2, h - 6,
                             text=t, fill=MUTED, font=("Segoe UI", 7, "bold"))
        self._peak = [0.0, 0.0]
        self._on = [0, 0]
        self._shown = [(-1, -1), (-1, -1)]

    def _dim(self, i):
        return mix(self._cols[i], LCD_BG, 0.86)

    def set(self, l, r):
        for ch, lev in enumerate((l, r)):
            n = int(min(1.0, max(0.0, lev)) * self.segs + 0.5)
            self._peak[ch] = max(float(n), self._peak[ch] - 0.6)
            pk = int(self._peak[ch] + 0.5)
            pk = pk if pk > n else 0
            st = (n, pk)
            if st == self._shown[ch]:
                continue
            self._shown[ch] = st
            self._on[ch] = n + (1 if pk else 0)
            for i, rid in enumerate(self._ids[ch]):
                lit = i < n or (pk and i == pk - 1)
                self.itemconfigure(rid, fill=self._cols[i] if lit else self._dim(i))

    def leds_on(self) -> int:
        return sum(self._on)


class Pad(tk.Canvas):
    """Hot-Cue-Pad: abgerundet, LED-Streifen oben, Nummer, Symbol + Name."""

    def __init__(self, master, number, symbol, name, color, command, bg=BG,
                 width=104, height=38):
        super().__init__(master, width=width, height=height, bg=bg,
                         highlightthickness=0, bd=0, cursor="hand2")
        self._wd, self._ht, self._color, self._cmd = width, height, color, command
        self._num, self._txt = str(number), f"{symbol} {name}"
        self.lit, self._over, self._down = False, False, False
        self.bind("<Enter>", lambda e: self._hov(True))
        self.bind("<Leave>", lambda e: self._hov(False))
        self.bind("<ButtonPress-1>", lambda e: self._set_down(True))
        self.bind("<ButtonRelease-1>", self._release)
        self._draw()

    def set_name(self, symbol, name):
        self._txt = f"{symbol} {name}"
        self._draw()

    def _hov(self, v):
        self._over = v
        self._draw()

    def _set_down(self, v):
        self._down = v
        self._draw()

    def _release(self, e):
        was, self._down = self._down, False
        self._draw()
        if was and 0 <= e.x <= self._wd and 0 <= e.y <= self._ht and self._cmd:
            self._cmd()

    def flash(self):
        self.lit = True
        self._draw()
        self.after(250, self._unflash)

    def _unflash(self):
        self.lit = False
        self._draw()

    def _draw(self):
        self.delete("all")
        w, h = self._wd, self._ht
        if self.lit:
            fill = mix("#1b1b20", self._color, 0.55)
        elif self._down:
            fill = "#141418"
        else:
            fill = "#24242a" if self._over else "#1b1b20"
        round_rect(self, 1, 1, w - 1, h - 1, 8, fill=fill, outline="#33333a")
        led = self._color if (self.lit or self._over) else mix(
            self._color, "#1b1b20", 0.55)
        round_rect(self, 10, 4, w - 10, 7, 1.5, fill=led, outline="")
        self.create_text(9, 15, text=self._num, anchor="w", fill=MUTED,
                         font=("Segoe UI", 7, "bold"))
        self.create_text(w / 2, h - 13, text=self._txt,
                         fill="#111111" if self.lit else FG,
                         font=("Segoe UI Symbol", 8))


def add_screws(frame, bg=BG):
    """Kleine Schraubenpunkte in den Ecken eines Panels."""
    for relx, rely, dx, dy in ((0, 0, 5, 5), (1, 0, -13, 5), (0, 1, 5, -13),
                               (1, 1, -13, -13)):
        c = tk.Canvas(frame, width=8, height=8, bg=bg, highlightthickness=0,
                      bd=0)
        c.create_oval(0, 0, 7, 7, fill="#26262c", outline="#3a3a42")
        c.create_line(2, 5, 5, 2, fill="#0a0a0c")
        c.place(relx=relx, rely=rely, x=dx, y=dy)
