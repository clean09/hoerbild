"""
uikit.py – kleine eigene Widgets im dunklen Hörbild-Design:
RoundBtn (runder Knopf), Slider (schlanker Schieberegler), Chip (abgerundetes
Toggle-Label) und FlowFrame (umbrechendes Layout).
"""

from __future__ import annotations

import tkinter as tk
import tkinter.font as tkfont

BG = "#0e0e10"
LINE = "#2a2a30"
FG = "#e8e6e1"
MUTED = "#8a8893"
ACCENT = "#ff6b4a"
ACCENT_HOVER = "#ff866a"
CHIP_BG = "#1d1d22"
CHIP_HOVER = "#2a2a31"


def mix(c1: str, c2: str, t: float) -> str:
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def round_rect(cv: tk.Canvas, x1, y1, x2, y2, r, **kw):
    pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
           x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
    return cv.create_polygon(pts, smooth=True, **kw)


class RoundBtn(tk.Canvas):
    """Runder Knopf. Unterstützt configure(state=…, text=…) und cget('text')."""

    def __init__(self, master, symbol, command, size=40, fill=ACCENT,
                 hover=ACCENT_HOVER, fg="#111111", outline=None, bg=BG,
                 font=("Segoe UI Symbol", 13, "bold")):
        super().__init__(master, width=size, height=size, bg=bg,
                         highlightthickness=0, bd=0, cursor="hand2")
        self._size, self._fill, self._hover = size, fill, hover
        self._fg, self._outline, self._font = fg, outline, font
        self._text, self._cmd = symbol, command
        self._state, self._over, self._down = "normal", False, False
        self.bind("<Enter>", lambda e: self._set_over(True))
        self.bind("<Leave>", lambda e: self._set_over(False))
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<ButtonRelease-1>", self._release)
        self._draw()

    def configure(self, cnf=None, **kw):
        redraw = False
        if "state" in kw:
            self._state = kw.pop("state")
            super().configure(cursor="hand2" if self._state == "normal" else "")
            redraw = True
        if "text" in kw:
            self._text = kw.pop("text")
            redraw = True
        if cnf or kw:
            super().configure(cnf, **kw)
        if redraw:
            self._draw()

    config = configure

    def cget(self, key):
        return self._text if key == "text" else super().cget(key)

    def _set_over(self, v):
        self._over = v
        self._draw()

    def _press(self, _e):
        if self._state == "normal":
            self._down = True
            self._draw()

    def _release(self, e):
        was, self._down = self._down, False
        self._draw()
        if was and self._state == "normal" and 0 <= e.x <= self._size \
                and 0 <= e.y <= self._size and self._cmd:
            self._cmd()

    def _draw(self):
        self.delete("all")
        s = self._size
        if self._state != "normal":
            fill, fg, ol = "#1a1a1f", "#4a4a52", LINE
        else:
            fill = self._hover if self._over else self._fill
            if self._down:
                fill = mix(fill, "#000000", 0.25)
            fg, ol = self._fg, self._outline
            if ol and self._over:
                ol = "#5a5a64"
        self.create_oval(2, 2, s - 2, s - 2, fill=fill, outline=ol or fill,
                         width=1)
        self.create_text(s / 2 + (1 if self._text == "▶" else 0), s / 2,
                         text=self._text, fill=fg, font=self._font)


class Slider(tk.Canvas):
    """Schlanker Slider 0..1 (Trough 4 px, Fortschrittsfüllung und Griff in ACCENT).
    value=None = „nicht gesetzt“ (nur Trough, Griff als Ring)."""

    def __init__(self, master, value=0.0, command=None, interactive=True,
                 fill=ACCENT, bg=BG, width=100):
        super().__init__(master, width=width, height=20, bg=bg,
                         highlightthickness=0, bd=0)
        self._v, self._cmd, self._fill, self._bg = value, command, fill, bg
        self._disabled = False
        self._shown = object()
        self.bind("<Configure>", lambda e: self._draw(True))
        if interactive:
            self.bind("<ButtonPress-1>", self._mouse)
            self.bind("<B1-Motion>", self._mouse)
        self._draw(True)

    def get(self):
        return 0.0 if self._v is None else self._v

    def value(self):
        return self._v

    def set(self, v):
        v = None if v is None else min(1.0, max(0.0, float(v)))
        self._v = v
        self._draw()

    def state(self, spec):
        for s in spec:
            if s == "disabled":
                self._disabled = True
            elif s == "!disabled":
                self._disabled = False
        self._draw(True)

    def _mouse(self, e):
        if self._disabled:
            return
        w = max(1, self.winfo_width())
        self.set(e.x / w)
        if self._cmd:
            self._cmd(self._v)

    def _draw(self, force=False):
        key = (None if self._v is None else round(self._v, 3), self._disabled)
        if not force and key == self._shown:
            return
        self._shown = key
        self.delete("all")
        w, h = max(20, self.winfo_width()), 20
        cy = h // 2
        self.create_rectangle(0, cy - 2, w, cy + 2, fill=LINE, outline=LINE)
        if self._disabled:
            return
        if self._v is None:
            self.create_oval(w / 2 - 5, cy - 5, w / 2 + 5, cy + 5,
                             outline=MUTED, fill=self._bg, width=1)
            return
        x = self._v * w
        hx = min(max(x, 6), w - 6)
        self.create_rectangle(0, cy - 2, x, cy + 2, fill=self._fill,
                              outline=self._fill)
        self.create_oval(hx - 6, cy - 6, hx + 6, cy + 6, fill=self._fill,
                         outline=self._bg, width=2)


class Chip(tk.Canvas):
    """Abgerundetes Toggle-Label."""

    def __init__(self, master, text, command=None, toggle=True, bg=BG,
                 font=("Segoe UI", 9), padx=12, height=26, label=None):
        self._measure_font = tkfont.Font(root=master, family=font[0], size=font[1])
        self._padx = padx
        self._label = text if label is None else label
        w = self._measure_font.measure(self._label) + 2 * padx + 2
        super().__init__(master, width=w, height=height, bg=bg,
                         highlightthickness=0, bd=0, cursor="hand2")
        self.text, self._cmd, self._toggle = text, command, toggle
        self.active, self._over, self._flash = False, False, False
        self._font, self._cw, self._h = font, w, height
        self.bind("<Enter>", lambda e: self._hov(True))
        self.bind("<Leave>", lambda e: self._hov(False))
        self.bind("<ButtonRelease-1>", self._click)
        self._draw()

    def set_label(self, label):
        """Change the displayed label while keeping ``text`` as the data key."""
        self._label = label
        self._cw = self._measure_font.measure(label) + 2 * self._padx + 2
        self.configure(width=self._cw)
        self._draw()

    def set_active(self, v: bool):
        self.active = v
        self._draw()

    def flash(self):
        self._flash = True
        self._draw()
        self.after(180, self._unflash)

    def _unflash(self):
        self._flash = False
        self._draw()

    def _hov(self, v):
        self._over = v
        self._draw()

    def _click(self, e):
        if not (0 <= e.x <= self._cw and 0 <= e.y <= self._h):
            return
        if self._toggle:
            self.active = not self.active
            self._draw()
        if self._cmd:
            self._cmd(self)

    def _draw(self):
        self.delete("all")
        if self.active or self._flash:
            fill, fg = (ACCENT_HOVER if self._over else ACCENT), "#111111"
        else:
            fill, fg = (CHIP_HOVER if self._over else CHIP_BG), FG
        round_rect(self, 1, 1, self._cw - 1, self._h - 1, self._h / 2 - 1,
                   fill=fill, outline=fill)
        self.create_text(self._cw / 2, self._h / 2, text=self._label, fill=fg,
                         font=self._font)


class FlowFrame(tk.Frame):
    """Ordnet Kinder per place() zeilenweise an und bricht um."""

    def __init__(self, master, bg=BG, hgap=6, vgap=6):
        super().__init__(master, bg=bg)
        self._hgap, self._vgap = hgap, vgap
        self.items: list[tk.Widget] = []
        self.bind("<Configure>", lambda e: self.relayout())

    def add(self, w):
        self.items.append(w)

    def relayout(self):
        width = max(60, self.winfo_width())
        x = y = rowh = 0
        for w in self.items:
            ww, wh = w.winfo_reqwidth(), w.winfo_reqheight()
            if x and x + ww > width:
                x, y = 0, y + rowh + self._vgap
                rowh = 0
            w.place(x=x, y=y)
            x += ww + self._hgap
            rowh = max(rowh, wh)
        need = y + rowh
        if int(self.cget("height") or 0) != need:
            self.configure(height=need)
