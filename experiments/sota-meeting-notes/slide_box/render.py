"""Render synthetic app windows with headless Chromium and record the slide box.

Each sample is one HTML page built from random parts: video-call layouts that
share a slide, deck editors and viewers, fullscreen slides, and negatives with
no slide (call grids, documents, spreadsheets, code, web pages, chat,
whiteboards, and calls that share a non-slide window). The main slide carries
id="S"; its getBoundingClientRect() is the label, so labels cost nothing.

The screenshot is letterboxed into a 448x448 square (bars of RGB 123,116,103)
and saved as JPEG. Labels are slide edges as fractions of that square.

    .venv/bin/python render.py --n 8000 --out renders --workers 10
"""

import argparse
import asyncio
import io
import json
import math
import random
from pathlib import Path

from PIL import Image

SIDE = 448
BAR = (123, 116, 103)

# ---------------------------------------------------------------- helpers --

SYL = [
    "ka",
    "lo",
    "mi",
    "ren",
    "tas",
    "vel",
    "dor",
    "pi",
    "nu",
    "sa",
    "tor",
    "bel",
    "qua",
    "zim",
    "fen",
    "ra",
    "lin",
    "mo",
    "dex",
    "vo",
    "ter",
    "an",
    "is",
    "ol",
    "um",
    "gri",
    "bra",
    "sel",
    "nox",
    "pel",
    "cor",
    "dra",
]
FONTS = [
    "Helvetica, Arial, sans-serif",
    "Georgia, serif",
    "Verdana, sans-serif",
    "'Times New Roman', serif",
    "'Trebuchet MS', sans-serif",
    "Avenir, sans-serif",
    "'Courier New', monospace",
    "system-ui, sans-serif",
    "'Gill Sans', sans-serif",
    "Palatino, serif",
    "Futura, sans-serif",
]


def word(r):
    return "".join(r.choice(SYL) for _ in range(r.randint(1, 3)))


def words(r, a, b, cap=True):
    s = " ".join(word(r) for _ in range(r.randint(a, b)))
    return s[:1].upper() + s[1:] if cap else s


def hsl(r, s=(30, 80), lum=(30, 70), h=None):
    h = r.randint(0, 359) if h is None else h
    return f"hsl({h},{r.randint(*s)}%,{r.randint(*lum)}%)"


def box(x, y, w, h, style="", inner="", attrs=""):
    return (
        f'<div {attrs} style="position:absolute;left:{x:.1f}px;top:{y:.1f}px;'
        f'width:{w:.1f}px;height:{h:.1f}px;overflow:hidden;{style}">{inner}</div>'
    )


def fit(aw, ah, aspect):
    """Largest (w, h) with the given aspect inside (aw, ah)."""
    if aw / ah > aspect:
        return ah * aspect, ah
    return aw, aw / aspect


# ----------------------------------------------------------------- slides --


def slide_inner(r, w, h, theme):
    fs = w / r.uniform(28, 45)
    fg, acc = theme["fg"], theme["acc"]
    kind = r.choice(["title", "bullets", "bullets", "chart", "chart", "two", "number", "table", "image"])
    pad = w * r.uniform(0.04, 0.08)
    band = box(0, 0, w, h * 0.16, f"background:{acc}") if theme["band"] else ""
    t_col = "#fff" if theme["band"] else fg
    title = (
        f'<div style="position:absolute;left:{pad}px;top:{h * 0.04}px;right:{pad}px;font-size:{fs * 1.6}px;'
        f'font-weight:700;color:{t_col};white-space:nowrap">{words(r, 2, 5)}</div>'
    )
    body_top = h * 0.22
    bw, bh = w - 2 * pad, h - body_top - h * 0.08
    if kind == "title":
        return (
            f'<div style="position:absolute;left:{pad}px;top:{h * 0.35}px;right:{pad}px;text-align:{r.choice(["left", "center"])}">'
            f'<div style="font-size:{fs * 2.4}px;font-weight:800;color:{fg}">{words(r, 2, 4)}</div>'
            f'<div style="font-size:{fs * 1.1}px;color:{acc};margin-top:{fs}px">{words(r, 3, 7)}</div></div>'
        )
    if kind == "bullets":
        lis = "".join(f'<li style="margin:{fs * 0.5}px 0">{words(r, 3, 9)}</li>' for _ in range(r.randint(3, 6)))
        body = (
            f'<ul style="position:absolute;left:{pad}px;top:{body_top}px;width:{bw}px;margin:0;'
            f'padding-left:{fs * 1.2}px;font-size:{fs}px;color:{fg}">{lis}</ul>'
        )
    elif kind == "chart":
        n = r.randint(3, 9)
        horiz = r.random() < 0.3
        bars = ""
        for i in range(n):
            v = r.uniform(0.15, 1.0)
            c = acc if r.random() < 0.7 else hsl(r)
            if horiz:
                bars += box(0, i * bh / n + 2, bw * 0.8 * v, bh / n * 0.7, f"background:{c}")
            else:
                bars += box(
                    i * bw / n + bw / n * 0.15,
                    bh * (1 - v * 0.9),
                    bw / n * 0.7,
                    bh * v * 0.9,
                    f"background:{c};border-radius:{r.choice([0, 2, 4])}px",
                )
        axis = box(0, bh - 2, bw, 2, f"background:{fg};opacity:.5") if not horiz else ""
        body = box(pad, body_top, bw, bh, "", bars + axis)
    elif kind == "two":
        lis = "".join(f'<p style="margin:{fs * 0.4}px 0">{words(r, 4, 10)}</p>' for _ in range(r.randint(2, 4)))
        img = box(
            bw * 0.55,
            0,
            bw * 0.45,
            bh * 0.85,
            f"background:linear-gradient({r.randint(0, 360)}deg,{hsl(r)},{hsl(r)});border-radius:{r.choice([0, 6, 12])}px",
        )
        body = box(
            pad,
            body_top,
            bw,
            bh,
            f"font-size:{fs * 0.9}px;color:{fg}",
            f'<div style="width:{bw * 0.5}px">{lis}</div>' + img,
        )
    elif kind == "number":
        body = (
            f'<div style="position:absolute;left:{pad}px;top:{body_top + bh * 0.1}px;font-size:{fs * 4}px;font-weight:800;color:{acc}">'
            f"{r.randint(2, 99)}{r.choice(['%', 'x', 'k', ''])}</div>"
            f'<div style="position:absolute;left:{pad}px;top:{body_top + bh * 0.6}px;font-size:{fs}px;color:{fg}">{words(r, 4, 9)}</div>'
        )
    elif kind == "table":
        rows = "".join(
            "<tr>"
            + "".join(
                f'<td style="border-bottom:1px solid {acc};padding:{fs * 0.25}px">{word(r) if j == 0 else r.randint(1, 999)}</td>'
                for j in range(4)
            )
            + "</tr>"
            for _ in range(r.randint(3, 6))
        )
        body = (
            f'<table style="position:absolute;left:{pad}px;top:{body_top}px;width:{bw}px;font-size:{fs * 0.8}px;'
            f'color:{fg};border-collapse:collapse">{rows}</table>'
        )
    else:  # image-like shapes
        shapes = "".join(
            box(
                r.uniform(0, bw * 0.8),
                r.uniform(0, bh * 0.7),
                r.uniform(bw * 0.1, bw * 0.4),
                r.uniform(bh * 0.1, bh * 0.4),
                f"background:{hsl(r)};border-radius:{r.choice(['0', '50%', '8px'])};opacity:{r.uniform(0.5, 1):.2f}",
            )
            for _ in range(r.randint(2, 6))
        )
        body = box(pad, body_top, bw, bh, "", shapes)
    footer = ""
    if r.random() < 0.6:
        footer = (
            f'<div style="position:absolute;right:{pad}px;bottom:{h * 0.03}px;font-size:{fs * 0.6}px;'
            f'color:{fg};opacity:.6">{r.randint(1, 40)}</div>'
        )
    if r.random() < 0.3:
        footer += box(0, h * 0.96, w, h * 0.04, f"background:{acc}")
    return band + title + body + footer


def theme(r):
    h = r.randint(0, 359)
    if r.random() < 0.35:
        bg = r.choice([hsl(r, (10, 50), (5, 20), h), "#111", "#1e1e2e"])
        fg = "#f2f2f2"
    else:
        bg = r.choice(["#fff", "#fafafa", hsl(r, (10, 60), (88, 97), h)])
        fg = r.choice(["#222", "#333", hsl(r, (20, 60), (10, 25), h)])
    if r.random() < 0.15:
        bg = f"linear-gradient({r.randint(0, 360)}deg,{hsl(r, lum=(20, 60))},{hsl(r, lum=(20, 60))})"
        fg = "#fff"
    return {"bg": bg, "fg": fg, "acc": hsl(r, (50, 90), (35, 60)), "font": r.choice(FONTS), "band": r.random() < 0.3}


def slide(r, x, y, w, h, target=False, th=None):
    th = th or theme(r)
    border = r.choice(["", "", "box-shadow:0 2px 12px rgba(0,0,0,.4);", "border:1px solid #888;"])
    attrs = 'id="S"' if target else ""
    return box(x, y, w, h, f"background:{th['bg']};font-family:{th['font']};{border}", slide_inner(r, w, h, th), attrs)


def aspect(r):
    return r.choice([16 / 9, 16 / 9, 16 / 9, 4 / 3, 16 / 10])


# ------------------------------------------------------ negative contents --


def doc(r, w, h):
    fs = r.uniform(11, 17)
    pw = min(w * 0.9, r.uniform(500, 900))
    paras = ""
    for _ in range(30):
        tag = "h2" if r.random() < 0.15 else "p"
        paras += f'<{tag} style="margin:{fs * 0.6}px 0">{words(r, 8, 60)}.</{tag}>'
    page = box(
        (w - pw) / 2,
        r.uniform(10, 40),
        pw,
        h * 2,
        f"background:#fff;padding:{fs * 3}px;box-sizing:border-box;font-size:{fs}px;color:#222;"
        f"font-family:{r.choice(FONTS)};box-shadow:0 0 6px #aaa",
        paras,
    )
    return box(0, 0, w, h, f"background:{r.choice(['#f1f3f4', '#e8e8e8', '#fff', '#2b2b2b'])}", page)


def sheet(r, w, h):
    cw, ch = r.uniform(70, 120), r.uniform(20, 26)
    rows = ""
    for i in range(int(h / ch) + 1):
        cells = ""
        for j in range(int(w / cw) + 1):
            v = (
                chr(65 + j % 26)
                if i == 0
                else (word(r) if j == 0 else (r.randint(0, 9999) if r.random() < 0.7 else ""))
            )
            cells += (
                f'<td style="border:1px solid #ddd;width:{cw}px;height:{ch - 2}px;font-size:12px;padding:0 3px;'
                f'white-space:nowrap;overflow:hidden">{v}</td>'
            )
        rows += "<tr>" + cells + "</tr>"
    bar = box(0, 0, w, 60, f"background:{hsl(r, lum=(90, 97))};border-bottom:1px solid #ccc")
    return box(
        0,
        0,
        w,
        h,
        "background:#fff;font-family:Arial",
        bar + f'<table style="position:absolute;top:60px;border-collapse:collapse">{rows}</table>',
    )


def code(r, w, h):
    dark = r.random() < 0.7
    kw = ["def", "return", "if", "for", "class", "import", "const", "let", "fn"]
    lines = ""
    for i in range(int(h / 18) + 2):
        ind = "&nbsp;" * 4 * r.randint(0, 3)
        c = [hsl(r, (50, 80), (55, 75) if dark else (25, 45)) for _ in range(3)]
        lines += (
            f'<div><span style="opacity:.4">{i + 1:>4} </span>{ind}<span style="color:{c[0]}">{r.choice(kw)}</span> '
            f'{word(r)}(<span style="color:{c[1]}">{word(r)}</span>) <span style="color:{c[2]}">{words(r, 0, 4, False)}</span></div>'
        )
    sw = r.uniform(150, 260)
    side = box(
        0,
        0,
        sw,
        h,
        f"background:{'#252526' if dark else '#f3f3f3'};font-size:12px;color:#999;padding:8px;box-sizing:border-box",
        "<br>".join(word(r) + r.choice([".py", ".ts", ".rs", ".md"]) for _ in range(30)),
    )
    ed = box(
        sw,
        0,
        w - sw,
        h,
        f"background:{'#1e1e1e' if dark else '#fff'};color:{'#ddd' if dark else '#222'};font:13px/18px Menlo,monospace;padding:6px",
        lines,
    )
    return box(0, 0, w, h, "", side + ed)


def web(r, w, h):
    acc = hsl(r)
    nav = box(
        0,
        0,
        w,
        56,
        f"background:{r.choice([acc, '#fff', '#111'])};border-bottom:1px solid #ddd",
        f'<div style="padding:16px;font:bold 20px {r.choice(FONTS)};color:#888">{words(r, 1, 2)}</div>',
    )
    cards = ""
    cols = r.randint(1, 4)
    cw = (w - 40) / cols
    for i in range(cols * 4):
        cx, cy = 20 + (i % cols) * cw, 76 + (i // cols) * 260
        cards += box(
            cx + 8,
            cy,
            cw - 16,
            240,
            "background:#fff;border:1px solid #e3e3e3;border-radius:8px",
            box(0, 0, cw - 16, 120, f"background:linear-gradient({r.randint(0, 360)}deg,{hsl(r)},{hsl(r)})")
            + f'<div style="position:absolute;top:130px;left:10px;right:10px;font-size:14px;color:#333">{words(r, 6, 20)}</div>',
        )
    return box(
        0, 0, w, h, f"background:{r.choice(['#f6f6f6', '#fff', '#eef'])};font-family:{r.choice(FONTS)}", nav + cards
    )


def chat(r, w, h):
    sw = r.uniform(180, 300)
    chans = "".join(f'<div style="padding:4px 12px">#{word(r)}</div>' for _ in range(25))
    msgs = ""
    for _ in range(int(h / 60) + 1):
        msgs += (
            f'<div style="display:flex;margin:10px"><div style="width:36px;height:36px;border-radius:6px;background:{hsl(r)};flex:none"></div>'
            f'<div style="margin-left:8px"><b>{word(r).title()}</b> <span style="color:#999;font-size:11px">{r.randint(1, 12)}:{r.randint(10, 59)}</span>'
            f"<div>{words(r, 3, 25, False)}</div></div></div>"
        )
    return box(
        0,
        0,
        w,
        h,
        "font:14px Helvetica;background:#fff",
        box(0, 0, sw, h, f"background:{hsl(r, (20, 60), (15, 30))};color:#ddd", chans)
        + box(sw, 0, w - sw, h, "", msgs),
    )


def whiteboard(r, w, h):
    notes = "".join(
        box(
            r.uniform(0, w - 150),
            r.uniform(0, h - 150),
            r.uniform(80, 180),
            r.uniform(80, 160),
            f"background:{r.choice(['#fff59d', '#ffcc80', '#a5d6a7', '#90caf9', '#f48fb1'])};padding:8px;box-sizing:border-box;"
            "font:13px 'Comic Sans MS',sans-serif;box-shadow:1px 2px 4px #0003",
            words(r, 2, 8),
        )
        for _ in range(r.randint(5, 25))
    )
    lines = "".join(
        f'<line x1="{r.uniform(0, w)}" y1="{r.uniform(0, h)}" x2="{r.uniform(0, w)}" y2="{r.uniform(0, h)}" stroke="{hsl(r)}" stroke-width="3"/>'
        for _ in range(r.randint(0, 8))
    )
    grid = (
        "background-image:radial-gradient(#ccc 1px,transparent 1px);background-size:20px 20px;"
        if r.random() < 0.5
        else ""
    )
    return box(
        0,
        0,
        w,
        h,
        f"background:#fff;{grid}",
        f'<svg width="{w}" height="{h}" style="position:absolute">{lines}</svg>' + notes,
    )


NEGATIVE_CONTENT = [doc, sheet, code, web, chat, whiteboard]


# ---------------------------------------------------- call participants --


def tile(r, x, y, w, h):
    """A participant tile: initials avatar or an abstract camera view (no faces)."""
    bg = r.choice(["#2a2a2a", "#3c4043", hsl(r, (10, 40), (15, 35))])
    if r.random() < 0.4:
        d = min(w, h) * r.uniform(0.3, 0.5)
        inner = box(
            (w - d) / 2,
            (h - d) / 2,
            d,
            d,
            f"background:{hsl(r)};border-radius:50%;color:#fff;font:bold {d * 0.4}px Helvetica;display:flex;align-items:center;justify-content:center",
            r.choice("ABCDEFGHJKLMNPRSTVW") + r.choice("ABCDEFGHJKLMNPRSTVW"),
        )
    else:
        bg = f"linear-gradient({r.randint(0, 360)}deg,{hsl(r, lum=(30, 70))},{hsl(r, lum=(20, 60))})"
        hw = min(w, h) * r.uniform(0.25, 0.4)
        cx = w / 2 + r.uniform(-w * 0.15, w * 0.15)
        inner = box(
            cx - hw / 2,
            h * 0.25,
            hw,
            hw * 1.2,
            f"background:{hsl(r, (20, 50), (40, 75), h=r.randint(15, 35))};border-radius:50%",
        ) + box(cx - hw, h * 0.25 + hw * 1.1, hw * 2, h, f"background:{hsl(r)};border-radius:40% 40% 0 0")
    name = (
        f'<div style="position:absolute;left:6px;bottom:6px;font:12px Helvetica;color:#fff;background:#0007;'
        f'padding:2px 6px;border-radius:4px">{word(r).title()}</div>'
    )
    return box(x, y, w, h, f"background:{bg};border-radius:{r.choice([0, 4, 8, 12])}px", inner + name)


def grid_tiles(r, x, y, w, h, n, special=None):
    """n tiles in a grid; special(x, y, w, h) fills one random tile."""
    cols = max(1, round(math.sqrt(n * w / h / (16 / 9))))
    rows = math.ceil(n / cols)
    g = 6
    tw, th = (w - g * (cols + 1)) / cols, (h - g * (rows + 1)) / rows
    sp = r.randrange(n) if special else -1
    out = ""
    for i in range(n):
        tx, ty = x + g + (i % cols) * (tw + g), y + g + (i // cols) * (th + g)
        out += special(tx, ty, tw, th) if i == sp else tile(r, tx, ty, tw, th)
    return out


# ---------------------------------------------------------------- layouts --


def call_window(r, W, H, share):
    """Video call. share is None (grid only) or a function(x, y, w, h) -> html."""
    dark = r.random() < 0.8
    bg = r.choice(["#202124", "#1c1c1c", "#141414", "#2d2d30"]) if dark else r.choice(["#f3f3f3", "#e9e9ef"])
    top = r.choice([0, 0, r.uniform(30, 56)])
    bot = r.choice([r.uniform(50, 90), r.uniform(50, 90), 0])
    side = r.uniform(240, min(380, W * 0.3)) if r.random() < 0.35 else 0
    out = ""
    if top:
        out += box(
            0,
            0,
            W,
            top,
            f"background:{'#2b2b2b' if dark else '#fff'};color:#999;font:13px Helvetica;padding:8px;box-sizing:border-box",
            words(r, 1, 3),
        )
    if bot:
        btns = "".join(
            box(
                W / 2 - 160 + i * 60,
                bot * 0.2,
                44,
                44,
                f"background:{r.choice(['#3c4043', '#ea4335', '#5f6368'])};border-radius:50%",
            )
            for i in range(r.randint(3, 6))
        )
        out += box(0, H - bot, W, bot, f"background:{'#202124' if dark else '#fff'}", btns)
    if side:
        msgs = "".join(
            f'<div style="margin:10px"><b>{word(r).title()}</b><div>{words(r, 2, 14, False)}</div></div>'
            for _ in range(15)
        )
        out += box(
            W - side,
            top,
            side,
            H - top - bot,
            f"background:{'#2b2b2b' if dark else '#fff'};color:{'#ddd' if dark else '#222'};font:13px Helvetica",
            msgs,
        )
    ax, ay, aw, ah = 0, top, W - side, H - top - bot
    if share is None:
        return box(0, 0, W, H, f"background:{bg}", out + grid_tiles(r, ax, ay, aw, ah, r.randint(1, 25)))
    strip = r.choice(["none", "top", "right", "bottom", "right"])
    nt = r.randint(1, 6)
    if strip in ("top", "bottom"):
        sh = min(ah * 0.22, r.uniform(90, 160))
        sy = ay if strip == "top" else ay + ah - sh
        tw = sh * 16 / 9
        out += "".join(tile(r, ax + 6 + i * (tw + 6), sy + 3, tw, sh - 6) for i in range(min(nt, int(aw / (tw + 6)))))
        ay, ah = (ay + sh, ah - sh) if strip == "top" else (ay, ah - sh)
    elif strip == "right":
        sw = min(aw * 0.25, r.uniform(160, 300))
        th_ = sw * 9 / 16
        out += "".join(
            tile(r, ax + aw - sw, ay + 6 + i * (th_ + 6), sw - 6, th_) for i in range(min(nt, int(ah / (th_ + 6))))
        )
        aw -= sw
    out += share(ax, ay, aw, ah)
    return box(0, 0, W, H, f"background:{bg}", out)


def share_slide(r, pip=True):
    def f(x, y, w, h):
        sw, sh = fit(w * 0.98, h * 0.98, aspect(r))
        s = r.uniform(0.85, 1.0) if r.random() < 0.8 else r.uniform(0.3, 0.8)
        sw, sh = sw * s, sh * s
        sx = x + (w - sw) / 2 if r.random() < 0.8 else x + r.uniform(0, w - sw)
        sy = y + (h - sh) / 2 if r.random() < 0.8 else y + r.uniform(0, h - sh)
        out = slide(r, sx, sy, sw, sh, target=True)
        if pip and r.random() < 0.3:  # speaker tile overlapping a slide corner
            pw = sw * r.uniform(0.15, 0.28)
            ph = pw * 9 / 16
            px = sx + sw - pw - r.uniform(0, 20) if r.random() < 0.5 else sx + r.uniform(0, 20)
            py = sy + sh - ph - r.uniform(0, 20) if r.random() < 0.5 else sy + r.uniform(0, 20)
            out += tile(r, px, py, pw, ph)
        return out

    return f


def share_nested(r, inner_fn):
    """Share a whole app window (deck app or a negative app) scaled into the stage."""

    def f(x, y, w, h):
        iw, ih = r.choice([(1280, 720), (1440, 900), (1920, 1080), (1366, 768)])
        s = min(w / iw, h / ih) * r.uniform(0.9, 1.0)
        ox, oy = x + (w - iw * s) / 2, y + (h - ih * s) / 2
        return (
            f'<div style="position:absolute;left:{ox:.1f}px;top:{oy:.1f}px;width:{iw}px;height:{ih}px;'
            f'transform:scale({s:.4f});transform-origin:0 0;overflow:hidden">{inner_fn(iw, ih)}</div>'
        )

    return f


def deck_editor(r, W, H):
    th = theme(r)
    acc = hsl(r, (40, 80), (35, 55))
    top = r.uniform(70, 140)
    rail = r.uniform(140, min(260, W * 0.2))
    notes = r.choice([0, r.uniform(60, 140)])
    right = r.choice([0, 0, r.uniform(200, 300)])
    out = box(
        0,
        0,
        W,
        top,
        f"background:{r.choice([acc, '#f3f3f3', '#2b2b2b'])};border-bottom:1px solid #ccc",
        "".join(
            box(10 + i * 70, top * 0.55, 56, 26, "background:#0002;border-radius:4px") for i in range(int(W / 70) - 1)
        ),
    )
    tw = rail - 30
    tht = tw * 9 / 16
    rails = ""
    for i in range(int((H - top) / (tht + 16)) + 1):
        sel = "outline:3px solid " + acc if i == 1 else "border:1px solid #bbb"
        rails += box(
            18, top + 10 + i * (tht + 16), tw, tht, f"background:{th['bg']};{sel}", slide_inner(r, tw, tht, th)
        )
    out += box(0, top, rail, H - top, "background:#e8e8e8") + rails
    cx, cy, cw, ch = rail, top, W - rail - right, H - top - notes
    out += box(cx, cy, cw, ch, f"background:{r.choice(['#dadada', '#ececec', '#525659', '#3b3b3b'])}")
    sw, sh = fit(cw - 60, ch - 60, aspect(r))
    s = r.uniform(0.8, 1.0)
    sw, sh = sw * s, sh * s
    out += slide(r, cx + (cw - sw) / 2, cy + (ch - sh) / 2, sw, sh, target=True, th=th)
    if notes:
        out += box(
            cx,
            H - notes,
            cw,
            notes,
            "background:#fff;border-top:1px solid #ccc;font:13px Helvetica;padding:10px;box-sizing:border-box;color:#555",
            words(r, 5, 20),
        )
    if right:
        out += box(W - right, top, right, H - top, "background:#f7f7f7;border-left:1px solid #ccc")
    return box(0, 0, W, H, "background:#fff", out)


def deck_viewer(r, W, H):
    """Viewer: slide letterboxed on black or a page, maybe with a control bar."""
    bg = r.choice(["#000", "#000", "#111", "#fff", "#333", hsl(r, lum=(10, 30))])
    bar = r.choice([0, 0, r.uniform(36, 60)])
    sw, sh = fit(W, H - bar, aspect(r))
    if r.random() < 0.4:
        s = r.uniform(0.7, 0.95)
        sw, sh = sw * s, sh * s
    out = slide(r, (W - sw) / 2, (H - bar - sh) / 2, sw, sh, target=True)
    if bar:
        out += box(
            0,
            H - bar,
            W,
            bar,
            "background:#222",
            box(W / 2 - 80, bar / 4, 160, bar / 2, "background:#444;border-radius:12px"),
        )
    return box(0, 0, W, H, f"background:{bg}", out)


def fullscreen(r, W, H):
    return slide(r, 0, 0, W, H, target=True)


def web_with_slide(r, W, H):
    """A web page with an embedded slide player."""
    base = web(r, W, H)
    pw = min(W * r.uniform(0.45, 0.8), 1100)
    ph = pw / aspect(r)
    ph = min(ph, H - 100)
    px = max(0, min(W - pw, (W - pw) / 2 + r.uniform(-W * 0.1, W * 0.1)))
    py = r.uniform(70, max(80, H - ph - 20))
    frame = box(px - 8, py - 8, pw + 16, ph + 48, "background:#fff;border:1px solid #ccc")
    return box(0, 0, W, H, "", base + frame + slide(r, px, py, pw, ph, target=True))


def call_tile_slide(r):
    def special(tx, ty, tw, th):
        sw, sh = fit(tw, th, 16 / 9)
        return box(tx, ty, tw, th, "background:#000") + slide(
            r, tx + (tw - sw) / 2, ty + (th - sh) / 2, sw, sh, target=True
        )

    return lambda x, y, w, h: grid_tiles(r, x, y, w, h, r.randint(2, 9), special=special)


def make_page(r):
    W = r.choice([1280, 1366, 1440, 1536, 1600, 1920, 2048, 2560, r.randint(800, 2560)])
    H = r.choice([int(W * 9 / 16), int(W * 10 / 16), int(W * 3 / 4), r.randint(500, 1600)])
    H = max(480, min(1600, H))
    if r.random() < 0.55:  # positives
        kind = r.choices(
            ["call_slide", "call_nested_deck", "call_tile", "deck_editor", "deck_viewer", "fullscreen", "web_slide"],
            [0.32, 0.10, 0.07, 0.17, 0.14, 0.10, 0.10],
        )[0]
        if kind == "call_slide":
            body = call_window(r, W, H, share_slide(r))
        elif kind == "call_nested_deck":
            body = call_window(r, W, H, share_nested(r, lambda w, h: r.choice([deck_editor, deck_viewer])(r, w, h)))
        elif kind == "call_tile":
            body = call_window(r, W, H, call_tile_slide(r))
        else:
            body = {
                "deck_editor": deck_editor,
                "deck_viewer": deck_viewer,
                "fullscreen": fullscreen,
                "web_slide": web_with_slide,
            }[kind](r, W, H)
    else:
        kind = r.choices(
            ["call_grid", "call_share_other", "doc", "sheet", "code", "web", "chat", "whiteboard"],
            [0.22, 0.20, 0.10, 0.10, 0.10, 0.10, 0.09, 0.09],
        )[0]
        if kind == "call_grid":
            body = call_window(r, W, H, None)
        elif kind == "call_share_other":
            body = call_window(r, W, H, share_nested(r, lambda w, h: r.choice(NEGATIVE_CONTENT)(r, w, h)))
        else:
            body = {"doc": doc, "sheet": sheet, "code": code, "web": web, "chat": chat, "whiteboard": whiteboard}[kind](
                r, W, H
            )
    if r.random() < 0.5:  # OS-style title bar above the window content
        tb = r.uniform(24, 32)
        dots = "".join(
            box(10 + i * 20, tb / 2 - 6, 12, 12, f"background:{c};border-radius:50%")
            for i, c in enumerate(["#ff5f57", "#febc2e", "#28c840"])
        )
        body = (
            box(0, 0, W, tb, f"background:{r.choice(['#e3e3e3', '#2d2d2d'])}", dots)
            + f'<div style="position:absolute;left:0;top:{tb}px;width:{W}px;height:{H - tb}px;overflow:hidden">{body}</div>'
        )
    html = f'<!doctype html><html><body style="margin:0;width:{W}px;height:{H}px;overflow:hidden;position:relative">{body}</body></html>'
    return html, W, H, kind


# ------------------------------------------------------------- rendering --


def letterbox(img_bytes):
    im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    w, h = im.size
    s = SIDE / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    out = Image.new("RGB", (SIDE, SIDE), BAR)
    ox, oy = (SIDE - nw) // 2, (SIDE - nh) // 2
    out.paste(im.resize((nw, nh), Image.BICUBIC), (ox, oy))
    return out, (w, h, nw, nh, ox, oy)


def rect_to_edges(rect, W, H, geo):
    """CSS-pixel rect (clipped to the window) -> [l, t, r, b] fractions of the 448 square."""
    _, _, nw, nh, ox, oy = geo
    x0, t = max(0, rect["x"]), max(0, rect["y"])
    rr, b = min(W, rect["x"] + rect["width"]), min(H, rect["y"] + rect["height"])
    return [(ox + x0 / W * nw) / SIDE, (oy + t / H * nh) / SIDE, (ox + rr / W * nw) / SIDE, (oy + b / H * nh) / SIDE]


def window_edges(geo):
    _, _, nw, nh, ox, oy = geo
    return [ox / SIDE, oy / SIDE, (ox + nw) / SIDE, (oy + nh) / SIDE]


RECT_JS = """(()=>{const e=document.getElementById('S');if(!e)return null;
const b=e.getBoundingClientRect();return {x:b.x,y:b.y,width:b.width,height:b.height}})()"""


async def worker(queue, ctxs, outdir, results):
    pages = {k: await c.new_page() for k, c in ctxs.items()}
    while True:
        try:
            idx, seed = queue.get_nowait()
        except asyncio.QueueEmpty:
            return
        r = random.Random(seed)
        html, W, H, kind = make_page(r)
        dsf = r.choices([1, 1.5, 2], [0.6, 0.2, 0.2])[0]
        page = pages[dsf]
        try:
            await page.set_viewport_size({"width": W, "height": H})
            await page.set_content(html, wait_until="load")
            rect = await page.evaluate(RECT_JS)
            shot = await page.screenshot(type="jpeg", quality=92)
        except Exception as e:  # noqa: BLE001
            print("fail", idx, e, flush=True)
            continue
        im, geo = letterbox(shot)
        name = f"{idx:06d}.jpg"
        im.save(outdir / "images" / name, quality=90)
        results.append(
            {
                "file": name,
                "seed": seed,
                "kind": kind,
                "W": W,
                "H": H,
                "dsf": dsf,
                "slide": int(rect is not None),
                "box": rect_to_edges(rect, W, H, geo) if rect else None,
                "window": window_edges(geo),
            }
        )
        if len(results) % 500 == 0:
            print(len(results), "rendered", flush=True)


async def main(args):
    from playwright.async_api import async_playwright

    outdir = Path(args.out)
    (outdir / "images").mkdir(parents=True, exist_ok=True)
    queue = asyncio.Queue()
    for i in range(args.n):
        queue.put_nowait((i, args.seed * 1_000_003 + i))
    results = []
    async with async_playwright() as p:
        browsers = [await p.chromium.launch() for _ in range(max(1, args.workers // 4))]
        tasks = []
        for w in range(args.workers):
            b = browsers[w % len(browsers)]
            ctxs = {d: await b.new_context(device_scale_factor=d) for d in (1, 1.5, 2)}
            tasks.append(worker(queue, ctxs, outdir, results))
        await asyncio.gather(*tasks)
        for b in browsers:
            await b.close()
    results.sort(key=lambda x: x["file"])
    split_r = random.Random(args.seed + 12345)
    for rec in results:
        rec["split"] = "test" if split_r.random() < args.test_frac else "train"
    with open(outdir / "labels.jsonl", "w") as f:  # noqa: ASYNC230
        for rec in results:
            f.write(json.dumps(rec) + "\n")
    pos = sum(x["slide"] for x in results)
    print(f"done: {len(results)} renders, {pos} with a slide, test={sum(x['split'] == 'test' for x in results)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--out", default="renders")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-frac", type=float, default=0.1)
    asyncio.run(main(ap.parse_args()))
