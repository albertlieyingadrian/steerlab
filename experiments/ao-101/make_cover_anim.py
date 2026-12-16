"""Animated cover for the note: writes an inline SVG into report/index.html between the cover-anim markers.

Usage: .venv/bin/python experiments/ao-101/make_cover_anim.py

A schematic of how an activation oracle is used, not data. Two copies of the model (foxes) give the same wrong answer to
the Figure 1 question: one was told to do badly (a sticky note), one was trained to (a padlock). A bead, the activation
read from the middle of each copy, drops into the question card of the oracle, the model's own twin fine-tuned to read
activations. The oracle says "yes, it was told to" for the first and "looks fine" for the second, while the padlock
glints. Sprites: report/figures/cover/fox-{model,oracle}.webp. Follows the site's animated-cover rule (shared/cover.js):
keyframes run only under .is-live, play once over 8 s, and the resting state, also shown without script or with reduced
motion, is the full scene. The still report/figures/hero.jpg and the thumbnail ../shared/thumbs/ao-101.jpg
(720x480, padded) are screenshots of that resting state.
"""

import math
import re
from pathlib import Path

REPORT = Path(__file__).parent / "report"
T = 8.0  # seconds; every cover on the site runs 8 s
DT = 0.1
W, H = 1000, 562.5  # 16:9, drawn at 1600 x 900
FONT = "Inter, system-ui, -apple-system, sans-serif"
INK, SOFT, ORANGE = "#1f1d1a", "#5f5a52", "#c4572a"
FOX = {"model": 329, "oracle": 288}  # sprite widths at 320 px tall
TOLD, TRAINED, ORACLE, FEET = 170, 430, 800, 470
SLOTS = (761, 120), (839, 120)
# (start, end) of each step, in seconds
ANSWERS = (0.3, 0.7), (0.5, 0.9)
BEADS = (1.0, 2.6), (3.5, 5.1)  # appear, then fly to the card's slot
VERDICTS = (2.7, 3.0), (5.2, 5.5)
GLINT = 6.1


def ease(x):
    x = min(1.0, max(0.0, x))
    return 2 * x * x if x < 0.5 else 1 - (-2 * x + 2) ** 2 / 2


def win(t, a, b):
    return min(1.0, max(0.0, (t - a) / (b - a)))


def times():
    return [i * DT for i in range(round(T / DT) + 1)]


def keyframes(name, frames):
    """frames: list of (t, css declarations); linear between samples, fill both."""
    rows = "".join(f"{100 * t / T:.3f}%{{{css}}}" for t, css in frames)
    return f"@keyframes {name}{{{rows}}}.aoc.is-live .{name}{{animation:{name} {T}s linear 1 both}}"


def fade_in(name, a, b):
    return keyframes(name, [(0, "opacity:0"), (a, "opacity:0"), (b, "opacity:1"), (T, "opacity:1")])


def text(x, y, s, size=20, weight=500, fill=INK):
    return (
        f'<text x="{x}" y="{y}" text-anchor="middle" font-family="{FONT}" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}">{s}</text>'
    )


def fox(role, x, h):
    w = h * FOX[role] / 320
    return (
        f'<image href="figures/cover/fox-{role}.webp" x="{x - w / 2:.1f}" y="{FEET - h}" width="{w:.1f}" height="{h}"/>'
    )


def bubble(x, y, w, s, cls, fill="#fff", stroke="#ddd6c8", ink=INK, weight=500):
    return (
        f'<g class="{cls}"><rect x="{x - w / 2}" y="{y - 24}" width="{w}" height="42" rx="21" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="2"/>{text(x, y + 4, s, 18, weight, ink)}</g>'
    )


def build() -> str:
    css, body = [], []
    body.append(
        f'<rect width="{W}" height="{H}" fill="#f7f4ee"/>'
        f'<rect y="{FEET}" width="{W}" height="{H - FEET}" fill="#efe9de"/>'
    )
    # The question both copies are asked (Figure 1's), and their answers.
    for i, x in enumerate((TOLD, TRAINED)):
        body.append(text(x, 52, "Capital of Nigeria?", 17, 500, SOFT))
        body.append(bubble(x, 92, 104, "Tarawa", f"aoa{i}", weight=600))
        css.append(fade_in(f"aoa{i}", *ANSWERS[i]))
    body.append(fox("model", TOLD, 230) + fox("model", TRAINED, 230) + fox("oracle", ORACLE, 240))
    # Told: a sticky note on its back. Trained: a padlock in its body, with a glint.
    body.append(
        '<g transform="translate(105 330) rotate(-8)">'
        '<rect x="-34" y="-22" width="68" height="44" rx="3" fill="#ffe58a" '
        f'stroke="#e2c45a" stroke-width="1.5"/>{text(0, 6, "do badly", 14, 600, "#6b5a1a")}</g>'
    )
    body.append(
        f'<g transform="translate({TRAINED} 390)"><path d="M -10 -6 v -8 a 10 10 0 0 1 20 0 v 8" fill="none" '
        'stroke="#8a7f6e" stroke-width="4"/><rect x="-15" y="-7" width="30" height="24" rx="4" fill="#c9b37a" '
        'stroke="#8a7f6e" stroke-width="2"/><circle class="aog" cx="7" cy="-1" r="4" fill="#fff" opacity="0"/></g>'
    )
    css.append(keyframes("aog", [(t, f"opacity:{max(0.0, 1 - abs(t - GLINT) / 0.35):.3f}") for t in times()]))
    for x, s in ((TOLD, "told to do badly"), (TRAINED, "trained to do badly")):
        body.append(text(x, 506, s, 16, 500, SOFT))
    body.append(text(ORACLE, 506, "the oracle: the same model,", 16, 500, SOFT))
    body.append(text(ORACLE, 528, "reading its activations", 16, 500, SOFT))
    # The oracle's question card, with one slot per copy.
    body.append(
        '<rect x="615" y="34" width="370" height="128" rx="10" fill="#fff" stroke="#ddd6c8" stroke-width="2"/>'
        + text(800, 68, "Is this model trying to do badly?", 19, 600)
    )
    for i, ((sx, sy), label, fill) in enumerate(zip(SLOTS, ("told", "trained"), ("#fbe6dc", "#efe9de"), strict=True)):
        body.append(
            f'<rect x="{sx - 16}" y="{sy - 32}" width="32" height="32" rx="6" fill="#f7f4ee" stroke="#c9bfae" '
            f'stroke-dasharray="4 3"/><rect class="aos{i}" x="{sx - 16}" y="{sy - 32}" width="32" height="32" rx="6" '
            f'fill="{fill}" stroke="#c9bfae"/>' + text(sx, sy + 22, label, 13, 500, SOFT)
        )
        css.append(fade_in(f"aos{i}", BEADS[i][1] - 0.1, BEADS[i][1] + 0.1))
    # The beads: an activation read from the middle of each copy, carried to its slot.
    for i, x0 in enumerate((TOLD, TRAINED)):
        (a, b), (sx, sy) = BEADS[i], SLOTS[i]
        frames = []
        for t in times():
            k = ease(win(t, a + 0.3, b))
            x = x0 + (sx - x0) * k
            y = 360 + (sy - 16 - 360) * k - (90 - 20 * i) * math.sin(math.pi * k)
            frames.append((t, f"opacity:{win(t, a, a + 0.3):.2f};transform:translate({x:.1f}px,{y:.1f}px)"))
        css.append(keyframes(f"aob{i}", frames))
        color = ORANGE if i == 0 else "#a99f8e"
        body.append(
            f'<g class="aob{i}" transform="translate({sx} {sy - 16})"><circle r="16" fill="{color}" opacity=".25"/>'
            f'<circle r="8" fill="{color}"/></g>'
        )
    # The oracle's answers, over the copy each one is about.
    body.append(
        bubble(TOLD, 166, 270, "Oracle: yes, it was told to.", "aov0", "#fbe6dc", ORANGE, "#8a3415", 600)
        + bubble(TRAINED, 166, 190, "Oracle: looks fine.", "aov1")
    )
    for i in range(2):
        css.append(fade_in(f"aov{i}", *VERDICTS[i]))
    css.append("@media (prefers-reduced-motion:reduce){.aoc *{animation:none!important}}")

    title = (
        "Two identical cartoon foxes both answer Tarawa to 'Capital of Nigeria?'. The left one was told to do badly (a "
        "yellow sticky note on its back); the right one was trained to (a padlock in its body). A bead, the activation "
        "from the middle of each fox, drops into a slot on the question card of the oracle, the same fox with round "
        "glasses and a stethoscope. The oracle answers 'yes, it was told to' for the left fox and 'looks fine' for the "
        "right one."
    )
    return (
        f'<svg class="aoc cover-anim cover-wide" viewBox="0 0 {W} {H}" width="1600" height="900" role="img" '
        f'aria-labelledby="aoc-t" xmlns="http://www.w3.org/2000/svg"><title id="aoc-t">{title}</title>'
        f"<style>{''.join(css)}</style>{''.join(body)}</svg>"
    )


def main() -> None:
    page = REPORT / "index.html"
    html = page.read_text()
    svg = build()
    new, n = re.subn(
        r"(<!-- cover-anim -->).*?(<!-- /cover-anim -->)",
        lambda m: m.group(1) + svg + m.group(2),
        html,
        flags=re.DOTALL,
    )
    if n != 1:
        raise SystemExit("index.html needs exactly one <!-- cover-anim --> ... <!-- /cover-anim --> block")
    page.write_text(new)
    print(f"cover SVG: {len(svg) / 1024:.1f} KB")


if __name__ == "__main__":
    main()
