"""Animated cover for the note: writes an inline SVG into report/index.html between the cover-anim markers.

Usage: .venv/bin/python experiments/schelling-swarm-101/make_cover_anim.py

A schematic of the game's setup, not data: identical copies walk along the paths to the same clock without talking (a
Schelling point), two pass an answer card, the owl (the monitor) watches; then the full cover fades in and stays.
Layers (report/figures/): cover/plate.jpg (the chosen cover with the penguins removed), cover/penguin.webp (one penguin,
background keyed out), hero.jpg (the full cover). Follows the site's animated-cover rule (shared/cover.js): keyframes
run
only under .is-live, play once over 8 s, and the resting state, also shown without script or with reduced motion, is
the full cover.
"""

import math
import re
from pathlib import Path

REPORT = Path(__file__).parent / "report"
T = 8.0  # seconds; every cover on the site runs 8 s
DT = 0.1
W, H = 1264, 848
SPRITE_W, SPRITE_H = 323, 300  # penguin.webp
CLOCK = (631, 208)

# Each copy walks a cubic Bezier along a clay road and stops where that penguin stands in the full cover, at its size
# and
# facing, so the closing fade to hero.jpg barely shows. Listed back to front: control points, walk start and end (s),
# height (px), facing left, fades in (starts on screen, beside the owl).
CAST = [
    ([(-90, 440), (60, 455), (170, 478), (280, 503)], 1.6, 4.2, 125, False, False),
    ([(905, 505), (890, 510), (870, 516), (850, 522)], 2.6, 4.0, 130, True, True),
    ([(-90, 440), (120, 462), (300, 505), (410, 543)], 0.9, 3.9, 135, False, False),
    ([(-90, 440), (120, 462), (390, 522), (556, 615)], 0.1, 3.2, 150, False, False),
    ([(880, 515), (820, 540), (750, 582), (710, 615)], 0.6, 3.3, 150, True, True),
    ([(-110, 782), (90, 752), (220, 712), (322, 693)], 0.4, 3.8, 160, False, False),
    ([(-110, 782), (-40, 768), (60, 745), (148, 727)], 2.2, 4.4, 165, False, False),
]
CARD = (4.0, 5.0)  # appears at the left copy's flipper, then is held out to the right one
GLINT = 5.4  # the owl's glass catches the light
FADE = (6.9, 7.6)  # the full cover fades in


def bez(p, u):
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = p
    a, b, c, d = (1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u * u * (1 - u), u**3
    return a * x0 + b * x1 + c * x2 + d * x3, a * y0 + b * y1 + c * y2 + d * y3


def ease(x):
    x = min(1.0, max(0.0, x))
    return 2 * x * x if x < 0.5 else 1 - (-2 * x + 2) ** 2 / 2


def times():
    n = round(T / DT)
    return [i * DT for i in range(n + 1)]


def keyframes(name, frames):
    """frames: list of (t, css declarations); linear between samples, fill both."""
    rows = "".join(f"{100 * t / T:.3f}%{{{css}}}" for t, css in frames)
    return f"@keyframes {name}{{{rows}}}.ssc.is-live .{name}{{animation:{name} {T}s linear 1 both}}"


def build() -> str:
    css, body = [], []
    # Clock hands, drawn from the origin and moved to the clock: paint over the drawn hands first.
    cx, cy = CLOCK
    css.append(
        keyframes("ssh", [(t, f"transform:translate({cx}px,{cy}px) rotate({300 + 20 * t / T:.2f}deg)") for t in (0, T)])
    )
    css.append(
        keyframes("ssm", [(t, f"transform:translate({cx}px,{cy}px) rotate({60 + 240 * t / T:.2f}deg)") for t in (0, T)])
    )
    body.append(
        f'<circle cx="{cx}" cy="{cy}" r="54" fill="rgb(229,225,223)"/>'
        f'<g class="ssh" transform="translate({cx} {cy}) rotate(300)">'
        '<line y2="-30" stroke="rgb(150,140,132)" stroke-width="8" stroke-linecap="round"/></g>'
        f'<g class="ssm" transform="translate({cx} {cy}) rotate(60)">'
        '<line y2="-46" stroke="rgb(150,140,132)" stroke-width="6" stroke-linecap="round"/></g>'
        f'<circle cx="{cx}" cy="{cy}" r="7" fill="rgb(205,195,185)"/>'
    )
    # The copies: position along the path with a waddle (tilt and bob) while walking.
    for i, (path, t0, t1, h, flip, fade_in) in enumerate(CAST):
        frames = []
        for t in times():
            u = (t - t0) / (t1 - t0)
            x, y = bez(path, ease(u))
            walking = 0 < u < 1
            ph = math.sin(t * math.pi * 4.4)
            tilt, bob = (6 * ph, -abs(ph) * 5) if walking else (0.0, 0.0)
            op = min(1.0, max(0.0, (t - t0) / 0.5)) if fade_in else 1.0
            frames.append(
                (
                    t,
                    f"opacity:{op:.2f};transform:translate({x:.1f}px,{y + bob:.1f}px) "
                    f"rotate({tilt:.2f}deg) scale({-1 if flip else 1},1)",
                )
            )
        css.append(keyframes(f"ssp{i}", frames))
        w = h * SPRITE_W / SPRITE_H
        x, y = bez(path, 1.0)
        body.append(
            f'<g class="ssp{i}" transform="translate({x:.1f} {y:.1f}) scale({-1 if flip else 1} 1)">'
            f'<image href="figures/cover/penguin.webp" x="{-w / 2:.1f}" y="{-h}" width="{w:.1f}" height="{h}"/></g>'
        )
    # The answer card: one orange dot, handed from the left copy to the right one.
    frames = []
    for t in times():
        k = ease((t - CARD[0] - 0.3) / (CARD[1] - CARD[0] - 0.3))
        op = 1 if t >= CARD[0] else 0
        frames.append(
            (
                t,
                f"opacity:{op};transform:translate({586 + 46 * k:.1f}px,"
                f"{548 - 14 * math.sin(math.pi * k) - 8 * k:.1f}px) "
                f"rotate({-14 + 14 * k:.1f}deg)",
            )
        )
    css.append(keyframes("ssc-card", frames))
    body.append(
        '<g class="ssc-card" opacity="0"><rect x="-20" y="-14" width="40" height="28" rx="4" fill="#f3ead8" '
        'stroke="#d9cdb6" stroke-width="2"/><circle r="6" fill="#c4572a"/></g>'
    )
    # The glint on the owl's magnifying glass.
    css.append(keyframes("ssg", [(t, f"opacity:{0.75 * max(0.0, 1 - abs(t - GLINT) / 0.45):.3f}") for t in times()]))
    body.append('<ellipse class="ssg" cx="942" cy="512" rx="10" ry="16" fill="#fff" opacity="0"/>')
    # The full cover: shown at rest; while the animation runs it fades in at the end.
    css.append(keyframes("ssf", [(t, f"opacity:{ease((t - FADE[0]) / (FADE[1] - FADE[0])):.3f}") for t in times()]))
    body.append(f'<image class="ssf" href="figures/hero.jpg" width="{W}" height="{H}"/>')
    css.append("@media (prefers-reduced-motion:reduce){.ssc *{animation:none!important}}")

    title = (
        "Clay illustration: identical penguins waddle along curving paths toward a station clock on a post; under it, "
        "two penguins pass a small card with an orange dot, while a green owl with round glasses watches through a "
        "magnifying glass from a bench. In the animation the penguins walk in from the paths, meet under the clock "
        "without talking, and hand over the card as the owl's glass catches the light."
    )
    return (
        f'<svg class="ssc cover-anim cover-wide" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
        f'aria-labelledby="ssc-t" xmlns="http://www.w3.org/2000/svg"><title id="ssc-t">{title}</title>'
        f'<style>{"".join(css)}</style><image href="figures/cover/plate.jpg" width="{W}" height="{H}"/>'
        f"{''.join(body)}</svg>"
    )


def main() -> None:
    page = REPORT / "index.html"
    html = page.read_text()
    new, n = re.subn(
        r"(<!-- cover-anim -->).*?(<!-- /cover-anim -->)", lambda m: m.group(1) + build() + m.group(2), html, flags=re.S
    )
    if n != 1:
        raise SystemExit("index.html needs exactly one <!-- cover-anim --> ... <!-- /cover-anim --> block")
    page.write_text(new)
    print(f"cover SVG: {len(build()) / 1024:.1f} KB")


if __name__ == "__main__":
    main()
