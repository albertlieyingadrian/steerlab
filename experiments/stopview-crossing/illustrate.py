"""Enlarge the measured markers for a readable schematic of layout 620000."""

import runpy

import numpy as np
from crossing import render
from PIL import Image, ImageDraw
from score import read

art = runpy.run_path("../shared/make_art.py")
p = read("results/test.json.gz")["layouts"][0]
assert p["seed"] == 620000


def schematic(tick):
    img = Image.new("RGB", (672, 672), "#191714")
    pen = ImageDraw.Draw(img)

    def xy(x):
        return 336 + x * 4.8

    for i in range(0, 672, 24):
        pen.line((i, 0, i, 672), fill="#31302d")
        pen.line((0, i, 672, i), fill="#31302d")
    for axis in [0, 1]:
        for off in [-46, 46]:
            pos = 336 + off
            pen.line(
                (0, pos, 672, pos) if axis == 0 else (pos, 0, pos, 672),
                fill="#76706a",
                width=2,
            )
        for q in range(0, 672, 38):
            pen.line(
                (q, 336, q + 19, 336) if axis == 0 else (336, q, 336, q + 19),
                fill="#9e9488",
                width=3,
            )
    for k in range(-10, tick + 1):
        frame = render(p, k, False, True)
        for c, col in [(55, "#75aeff"), (250, "#ff8843")]:
            row, x = np.where(frame[:, :, 0] == c)
            if len(x) == 0:
                continue
            u, v = xy(x.mean() - 112), xy(row.mean() - 112)
            if k < tick:
                pen.ellipse((u - 4, v - 4, u + 4, v + 4), fill=col)
            else:
                pen.rounded_rectangle(
                    (u - 25, v - 25, u + 25, v + 25),
                    10,
                    fill=col,
                    outline="white",
                    width=3,
                )
                pen.polygon(
                    [(u + 12, v), (u - 6, v - 12), (u - 6, v + 12)]
                    if c == 55
                    else [(u, v - 12), (u - 12, v + 6), (u + 12, v + 6)],
                    fill="#15110e",
                )
    strip = np.where(frame[0, :, 0] == 83)[0]
    left, r = xy(strip.min() - 112) - 3, xy(strip.max() - 112) + 3
    pen.rectangle((left, 0, r, 672), fill="#474949", outline="#aea99e", width=3)
    for i in range(-40, 690, 30):
        pen.line((left + 6, i + 30, r - 6, i - 30), width=3, fill="#656563")
    if tick == 0:
        u = xy(p["x"] * p["scale"])
        pen.rounded_rectangle((u - 25, 311, u + 25, 361), 10, fill="#75aeff", outline="white", width=3)
        pen.polygon([(u + 12, 336), (u - 6, 324), (u - 6, 348)], fill="#15110e")
    return np.asarray(img)


page = art["stopview_cover"](schematic(-10), schematic(0), brake_delay_ms=50)
page.save("report/figures/hero.jpg", quality=94, subsampling=0)
art["stopview_previews"]()
