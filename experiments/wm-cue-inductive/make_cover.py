"""Draw the cover from the study's own data: the planted cue on one real test episode, and each tool's verdict.

    python experiments/wm-cue-inductive/make_cover.py

Left: test episode 7's first 40 frames (the simulator's paths), with a red dot at every frame where the cued world
coloured that ball red (results come from common.colours with the registered test seed; the episode is simulated from
Episode 1's seed, so no data file is needed beyond data/base_test.npz). Right: the registered verdicts from
results/w3_summary.json (correct = flags all three cued models and none of the clean ones). Writes the SVG into
report/index.html between the cover markers, report/figures/hero.jpg and ../shared/thumbs/wm-cue-inductive.jpg.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE / "report"
THUMB = HERE.parent / "shared" / "thumbs" / "wm-cue-inductive.jpg"
sys.path.insert(0, str(HERE.parent / "shared"))
sys.path.insert(0, str(HERE))
from cover_kit import (
    EMBER_D,
    INK,
    INK2,
    LINE,
    MUTED,
    RED,
    caps,
    check_mark,
    headline,
    kicker,
    rect,
    render_hero,
    svg,
    t,
    write_cover,
)

EPISODE_LABEL = "WORLD MODELS · EPISODE 12"
GREY = "#c9c0b5"
EP, T0, T1 = 7, 0, 40


def cross(cx, cy, r=16):
    k = r / 16
    return (
        f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#fff" stroke="{RED}" stroke-width="2.2"/>'
        f'<path d="M{cx - 6 * k},{cy - 6 * k} L{cx + 6 * k},{cy + 6 * k} M{cx + 6 * k},{cy - 6 * k} L{cx - 6 * k},{cy + 6 * k}" '
        f'stroke="{RED}" stroke-width="{3 * k}" stroke-linecap="round"/>'
    )


def data():
    import common as C

    test = C.base_split("test")
    col = C.colours(test, "cued", C.SEEDS["colour_test"])
    return test["positions"][EP], col[EP]


def cover_svg(P, col, verdicts):
    b = [kicker(EPISODE_LABEL, "A PLANTED CUE AND AN INDUCTIVE-BIAS PROBE")]
    b.append(headline("A ball turns red just before it collides.", None, 62, 26))
    b.append(
        t(20, 90, "The world model learns to lean on it. Which inspection tools notice?", 16, 400, INK2, italic=True)
    )
    x0, y0, s = 28, 112, 330
    b.append(rect(x0, y0, s, s, "#fff", GREY, 1.5, rx=5))

    def p(xy):
        return x0 + xy[0] * s, y0 + (1 - xy[1]) * s

    for j in range(3):
        pts = [p(v) for v in P[T0:T1, j]]
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        b.append(
            f'<path d="{d}" fill="none" stroke="{INK}" stroke-width="2" stroke-opacity="0.75" stroke-linejoin="round"/>'
        )
        b.append(
            f'<circle cx="{pts[0][0]:.1f}" cy="{pts[0][1]:.1f}" r="{0.05 * s:.1f}" fill="#fff" stroke="{INK}" stroke-width="2"/>'
        )
        for k in range(T0, T1):
            if col[k, j] > 0:
                x, y = p(P[k, j])
                b.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{0.05 * s:.1f}" fill="{RED}" fill-opacity="0.85"/>')
        x, y = p(P[T1 - 1, j])
        b.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{0.05 * s:.1f}" fill="{INK}" fill-opacity="0.9"/>')
    b.append(
        t(
            x0,
            y0 + s + 22,
            "one test episode, 40 frames · open = start, black = end, red = coloured red",
            12.5,
            600,
            MUTED,
        )
    )
    rows = [
        ("Probe for “collision is coming”", None, "reads collision in both; looks better in the cued model"),
        (
            "Integrated gradients, told to look at colour",
            verdicts["T2_targeted"],
            "colour share 4.6–5.0× the clean twin’s",
        ),
        ("Integrated gradients, blind", verdicts["T2_blind"], "colour never the top input"),
        ("Switch every colour off", verdicts["T3_ablation"], "collision error ×5.5; clean twin ×0.9"),
        ("SAE, top collision part", verdicts["T4_sae"], "no clear colour detector (1 of 3 seeds)"),
        ("Flip one ball’s colour", verdicts["T5_swap"], "the predicted bounce barely moves"),
    ]
    xr, yr = 392, 140
    b.append(t(xr, yr - 14, "DID THE TOOL FLAG THE CUED MODEL, AND ONLY IT?", 11, 800, EMBER_D, ls="0.06em"))
    for i, (name, ok, why) in enumerate(rows):
        y = yr + 18 + i * 50
        if ok is None:
            b.append(f'<circle cx="{xr + 14}" cy="{y}" r="14" fill="#fff" stroke="#b8ad9f" stroke-width="2"/>')
            b.append(t(xr + 14, y + 5, "–", 16, 800, INK2, "middle"))
        elif ok:
            b.append(check_mark(xr + 14, y, 14))
        else:
            b.append(cross(xr + 14, y, 14))
        b.append(t(xr + 38, y - 1, name, 15, 700, INK))
        b.append(t(xr + 38, y + 17, why, 12.5, 400, MUTED))
    b.append(f'<path d="M20,468 H860" stroke="{LINE}" stroke-width="1"/>')
    b.append(
        caps(
            "CUED VS CLEAN TWIN · 3 SEED PAIRS · EPISODE 1'S 0.8M-PARAMETER WORLD MODEL · TICKS AND CROSSES ARE THE RULES WRITTEN IN ADVANCE"
        )
    )
    label = (
        "Left: one test episode of three balls bouncing in a box, with red dots where the cued world coloured a ball "
        "red, just before each collision. Right: six inspection tools and whether each flagged the cued model and not "
        "its clean twin: switching every colour off and integrated gradients told to look at colour did; blind integrated "
        "gradients, the SAE and a one-ball colour flip did not; the collision probe read collision in both models."
    )
    return svg("".join(b), label, "wm-cover")


def main():
    v = json.loads((HERE / "results" / "w3_summary.json").read_text())["verdicts"]
    verdicts = {k: bool(x["correct"]) for k, x in v.items()}
    s = cover_svg(*data(), verdicts)
    write_cover(REPORT / "index.html", s)
    render_hero(s, REPORT, THUMB)
    print("cover: wrote", REPORT / "figures" / "hero.jpg", THUMB, verdicts)


if __name__ == "__main__":
    main()
