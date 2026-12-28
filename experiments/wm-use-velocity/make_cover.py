"""Draw the cover from the study's own numbers: how far the forecast follows a velocity edit at block 1.

    .venv/bin/python experiments/wm-use-velocity/make_cover.py

Two rulers from 0 (the forecast does not move) to 1 (it moves exactly as the simulator says), one for free-flight
frames and one for bounce frames, with each training's mean steering gain at block 1 (elastic world, 3 seeds) from
results/summary.json, and the forecast-error cost underneath. Writes the SVG into report/index.html between the cover
markers, report/figures/hero.jpg and ../shared/thumbs/wm-use-velocity.jpg.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE / "report"
THUMB = HERE.parent / "shared" / "thumbs" / "wm-use-velocity.jpg"
sys.path.insert(0, str(HERE.parent / "shared"))
from cover_kit import EMBER, EMBER_D, INK, INK2, LINE, MUTED, caps, kicker, rect, render_hero, svg, t, write_cover

EPISODE = 17  # the next free World models episode on steerlab main; re-check right before publishing
GREY, LIGHT = "#9c9389", "#e9b48a"
ARMS = [("control", "plain", GREY), ("probe", "readout-trained", LIGHT), ("ic", "edit-trained", EMBER)]
X0, X1 = 250, 830  # ruler from gain 0 to gain 1


def gx(g):
    return X0 + (X1 - X0) * g


def ball(cx, cy, bounce):
    """A ball with a faded trail; on the bounce ruler it is about to hit a wall."""
    out = ""
    for k, a in enumerate((0.18, 0.35, 0.6)):
        out += f'<circle cx="{cx - 54 + 18 * k}" cy="{cy + 10 - 3 * k}" r="9" fill="{INK}" opacity="{a}"/>'
    out += f'<circle cx="{cx}" cy="{cy}" r="10" fill="{INK}"/>'
    if bounce:
        out += f'<path d="M{cx + 18},{cy - 26} V{cy + 26}" stroke="{INK}" stroke-width="4" stroke-linecap="round"/>'
    return out


def ruler(y, label, sub, gains, bounce):
    b = [ball(150, y + 14, bounce)]
    b.append(t(20, y - 46, label, 17, 800, INK))
    b.append(t(20, y - 27, sub, 12.5, 500, MUTED, italic=True))
    b.append(f'<path d="M{X0},{y} H{X1}" stroke="{LINE}" stroke-width="6" stroke-linecap="round"/>')
    for g, lab in ((0, "0: forecast doesn’t move"), (1, "1: moves as physics says")):
        b.append(f'<path d="M{gx(g)},{y - 10} V{y + 10}" stroke="{INK2}" stroke-width="2"/>')
        b.append(t(gx(g), y + 30, lab, 11.5, 600, MUTED, "start" if g == 0 else "end"))
    for key, name, col in ARMS:
        g = gains[key]
        x = gx(g)
        b.append(f'<circle cx="{x:.1f}" cy="{y}" r="11" fill="{col}" stroke="{INK}" stroke-width="1.2"/>')
        b.append(t(x, y - 20, f"{name} {g:.2f}", 13, 800, INK if key != "ic" else EMBER_D, "middle"))
    return "".join(b)


def cover_svg(s):
    base = s["base"]
    free = {a: base[a]["mean"]["gain_free"][1] for a, _, _ in ARMS}
    coll = {a: base[a]["mean"]["gain_coll"][1] for a, _, _ in ARMS}
    split = s.get("bounce_split_exploratory") or {}
    cost = {a: base[a]["mean"]["onestep_test"] / base["control"]["mean"]["onestep_test"] for a in ("probe", "ic")}
    b = [kicker(f"WORLD MODELS · EPISODE {EPISODE}", "A TINY WORLD MODEL, TRAINED TO USE WHAT IT KNOWS")]
    b.append(t(20, 64, "Edit the velocity inside. Does the forecast follow?", 28, 800, INK))
    b.append(
        t(
            20,
            90,
            "share of the physically correct move the forecast makes after a velocity edit at block 1",
            14,
            400,
            INK2,
            italic=True,
        )
    )
    b.append(ruler(184, "Balls flying freely", "edit training saw this kind of frame", free, False))
    b.append(ruler(318, "A bounce comes next", "no training saw this kind", coll, True))
    if "ic" in split:
        st, ph = split["ic"]["mean_straight"][1], split["ic"]["mean_physics"][1]
        b.append(
            t(gx(coll["ic"]), 362, f"≈ {st:.2f} × straight flight + {ph:.2f} × the bounce", 12, 600, EMBER_D, "middle")
        )
    b.append(rect(20, 392, 840, 54, "#fff", LINE, 1, rx=6))
    b.append(t(36, 416, "The price: forecast error", 14, 800, INK))
    b.append(t(36, 435, "next-frame error against plain training", 11.5, 500, MUTED, italic=True))
    b.append(t(400, 425, f"readout-trained × {cost['probe']:.1f}", 15, 800, INK))
    b.append(t(640, 425, f"edit-trained × {cost['ic']:.1f}", 15, 800, EMBER_D))
    b.append(f'<path d="M20,466 H860" stroke="{LINE}" stroke-width="1"/>')
    b.append(caps("ELASTIC WORLD · 3 SEEDS PER TRAINING · 1,000 FREE-FLIGHT AND 1,000 BOUNCE TEST FRAMES PER MODEL"))
    label = (
        f"Two rulers from 0, the forecast does not move, to 1, it moves exactly as physics says, after a velocity edit at "
        f"block 1. Balls flying freely: plain {free['control']:.2f}, readout-trained {free['probe']:.2f}, edit-trained "
        f"{free['ic']:.2f}. A bounce comes next: plain {coll['control']:.2f}, readout-trained {coll['probe']:.2f}, "
        f"edit-trained {coll['ic']:.2f}. Forecast error against plain training: readout-trained {cost['probe']:.1f} "
        f"times, edit-trained {cost['ic']:.1f} times."
    )
    return svg("".join(b), label, "uv-cover")


if __name__ == "__main__":
    s = json.loads((HERE / "results" / "summary.json").read_text())
    text = cover_svg(s)
    write_cover(REPORT / "index.html", text)
    render_hero(text, REPORT, THUMB)
    print("cover written:", REPORT / "index.html", THUMB)
