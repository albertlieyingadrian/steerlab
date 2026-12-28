"""Draw the note's figures, cover and thumbnail from results/ (plus one clip and its counterfactual fetched into
data/clips/ from the Modal volume). No model, $0.

    python experiments/vjepa-steer-gate/make_figures.py

Writes report/figures/:
- clip.png      one steering clip: what the model sees, the real next half second, and the turned-by-45-degrees future
- paper.png     layer 16, direction: gap closed in arXiv 2612.18975 (as reported) and here, with 95% intervals
- ratio.png     every main cell: how many times farther than random edits each edit moves the forecast toward its target
- recovery.png  how far the probe reading moved (gap closed) against how far the forecast itself moved toward the real
                counterfactual future (recovery), for every edit with a rendered counterfactual
- axis.png      direction edits: gap closed on the sideways part of the velocity against the part along the line of sight
- hero.jpg      the cover (1600 x 900), also og.jpg (1200 x 630) and ../shared/thumbs/vjepa-steer-gate.jpg (720 x 480)
Prints every plotted number.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
R, DATA = HERE / "results", HERE / "data"
FIG = HERE / "report" / "figures"
THUMB = HERE.parent / "shared" / "thumbs" / "vjepa-steer-gate.jpg"
INK, SOFT, FAINT, RULE = "#1d272a", "#586468", "#8a9497", "#e3e7e8"
ACCENT, LIGHT, GREY = "#c9561c", "#eeb48f", "#9aa3a6"
GROUND = "#f6f3ee"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.labelcolor": SOFT,
        "text.color": INK,
        "axes.edgecolor": FAINT,
        "xtick.color": SOFT,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
PRIMARY = "fc-sal_mask0"  # the readout Amendment 1 made primary (the paper's forecast-trained probe, mask token 0)
LAYERS, SETS = [12, 16, 20, 24], ["obj", "frame"]
SETNAME = {"obj": "object", "frame": "whole frame"}
EDITS = [("spline", "spline"), ("shift", "spline, shift"), ("linear", "linear")]
# arXiv 2612.18975, steering section (layer 16, direction, one-disk clips): gap closed as reported there
PAPER = {"spline": 0.894, "linear": 0.066, "linear, matched size": 0.381}


def load(name):
    return json.loads((R / f"{name}.json").read_text())


def save(fig, name):
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


def fetch_clip(cid):
    p = DATA / "clips" / f"{cid}.npz"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["modal", "volume", "get", "--force", "vjepa-physics", f"/n1/clips/{cid}.npz", str(p)],
            check=True,
            capture_output=True,
            env={**os.environ, "MODAL_PROFILE": "albertlieyingadrian"},
        )
    return np.load(p)["rgb"]


def clip_fig():
    seed = json.loads((DATA / "meta" / "main_steer_seeds.json").read_text())[0]
    meta = {json.loads(x)["id"]: json.loads(x) for x in (DATA / "meta" / "main_motion.jsonl").open()}
    m = meta["m%04d" % seed]["params"]
    real, turned = fetch_clip("m%04d" % seed), fetch_clip("cf%04d_2" % seed)  # cf k=2: turned +45 degrees at frame 9
    fig, axes = plt.subplots(2, 4, figsize=(6.4, 3.4))
    for i, (label, rgb) in enumerate((("real", real), ("turned 45°", turned))):
        for j, f in enumerate((0, 7, 11, 15)):
            ax = axes[i, j]
            ax.imshow(rgb[f])
            ax.set(xticks=[], yticks=[])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(f"frame {f + 1}" + (" (seen)" if f < 8 else " (to predict)"), fontsize=7.5, color=SOFT)
        axes[i, 0].set_ylabel(label, fontsize=8, color=INK)
    fig.tight_layout(pad=0.4)
    save(fig, "clip.png")
    print("clip", "m%04d" % seed, "speed", round(m["speed"], 3), "theta", round(m["theta"], 1))


def paper_fig(E):
    c = {s: E[PRIMARY][f"L16_{s}"] for s in SETS}

    def ours(s, a):
        g = c[s][f"dir_{a}"]["gap_closed"]
        return g[0], g[1:]

    rows = [
        ("Paper: spline", PAPER["spline"], None, LIGHT),
        ("Paper: linear, matched size", PAPER["linear, matched size"], None, LIGHT),
        ("Paper: linear", PAPER["linear"], None, LIGHT),
        ("Ours: spline, object tokens", *ours("obj", "spline"), ACCENT),
        ("Ours: spline, whole frame", *ours("frame", "spline"), ACCENT),
        ("Ours: linear (matched size), object tokens", *ours("obj", "linear"), GREY),
        ("Ours: linear (matched size), whole frame", *ours("frame", "linear"), GREY),
    ]
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    for i, (label, v, ci, color) in enumerate(rows):
        y = len(rows) - 1 - i
        paper = label.startswith("Paper")
        ax.barh(
            y, v, color=color, height=0.62, hatch="///" if paper else None, edgecolor="white" if paper else color, lw=0
        )
        if ci:
            ax.plot(ci, [y, y], color=INK, lw=1.2)
        ax.text(v + 0.015, y, f"{v:.2f} (reported)" if paper else f"{v:.2f}", va="center", fontsize=8, color=INK)
        print("paper fig", label, round(v, 4), ci)
    ax.set(yticks=range(len(rows)), yticklabels=[r[0] for r in rows][::-1], xlim=(0, 1.08))
    ax.set_xlabel("Gap closed at layer 16 (0 = the forecast did not move toward the target; 1 = all the way)")
    save(fig, "paper.png")


def ratio_grid(E, ax, v, title, fontsize=7.5):
    rows = [(L, s) for L in LAYERS for s in SETS]
    for i, (L, s) in enumerate(rows):
        for j, (a, _) in enumerate(EDITS):
            x = E[PRIMARY][f"L{L}_{s}"][f"{v}_{a}"]
            r = x["ratio_to_random"]
            fill = ACCENT if x["beats_random_3x"] else (LIGHT if x["beats_random_2x"] else "white")
            ax.add_patch(plt.Rectangle((j, len(rows) - 1 - i), 0.96, 0.92, color=fill, ec=RULE, lw=0.6))
            ax.text(
                j + 0.48,
                len(rows) - 1 - i + 0.46,
                f"{r:.2f}×",
                ha="center",
                va="center",
                fontsize=fontsize,
                color="white" if x["beats_random_3x"] else INK,
            )
            flag = "3x" if x["beats_random_3x"] else ("2x" if x["beats_random_2x"] else "")
            print("ratio", v, L, s, a, round(r, 3), flag)
    ax.set(xlim=(0, 3), ylim=(0, len(rows)), xticks=[0.48, 1.48, 2.48], yticks=[i + 0.46 for i in range(len(rows))])
    ax.set_xticklabels([e[1] for e in EDITS])
    ax.set_yticklabels([f"layer {L}, {SETNAME[s]}" for L, s in rows][::-1])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.xaxis.tick_top()
    if title:
        ax.set_title(title, fontsize=9, color=INK, pad=18)


def ratio_fig(E):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.8))
    ratio_grid(E, axes[0], "dir", "Direction edits")
    ratio_grid(E, axes[1], "spd", "Speed edits")
    axes[1].set_yticklabels([])
    fig.tight_layout(w_pad=1.0)
    save(fig, "ratio.png")


def recovery_fig(E):
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    looks = {"spline": ("o", ACCENT, "spline"), "shift": ("o", LIGHT, "spline, shift"), "linear": ("s", GREY, "linear")}
    for a, (mk, color, label) in looks.items():
        xs, ys = [], []
        for L in LAYERS:
            for s in SETS:
                for v in ("dir", "spd"):
                    x = E[PRIMARY][f"L{L}_{s}"][f"{v}_{a}"]
                    xs.append(x["gap_closed"][0])
                    ys.append(x["recovery"][0])
        ax.scatter(xs, ys, marker=mk, s=22, color=color, label=label, zorder=3)
        print("recovery", a, "max", round(max(ys), 4), "min", round(min(ys), 4), "gap max", round(max(xs), 3))
    ax.axhline(0, color=FAINT, lw=0.8, zorder=1)
    ax.set(xlim=(-0.05, 0.8), ylim=(-0.01, 0.06))
    ax.set_xlabel("Probe reading: gap closed toward the target")
    ax.set_ylabel("Forecast itself: recovery\n(1 = moved as far as the real future)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    save(fig, "recovery.png")


def axis_fig(E):
    cells = [
        (L, s, a)
        for L in LAYERS
        for s in SETS
        for a in ("spline", "shift", "linear")
        if E[PRIMARY][f"L{L}_{s}"][f"dir_{a}"]["beats_random_2x"]
    ]
    fig, ax = plt.subplots(figsize=(5.8, 2.8))
    for i, (L, s, a) in enumerate(cells):
        x = E[PRIMARY][f"L{L}_{s}"][f"dir_{a}"]
        y = len(cells) - 1 - i
        ax.plot([x["gap_closed_vy"], x["gap_closed_vx"]], [y, y], color=RULE, lw=3, zorder=1)
        ax.plot(x["gap_closed_vx"], y, "o", color=ACCENT, ms=6, zorder=2, label="sideways" if i == 0 else None)
        ax.plot(
            x["gap_closed_vy"],
            y,
            "o",
            color=INK,
            ms=6,
            mfc="white",
            zorder=2,
            label="along the line of sight" if i == 0 else None,
        )
        print("axis", L, s, a, "vx", round(x["gap_closed_vx"], 3), "vy", round(x["gap_closed_vy"], 3))
    ax.set(
        yticks=range(len(cells)),
        xlim=(0, 0.75),
        yticklabels=[f"layer {L}, {SETNAME[s]}, {dict(EDITS)[a]}" for L, s, a in cells][::-1],
    )
    ax.set_xlabel("Gap closed on one part of the velocity")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    save(fig, "axis.png")


def cover(E):
    fig = plt.figure(figsize=(16, 9), facecolor=GROUND)
    for k, (v, title) in enumerate((("dir", "direction"), ("spd", "speed"))):
        ax = fig.add_axes([0.2 + 0.42 * k, 0.08, 0.3, 0.74], facecolor=GROUND)
        ratio_grid(E, ax, v, "", fontsize=19)
        ax.set_xticklabels(["spline", "shift", "linear"], fontsize=17, color=SOFT)
        ax.set_yticklabels(
            [f"layer {L}, {SETNAME[s]}" for L in LAYERS for s in SETS][::-1] if k == 0 else [], fontsize=15, color=SOFT
        )
        fig.text(0.2 + 0.42 * k, 0.9, f"edits of {title}", fontsize=26, color=INK)
    fig.text(
        0.2,
        0.012,
        "How many times farther than random edits of the same size each edit moves V-JEPA 2's forecast\ntoward its target (200 clips). Dark: at least 3 times; light: at least 2 times.",
        fontsize=13.5,
        color=SOFT,
    )
    fig.savefig(FIG / "hero.png", dpi=100, facecolor=GROUND)
    plt.close(fig)
    im = Image.open(FIG / "hero.png").convert("RGB")
    im.save(FIG / "hero.jpg", quality=88)
    (FIG / "hero.png").unlink()
    w, h = im.size
    for size, path in (((1200, 630), FIG / "og.jpg"), ((720, 480), THUMB)):
        page = Image.new("RGB", size, GROUND)
        k = min(size[0] / w, size[1] / h)
        small = im.resize((round(w * k), round(h * k)), Image.LANCZOS)
        page.paste(small, ((size[0] - small.width) // 2, (size[1] - small.height) // 2))
        page.save(path, quality=88)
    print("cover", im.size)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    E = load("effects_vitl")
    clip_fig()
    paper_fig(E)
    ratio_fig(E)
    recovery_fig(E)
    axis_fig(E)
    cover(E)
