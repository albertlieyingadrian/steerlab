"""Draw the note's figures and cover from results/summary.json and freshly rendered pairs. No model, $0.

    python make_figures.py

- depth.png    two-clip choice: share of the answer margin each patch moves, at layers 12, 20 and 28
- choices.png  two-clip choice: pairs (of 200) whose choice follows the swapped slices, per patch, layers 12 and 20
- bytype.png   two-clip choice at layer 12: the first violation slice vs the later ones, per kind of violation
- hero.jpg     cover: one pair, eight slices, the swapped ones boxed; also the 720 x 480 thumbnail and 1200 x 630 card
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vlm-impossible-physics"))
from scenes_n2 import make_pair

FIG = HERE / "report" / "figures"
THUMB = HERE.parent / "shared" / "thumbs" / "vlm-violation-patching.jpg"
INK, SOFT, FAINT = "#1d272a", "#586468", "#8a9497"
ACCENT, TEXTPOS, BLUE, GREY, DARKGREY = "#c9561c", "#8a5a00", "#4a86e8", "#9a948d", "#5f5a55"
PAPER = "#f6f3ee"
KINDS = {"through_wall": "Through a block", "teleport": "Ball jumps", "vanish": "Never comes out", "gravity": "Falls up", "identity": "Object changes"}  # fmt: skip
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": FAINT, "axes.labelcolor": INK})
plt.rcParams.update({"xtick.color": SOFT, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})

S = json.loads((HERE / "results" / "summary.json").read_text())
FC = S["fc"]


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


def depth() -> None:
    rows = (
        ("SWAP_V", "Violation slices swapped", ACCENT, "o", "-"),
        ("TXT", "Text after the violation", TEXTPOS, "D", "-"),
        ("RND_pair", "Slices from another pair (control)", BLUE, "s", "-"),
        ("RND_dir", "Random push, same size (control)", BLUE, "^", (0, (4, 2))),
        ("NONV", "Earlier slices of video 2 (control)", GREY, "v", (0, (1, 2))),
    )
    xs = [12, 20, 28]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for k, label, color, mark, ls in rows:
        ys = [FC[str(L)][k]["R_fc"]["r"] for L in xs]
        cis = [FC[str(L)][k]["R_fc"]["ci"] for L in xs]
        ax.plot(xs, ys, ls=ls, color=color, lw=2, label=label, zorder=3)
        ax.plot(xs, ys, mark, color=color, ms=7, mec="white", mew=1.5, zorder=4)
        for x, (lo, hi) in zip(xs, cis, strict=True):
            ax.plot([x, x], [lo, hi], color=color, lw=1.2, zorder=2)
        print("depth", k, [round(y, 3) for y in ys])
    ax.axhline(0, color=FAINT, lw=0.8, zorder=1)
    ax.axhline(1, color=FAINT, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.text(23.0, 1.035, "full swap", fontsize=8, color=SOFT)
    ax.text(13.0, -0.075, "no change", fontsize=8, color=SOFT)
    ax.axvline(20, color=FAINT, lw=0.8, ls=(0, (1, 3)), zorder=0)
    ax.text(20.3, 1.07, "probe layer", fontsize=8, color=SOFT)
    ax.set(xticks=xs, xlim=(11, 29), ylim=(-0.1, 1.12))
    ax.set_xlabel("Layer where the activations are replaced (of 36)")
    ax.set_ylabel("Share of the answer margin\nthat moves to the swapped clip")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2)
    save(fig, "depth.png")


def choices() -> None:
    rows = (
        ("ALL", "Everything after the violation (ceiling)", DARKGREY),
        ("SWAP_V", "Violation slices swapped", ACCENT),
        ("V_late", "   only the later slices", ACCENT),
        ("V_first", "   only the first violation slice", ACCENT),
        ("RND_pair", "Slices from another pair (control)", BLUE),
        ("RND_dir", "Random push, same size (control)", BLUE),
        ("TXT", "Text after the violation", TEXTPOS),
        ("NONV", "Earlier slices of video 2 (control)", GREY),
        ("NONE", "No swap", DARKGREY),
    )
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, (k, _label, color) in enumerate(rows):
        y = len(rows) - 1 - i
        a, b = FC["12"][k]["acc_vs_swapped_labels"]["k"], FC["20"][k]["acc_vs_swapped_labels"]["k"]
        ax.plot([a, b], [y, y], color=FAINT, lw=1, zorder=1)
        ax.plot(a, y, "o", color=color, ms=8, zorder=3)
        ax.plot(b, y, "o", mfc="white", mec=color, mew=1.8, ms=8, zorder=3)
        ax.text(206, y, f"{a:>3} · {b:>3}", va="center", fontsize=8.5, color=INK, family="monospace")
        print("choices", k, a, b)
    ax.text(206, len(rows) - 0.35, "L12 · L20", fontsize=8, color=SOFT, family="monospace")
    ax.set(yticks=range(len(rows)), yticklabels=[r[1] for r in rows][::-1], xlim=(0, 200), ylim=(-0.6, len(rows) - 0.1))
    ax.plot([], [], "o", color=SOFT, ms=7, label="swapped at layer 12")
    ax.plot([], [], "o", mfc="white", mec=SOFT, mew=1.8, ms=7, label="swapped at layer 20 (the probe's layer)")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.3, -0.15), ncol=2)
    ax.set_xlabel("Pairs (of 200) where the model now picks the clip holding the impossible slices")
    save(fig, "choices.png")


def bytype() -> None:
    kinds = list(KINDS)
    series = (
        ("SWAP_V", "all violation slices", "o", ACCENT, 0.22),
        ("V_first", "only the first violation slice", "o", "white", 0.0),
        ("V_late", "only the later slices", "s", "white", -0.22),
    )
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    y = np.arange(len(kinds))[::-1]
    for k, label, mark, mfc, off in series:
        vals = [FC["12"][k]["by_type"][t] for t in kinds]
        ax.plot(vals, y + off, mark, ms=7, mfc=mfc, mec=ACCENT, mew=1.8, ls="none", label=label)
        print("bytype", k, {t: round(v, 2) for t, v in zip(kinds, vals, strict=True)})
    ax.axvline(0, color=FAINT, lw=0.8)
    ax.axvline(1, color=FAINT, lw=0.8, ls=(0, (3, 3)))
    ax.set(yticks=y, yticklabels=[KINDS[t] for t in kinds], xlim=(-0.2, 1.2))
    ax.set_xlabel("Share of the answer margin that moves (swap at layer 12; 40 pairs per kind)")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.4, -0.25), ncol=3)
    save(fig, "bytype.png")


def cover() -> None:
    from PIL import Image

    p = make_pair(80, "through_wall")
    T = p.v // 2
    assert p.v == 11 and T == 5, (p.v, T)
    fig = plt.figure(figsize=(16, 9), facecolor=PAPER)
    w, gap, x0 = 0.096, 0.006, 0.15
    h = w * 16 / 9
    rows = (("possible", p.possible, 0.50), ("impossible", p.impossible, 0.12))
    for r, (lab, film, y0) in enumerate(rows):
        fig.text(x0 - 0.012, y0 + h / 2, lab, fontsize=24, color=INK, ha="right", va="center")
        for s in range(8):
            ax = fig.add_axes([x0 + s * (w + gap), y0, w, h])
            ax.imshow(film[2 * s + 1][16:240, 16:240], interpolation="lanczos")
            ax.set(xticks=[], yticks=[])
            for side in ax.spines.values():
                side.set_visible(False)
            if r == 0:
                ax.set_title(f"slice {s + 1}", fontsize=17, color=SOFT, pad=16)
    left = x0 + T * (w + gap) - gap / 2
    width = (8 - T) * (w + gap)
    for _, _, y0 in rows:
        box = Rectangle((left, y0 - 0.01), width, h + 0.02, transform=fig.transFigure, fill=False, ec=ACCENT, lw=4)
        fig.patches.append(box)
    mid = left + width / 2
    arrow = FancyArrowPatch(
        (mid, 0.12 + h + 0.025), (mid, 0.50 - 0.025), transform=fig.transFigure, arrowstyle="<|-|>",
        mutation_scale=30, color=ACCENT, lw=3.5,
    )  # fmt: skip
    fig.patches.append(arrow)
    fig.text(mid + 0.015, (0.12 + h + 0.50) / 2, "swap", fontsize=24, color=ACCENT, va="center")
    line = "Identical until slice 6. Then the ball bounces back (top) or goes through the block."
    fig.text(x0, 0.86, line, fontsize=21, color=SOFT)
    fig.savefig(FIG / "hero.png", dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    im = Image.open(FIG / "hero.png").convert("RGB")
    im.save(FIG / "hero.jpg", quality=88)
    (FIG / "hero.png").unlink()
    iw, ih = im.size
    for size, path in (((1200, 630), FIG / "og.jpg"), ((720, 480), THUMB)):
        page = Image.new("RGB", size, PAPER)
        small = im.resize((size[0], size[0] * ih // iw), Image.LANCZOS)
        page.paste(small, (0, (size[1] - small.height) // 2))
        page.save(path, quality=88)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    depth()
    choices()
    bytype()
    cover()
