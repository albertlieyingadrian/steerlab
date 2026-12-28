"""Draw the note's figures and cover from results/ and two freshly rendered pairs. No model, $0.

    python make_figures.py

- clips.png    one pair of each kind, the same moments side by side
- readout.png  glass pairs: what the past, the prediction and a frozen picture give away
- twin.png     is the prediction closer to its own future, or to its twin's?
- hero.jpg     cover; also the 720 x 480 thumbnail and the 1200 x 630 card
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import worlds

HERE = Path(__file__).resolve().parent
FIG = HERE / "report" / "figures"
THUMB = HERE.parent / "shared" / "thumbs" / "jepa-foresight.jpg"
INK, SOFT, FAINT = "#1d272a", "#586468", "#8a9497"
ACCENT, LIGHT, GREY = "#c9561c", "#eeb48f", "#8a9497"
CUTS, LEAD = (4, 2, 0), ("0.6 s", "0.4 s", "0.1 s")
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": FAINT, "axes.labelcolor": INK})
plt.rcParams.update({"xtick.color": SOFT, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def load(name: str) -> dict:
    """Amendment A4: figures use the trained mask token 0 (`<name>_m0.json`) when that file exists."""
    path = HERE / "results" / f"{name}_m0.json"
    return json.loads((path if path.exists() else HERE / "results" / f"{name}.json").read_text())


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


def film(kind: str, seed: int):
    s, m, pushes, when = worlds.sample(kind, seed)
    ren = mujoco.Renderer(m, worlds.SIZE, worlds.SIZE)
    pics = [worlds.play(m, s["half"], p, renderer=ren)[2] for p in pushes]
    ren.close()
    return pics, when


def clips() -> None:
    rows = []
    for kind, seed in (("glass", 900004), ("edge", 900000)):
        pics, when = film(kind, seed)
        rows += [(f"{kind}, {name}", p, when) for name, p in zip(("accident", "safe"), pics, strict=True)]
    fig, axes = plt.subplots(4, 5, figsize=(8.4, 5.4))
    for r, (label, p, when) in enumerate(rows):
        for c, (f, name) in enumerate(
            (
                (0, "start"),
                (when - 10, "0.7 s before"),
                (when - 2, "0.1 s before"),
                (when + 2, "0.1 s after"),
                (31, "end"),
            )
        ):
            ax = axes[r, c]
            ax.imshow(p[f][45:215])
            ax.set(xticks=[], yticks=[])
            for side in ax.spines.values():
                side.set_visible(False)
            if r == 0:
                ax.set_title(name, fontsize=8.5)
            if c == 0:
                ax.set_ylabel(label.replace(", ", "\n"), fontsize=8.5, rotation=0, ha="right", va="center", labelpad=8)
    fig.tight_layout(pad=0.3)
    save(fig, "clips.png")


def readout() -> None:
    p = load("summary")["pairs"]
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    lines = (("context", "The past it was shown", INK, "-"), ("retrained", "Its prediction, readout fitted on predictions", ACCENT, "-"), ("imagined", "Its prediction, readout fitted on real futures", ACCENT, ":"), ("frozen", "Last picture held still", GREY, ":"), ("random weights", "The past, untrained network", GREY, "-"))  # fmt: skip
    for k, label, color, style in lines:
        y = [p[f"{k}/{c}"]["glass"] for c in CUTS]
        ax.plot(range(3), y, style, color=color, marker="o", ms=5, lw=1.8, label=label)
        print(label, y)
    ax.axhline(50, color=FAINT, lw=1, ls=(0, (3, 3)), zorder=0)
    ax.text(2.1, 51.5, "guessing", fontsize=8, color=SOFT, ha="right")
    ax.set(
        xticks=range(3),
        xticklabels=LEAD,
        ylim=(35, 100),
        xlabel="How long before the accident the video stops",
        ylabel="Glass pairs right (%)",
    )
    ax.legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(fig, "readout.png")


def twin() -> None:
    g = load("follow_up")["glass"]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.3), sharey=True)
    for ax, (x, title) in zip(
        axes, (("prediction", "The model's prediction"), ("frozen", "The last picture held still")), strict=True
    ):
        for j, (clip, color) in enumerate((("accident", ACCENT), ("safe", GREY))):
            v = [g[f"match {x}, all patches, {clip} clip/{c}"]["right"] for c in CUTS]
            ax.bar(np.arange(3) + (j - 0.5) * 0.38, v, 0.34, color=color, label=f"{clip.capitalize()} clips")
            for i, y in enumerate(v):
                ax.text(i + (j - 0.5) * 0.38, y + 2, f"{y:.0f}", ha="center", fontsize=8.5)
            print(title, clip, v)
        ax.axhline(50, color=FAINT, lw=1, ls=(0, (3, 3)), zorder=0)
        ax.set(
            xticks=range(3),
            xticklabels=LEAD,
            ylim=(0, 112),
            xlabel="Before the accident",
            title=title,
            yticks=(0, 50, 100),
        )
        ax.title.set_fontsize(9.5)
    axes[0].set_ylabel("Closer to its\nown future (%)")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8.5, loc="lower center", ncol=2)
    save(fig, "twin.png")


def cover() -> None:
    from PIL import Image

    (hit, miss), when = film("glass", 900004)
    fig = plt.figure(figsize=(16, 9), facecolor="#f6f3ee")
    for x, p, f, label in ((0.02, hit, when - 2, "what it saw"), (0.345, hit, when + 5, "what happened"), (0.67, miss, when + 5, "closer to its prediction")):  # fmt: skip
        ax = fig.add_axes([x, 0.24, 0.31, 0.56])
        ax.imshow(p[f][62:192, 62:192], interpolation="lanczos", aspect="auto")
        ax.axis("off")
        fig.text(x, 0.17, label, fontsize=27, color=INK, va="center")
    fig.savefig(FIG / "hero.png", dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    im = Image.open(FIG / "hero.png").convert("RGB")
    im.save(FIG / "hero.jpg", quality=88)
    (FIG / "hero.png").unlink()
    w, h = im.size
    for size, path in (((1200, 630), FIG / "og.jpg"), ((720, 480), THUMB)):
        page = Image.new("RGB", size, "#f6f3ee")
        small = im.resize((size[0], size[0] * h // w), Image.LANCZOS)
        page.paste(small, (0, (size[1] - small.height) // 2))
        page.save(path, quality=88)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    clips()
    readout()
    twin()
    cover()
