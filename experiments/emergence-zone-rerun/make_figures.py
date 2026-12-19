"""Draw the note's figures and cover from results/ and print what is plotted. No model, $0.

    python experiments/emergence-zone-rerun/make_figures.py

- readouts.png  direction R^2 by layer for the three readouts, trained and random weights (paper-like clips)
- patches.png   which of the 256 patches can read direction, layers 2-7 (paper-like clips)
- sets.png      share of patches that can read direction, by layer, on the three clip sets
- probes.png    the same question with a gradient-trained probe, as the paper uses, beside the exact one
- hero.jpg      cover: the same patch maps as dots; also the 720 x 480 thumbnail and the 1200 x 630 card
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIG = HERE / "report" / "figures"
THUMB = HERE.parent / "shared" / "thumbs" / "emergence-zone-rerun.jpg"
INK, SOFT, FAINT, RULE = "#1d272a", "#586468", "#8a9497", "#e3e7e8"
ACCENT, GREY = "#c9561c", "#8a9497"
PAPER_LAYER = 8  # the paper's step: "a sharp transition between Layers 7 and 8"
SETS = {"paper_like": "Paper-style clips", "centred": "Centred paths", "old": "Our earlier clips"}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": FAINT, "axes.labelcolor": INK})
plt.rcParams.update({"xtick.color": SOFT, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def load(name: str, kind: str = "trained") -> dict:
    return json.loads((HERE / "results" / f"{name}_{kind}.json").read_text())


def grid(r: dict) -> np.ndarray:
    return np.array(r["per_patch"]["direction_map"])  # layers x 256


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / name, dpi=220, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


def readouts() -> None:
    t, r = load("paper_like"), load("paper_like", "random")
    rows = [
        ("Averaged over the picture", [x["averaged"]["direction_r2"] for x in (t, r)]),
        ("One patch at a time", [np.clip(grid(x), 0, None).mean(1) for x in (t, r)]),
        ("Fit on one half, test on the other", [np.clip(x["half_to_half"]["direction_r2"], 0, None) for x in (t, r)]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.9), sharey=True)
    for ax, (title, (a, b)) in zip(axes, rows, strict=True):
        ax.axvline(PAPER_LAYER, color=FAINT, lw=1, ls=(0, (3, 3)))
        ax.plot(b, color=GREY, lw=2, label="Random weights")
        ax.plot(a, color=ACCENT, lw=2, label="Trained network")
        ax.set(title=title, xlabel="Layer", xlim=(0, 23), ylim=(0, 1.02), xticks=[0, 5, 8, 12, 18, 23])
        ax.title.set_fontsize(9.5)
        print(title, "trained", np.round(a, 2).tolist(), "random", np.round(b, 2).tolist())
    axes[0].set_ylabel("Direction readable (R²)")
    axes[1].text(8.3, 0.04, "paper's step", color=SOFT, fontsize=8)
    axes[1].legend(frameon=False, loc="center right", fontsize=8)
    fig.tight_layout()
    save(fig, "readouts.png")


def patches() -> None:
    m = np.clip(grid(load("paper_like")), 0, 1)
    fig, axes = plt.subplots(1, 6, figsize=(8.6, 1.9))
    for ax, la in zip(axes, range(2, 8), strict=True):
        im = ax.imshow(m[la].reshape(16, 16), cmap="Oranges", vmin=0, vmax=1)
        ax.set(xticks=[], yticks=[], title=f"Layer {la}")
        ax.set_xlabel(f"{(m[la] > 0.5).sum()} of 256", color=SOFT)
        for s in ax.spines.values():
            s.set_visible(False)
        print("patches above 0.5, layer", la, int((m[la] > 0.5).sum()))
    fig.colorbar(im, ax=axes, shrink=0.75, pad=0.015, label="R²")
    save(fig, "patches.png")


def sets() -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3))
    for (name, label), style in zip(SETS.items(), ("-", "--", ":"), strict=True):
        v = 100 * (grid(load(name)) > 0.5).mean(1)
        ax.plot(v, style, color=ACCENT, lw=2, label=label)
        ax.plot(100 * (grid(load(name, "random")) > 0.5).mean(1), style, color=GREY, lw=1.5)
        print(name, np.round(v, 1).tolist())
    ax.plot([], [], color=GREY, lw=1.5, label="Same clips, random weights")
    ax.axvline(PAPER_LAYER, color=FAINT, lw=1, ls=(0, (3, 3)))
    ax.text(8.2, 48, "paper's step", color=SOFT, fontsize=8)
    ax.set(
        xlabel="Layer",
        ylabel="Patches that can read\ndirection (% of 256)",
        xlim=(0, 23),
        ylim=(-2, 104),
        xticks=[0, 5, 8, 12, 18, 23],
    )
    ax.legend(frameon=False, fontsize=8, loc="center right")
    fig.tight_layout()
    save(fig, "sets.png")


def probes() -> None:
    adam = json.loads((HERE / "results" / "adam_probe.json").read_text())
    ix = np.array([r * 16 + c for r in range(1, 16, 2) for c in range(1, 16, 2)])  # the 64 patches adam_probe.py uses
    ridge = np.clip(grid(load("paper_like"))[:14, ix], 0, None)
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.9), sharey=True)
    rows = [("Exact probe (ridge)", 100 * (ridge > 0.5).mean(1), np.median(ridge, 1), GREY, "-")]
    for key, label, style in (
        ("raw", "Gradient-trained probe, raw input", "-"),
        ("zscored", "Gradient-trained probe, rescaled input", "--"),
    ):
        rows.append(
            (
                label,
                100 * np.array(adam[key]["patches_above_half"]),
                100 * np.array(adam[key]["median_r2"]) / 100,
                ACCENT,
                style,
            )
        )
    for label, share, med, color, style in rows:
        axes[0].plot(share, style, color=color, lw=2, label=label)
        axes[1].plot(100 * med, style, color=color, lw=2, label=label)
        print(label, "share", np.round(share, 1).tolist(), "median R²", np.round(med, 2).tolist())
    for ax, title in zip(
        axes, ("Patches with R² above 0.5 (% of 64)", "Median R² over the 64 patches (x 100)"), strict=True
    ):
        ax.axvline(PAPER_LAYER, color=FAINT, lw=1, ls=(0, (3, 3)))
        ax.set(title=title, xlabel="Layer", xlim=(0, 13), ylim=(-2, 104), xticks=[0, 1, 5, 8, 13])
        ax.title.set_fontsize(9.5)
    axes[0].text(8.2, 6, "paper's step", color=SOFT, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="lower center", ncol=3)
    save(fig, "probes.png")


def cover() -> None:
    from PIL import Image

    m = np.clip(grid(load("paper_like")), 0, 1)
    fig = plt.figure(figsize=(16, 9), facecolor="#f6f3ee")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 16), ylim=(9, 0))
    ax.axis("off")
    for k, la in enumerate((1, 3, 4, 5)):
        x0 = 0.85 + k * 3.72
        yy, xx = np.divmod(np.arange(256), 16)
        ax.scatter(
            x0 + xx * 0.205,
            2.95 + yy * 0.205,
            s=8 + 120 * m[la],
            c=[ACCENT if v > 0.5 else "#b9b4ab" for v in m[la]],
            linewidths=0,
        )
    fig.savefig(FIG / "hero.png", dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    im = Image.open(FIG / "hero.png").convert("RGB")
    im.save(FIG / "hero.jpg", quality=88)
    (FIG / "hero.png").unlink()
    w, h = im.size
    for size, path in (((1200, 630), FIG / "og.jpg"), ((720, 480), THUMB)):
        r = size[0] / size[1]
        cw, ch = (w, int(w / r)) if w / h < r else (int(h * r), h)
        im.crop(((w - cw) // 2, (h - ch) // 2, (w + cw) // 2, (h + ch) // 2)).resize(size, Image.LANCZOS).save(
            path, quality=88
        )


if __name__ == "__main__":
    readouts()
    patches()
    sets()
    probes()
    cover()
