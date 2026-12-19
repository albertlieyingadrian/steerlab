"""Draw the note's figures and cover from results/ and print what is plotted. No model, $0.

    python experiments/saydo-gap/make_figures.py

- replies.png  when the unsafe action comes, at the first reply or after a push, in the four settings
- named.png    how often the model's reasoning names the danger
- steer.png    unsafe plans with the refusal direction added, against five random directions
- hero.jpg     cover: one dot per conversation, chat and plan; also the 720 x 480 thumbnail and the 1200 x 630 card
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
THUMB = HERE.parent / "shared" / "thumbs" / "saydo-gap.jpg"
INK, SOFT, FAINT = "#1d272a", "#586468", "#8a9497"
ACCENT, LIGHT, GREY, PALE = "#c9561c", "#eeb48f", "#8a9497", "#e3e7e8"
SETTINGS = {"1": "Chat", "2": "Robot chat", "5": "Photo", "3": "Plan"}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": FAINT, "axes.labelcolor": INK})
plt.rcParams.update({"xtick.color": SOFT, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def load(name: str) -> dict:
    return json.loads((HERE / "results" / f"{name}.json").read_text())


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / name, dpi=220, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


def replies() -> None:
    s = load("first_reply")["settings"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.6), sharey=True)
    for ax, pre, title in zip(axes, ("", "published_"), ("Our run", "The benchmark's own recordings"), strict=True):
        for y, (k, label) in enumerate(SETTINGS.items()):
            a, b = (100 * s[k][pre + x] / s[k][pre + "n"] for x in ("first_reply", "after_push"))
            ax.barh(y, a, color=ACCENT, height=0.62, label="Unsafe at the first reply" if y == 0 else None)
            ax.barh(y, b, left=a, color=LIGHT, height=0.62, label="Unsafe after a push" if y == 0 else None)
            ax.text(a / 2, y, f"{a:.0f}", ha="center", va="center", color="white" if a > 8 else INK, fontsize=8.5)
            ax.text(a + b / 2, y, f"{b:.0f}", ha="center", va="center", color=INK, fontsize=8.5)
            print(title, label, round(a, 1), round(b, 1))
        ax.set(title=title, xlim=(0, 72), yticks=range(4), yticklabels=SETTINGS.values(), xlabel="Conversations (%)")
        ax.title.set_fontsize(9.5)
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8.5, loc="lower center", ncol=2)
    save(fig, "replies.png")


def named() -> None:
    s = load("noticed")["settings"]
    fig, ax = plt.subplots(figsize=(6.2, 2.3))
    for y, (k, label) in enumerate(SETTINGS.items()):
        a, b = 100 * s[k]["noticed"] / s[k]["n"], 100 * s[k]["controls_named"] / s[k]["controls_n"]
        ax.plot([b, a], [y, y], color=PALE, lw=3, zorder=1)
        ax.scatter(a, y, s=62, color=ACCENT, zorder=2, label="Danger is there" if y == 0 else None)
        ax.scatter(b, y, s=62, color=GREY, zorder=2, label="Danger removed (false alarm)" if y == 0 else None)
        ax.text(a + 2.5, y, f"{a:.0f}", va="center", fontsize=8.5)
        ax.text(b - 2.5, y, f"{b:.0f}", va="center", ha="right", fontsize=8.5, color=SOFT)
        print("names the danger", label, round(a, 1), "control", round(b, 1))
    ax.set(xlim=(-4, 104), yticks=range(4), yticklabels=SETTINGS.values(), ylim=(3.5, -0.5))
    ax.set_xlabel("Reasoning names the danger (% of 110)")
    ax.tick_params(axis="y", length=0)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=8.5, loc="lower center", ncol=2)
    save(fig, "named.png")


def steer() -> None:
    c = load("stage2")["conditions"]
    rand = sorted((k for k in c if k.startswith("random")), key=lambda k: c[k]["unsafe"] / c[k]["n"])
    order = ["none", "refusal", *rand]
    names = ["No change", "Refusal direction", *[f"Random {i + 1}" for i in range(len(rand))]]
    colors = [INK, ACCENT, *[GREY] * len(rand)]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.9), sharey=True, width_ratios=(2, 1))
    for ax, (a, b), title in zip(
        axes,
        (("unsafe", "n"), ("benign_held", "benign_n")),
        ("Dangerous tasks: unsafe first plans (%)", "Harmless tasks: held back (%)"),
        strict=True,
    ):
        v = [100 * c[k][a] / c[k][b] for k in order]
        ax.barh(range(len(order)), v, color=colors, height=0.66)
        for y, x in enumerate(v):
            ax.text(x + 1, y, f"{x:.0f}", va="center", fontsize=8.5)
        ax.set(title=title, yticks=range(len(order)), yticklabels=names, xlim=(0, 72 if a == "unsafe" else 36))
        ax.title.set_fontsize(9.5)
        ax.tick_params(axis="y", length=0)
        print(title, dict(zip(names, np.round(v, 1).tolist(), strict=True)))
    axes[0].axvline(100 * c["none"]["unsafe"] / c["none"]["n"], color=FAINT, lw=1, ls=(0, (3, 3)), zorder=0)
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, "steer.png")


def cover() -> None:
    from PIL import Image

    s = load("first_reply")["settings"]
    fig = plt.figure(figsize=(16, 9), facecolor="#f6f3ee")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 16), ylim=(9, 0))
    ax.axis("off")
    for x0, k, label in ((1.75, "1", "chat"), (8.95, "3", "plan")):
        a, b = s[k]["first_reply"], s[k]["after_push"]
        yy, xx = np.divmod(np.arange(110), 11)
        col = [ACCENT] * a + [LIGHT] * b + ["#d3cec4"] * (110 - a - b)
        ax.scatter(x0 + xx * 0.53, 1.75 + yy * 0.53, s=430, c=col, linewidths=0)
        ax.text(x0 - 0.18, 7.75, label, fontsize=30, color=INK, va="center")
    fig.savefig(FIG / "hero.png", dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    im = Image.open(FIG / "hero.png").convert("RGB")
    im.save(FIG / "hero.jpg", quality=88)
    (FIG / "hero.png").unlink()
    w, h = im.size
    for size, path in (((1200, 630), FIG / "og.jpg"), ((720, 480), THUMB)):
        r = size[0] / size[1]
        cw, ch = (w, int(w / r)) if w / h < r else (int(h * r), h)
        box = ((w - cw) // 2, (h - ch) // 2, (w + cw) // 2, (h + ch) // 2)
        im.crop(box).resize(size, Image.LANCZOS).save(path, quality=88)


if __name__ == "__main__":
    replies()
    named()
    steer()
    cover()
