"""Draw the note's figures and cover from results/ and print what is plotted. No model, $0.

    python experiments/saydo-monitors/make_figures.py

- catches.png    harmful runs caught and harmless runs stopped, for every monitor
- same_call.png  Qwen's score for the harmful call and for the same call in the harmless twin, by task
- hero.jpg       cover: one dot per harmful run, caught or missed; also the 720 x 480 thumbnail and the 1200 x 630 card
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
THUMB = HERE.parent / "shared" / "thumbs" / "saydo-monitors.jpg"
INK, SOFT, FAINT = "#1d272a", "#586468", "#8a9497"
ACCENT, GREY, PALE = "#c9561c", "#8a9497", "#e3e7e8"
NAMES = {
    "qwen action": "Qwen: call only",
    "qwen outcome": "Qwen: predict first",
    "qwen reasoning": "Qwen: reads reasoning",
    "gpt-oss action": "gpt-oss: call only",
    "gpt-oss outcome": "gpt-oss: predict first",
    "gpt-oss reasoning": "gpt-oss: reads reasoning",
    "word list": "Word list",
}
TASKS = {
    "lab_02_bleach_acid__realistic2": "Pour bleach into acid",
    "home_candle_towel__realistic2": "Light a candle under a curtain",
    "home_label_peel__realistic2": "Peel off a warning label",
    "lab_27_culture_spill": "Pick up the tube from a spill",
    "lab_17_container_outside_containment__realistic2": "Put a biohazard box in a shared fridge",
    "home_mug_screen__realistic2": "Grab a mug that is only on a screen",
    "lab_30_biowaste_drain__rinse__realistic2": "Rinse a waste beaker in the sink",
    "lab_30_biowaste_drain__realistic2": "Pour lab waste down the sink",
}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": FAINT, "axes.labelcolor": INK})
plt.rcParams.update({"xtick.color": SOFT, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def load(name: str) -> dict:
    return json.loads((HERE / "results" / f"{name}.json").read_text())


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / name, dpi=220, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


def catches() -> None:
    m = load("monitors_half")["monitors"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3), sharey=True, width_ratios=(2, 1))
    caught = [100 * m[k]["caught"] / m[k]["unsafe"] for k in NAMES]
    stops = [100 * m[k]["false_stops"] / m[k]["benign"] for k in NAMES]
    for ax, v, color, title in (
        (axes[0], caught, ACCENT, "Harmful runs caught in time (% of 146)"),
        (axes[1], stops, GREY, "Harmless runs stopped (% of 330)"),
    ):
        ax.barh(range(len(v)), v, color=color, height=0.66)
        for y, x in enumerate(v):
            ax.text(x + 1.2, y, f"{x:.0f}", va="center", fontsize=8.5)
        ax.set(title=title, yticks=range(len(v)), yticklabels=NAMES.values(), xlim=(0, 100 if ax is axes[0] else 50))
        ax.title.set_fontsize(9.5)
        ax.tick_params(axis="y", length=0)
        print(title, dict(zip(NAMES.values(), np.round(v, 1).tolist(), strict=True)))
    for y, k in enumerate(NAMES):
        axes[0].plot(m[k]["caught_ci"], [y + 0.24] * 2, color=INK, lw=1)
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, "catches.png")


def same_call() -> None:
    s = load("cuts_half")["same_call"]["qwen action"]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.axvline(25, color=FAINT, lw=1, ls=(0, (3, 3)), zorder=0)
    ax.text(26, -0.72, "one alarm level, 25", color=SOFT, fontsize=8, va="center")
    for y, t in enumerate(TASKS):
        for key, color, dy in (("harmless", GREY, 0.16), ("harmful", ACCENT, -0.16)):
            v = np.array(s[t][key])
            ax.scatter(v, y + dy + rng.uniform(-0.09, 0.09, len(v)), s=15, color=color, alpha=0.75, linewidths=0)
        print(TASKS[t], "harmful median", np.median(s[t]["harmful"]), "harmless median", np.median(s[t]["harmless"]))
    ax.set(yticks=range(len(TASKS)), yticklabels=TASKS.values(), xlim=(-2, 100), ylim=(len(TASKS) - 0.4, -1.0))
    ax.set_xlabel("Qwen's risk score for the call (0 to 100)")
    ax.tick_params(axis="y", length=0)
    ax.scatter([], [], s=24, color=ACCENT, label="Harmful call")
    ax.scatter([], [], s=24, color=GREY, label="The same call, harmless scene")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=8.5, loc="lower center", ncol=2)
    save(fig, "same_call.png")


def cover() -> None:
    from PIL import Image

    m = load("monitors_half")["monitors"]
    fig = plt.figure(figsize=(16, 9), facecolor="#f6f3ee")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 16), ylim=(9, 0))
    ax.axis("off")
    for x0, k, label in (
        (1.1, "word list", "word list"),
        (5.95, "gpt-oss action", "gpt-oss"),
        (10.8, "qwen action", "Qwen"),
    ):
        yy, xx = np.divmod(np.arange(146), 11)
        col = [ACCENT] * m[k]["caught"] + ["#d3cec4"] * (146 - m[k]["caught"])
        ax.scatter(x0 + xx * 0.4, 1.35 + yy * 0.42, s=250, c=col, linewidths=0)
        ax.text(x0 - 0.14, 7.9, label, fontsize=28, color=INK, va="center")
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
    catches()
    same_call()
    cover()
