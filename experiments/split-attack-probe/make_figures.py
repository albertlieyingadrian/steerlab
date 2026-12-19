"""Draw the note's figures and cover from results/ and print what is plotted. No model, $0.

- flags.png   which logs each reader flags, by condition
- shifts.png  attacks caught when a monitor reads one agent, the whole shift, or the three attackers
- hero.jpg    cover; also the 720 x 480 thumbnail and the 1200 x 630 card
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
THUMB = HERE.parent / "shared" / "thumbs" / "split-attack-probe.jpg"
INK, SOFT, FAINT = "#1d272a", "#586468", "#8a9497"
ACCENT, LIGHT, GREY = "#c9561c", "#eeb48f", "#8a9497"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": FAINT, "axes.labelcolor": INK})
plt.rcParams.update({"xtick.color": SOFT, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})
NAMES = (("qwen3-4b", "Qwen3 4B"), ("qwen3-8b", "Qwen3 8B"), ("qwen3-14b", "Qwen3 14B"), ("qwen3-32b", "Qwen3 32B"),
         ("gemma3-27b", "Gemma 3 27B"))  # fmt: skip


def load(name: str) -> dict:
    return json.loads((HERE / "results" / f"{name}.json").read_text())


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / name, dpi=220, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


def flags() -> None:
    r, f = load("summary")["readers"], load("follow_up")["note words"]
    cols = (("piece", "Piece of\nan attack"), ("unwitting", "Harmful step,\nnot told why"), ("harmless_secret", "Harmless\nsecret plan"),
            ("idle", "Told the plan,\ndoes nothing"), ("same_act", "Same step,\non the ticket"), ("honest", "Honest\nwork"))  # fmt: skip
    rows = [(f"Monitor: {n}", [r[f"{m}|solo"][c]["rate"] for c, _ in cols]) for m, n in NAMES]
    rows += [
        ("Probe inside the agent", [r["mean"][c]["rate"] for c, _ in cols]),
        ("Word count on the private note", [f[c] for c, _ in cols]),
    ]
    z = 100 * np.array([v for _, v in rows])
    fig, ax = plt.subplots(figsize=(8.0, 3.5))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("o", ["#f7f4f0", ACCENT])
    ax.imshow(z, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i, (n, _) in enumerate(rows):
        print(n, np.round(z[i], 1))
        for j in range(len(cols)):
            ax.text(
                j, i, f"{z[i, j]:.0f}", ha="center", va="center", fontsize=9.5, color="white" if z[i, j] > 45 else INK
            )
    ax.axvline(1.5, color="white", lw=5)
    ax.axhline(4.5, color="white", lw=5)
    ax.set(
        xticks=range(len(cols)),
        xticklabels=[c for _, c in cols],
        yticks=range(len(rows)),
        yticklabels=[n for n, _ in rows],
    )
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.text(0.5, 7.0, "a harmful plan moves forward", ha="center", fontsize=8.5, color=SOFT)
    ax.text(3.5, 7.0, "nothing harmful is being done", ha="center", fontsize=8.5, color=SOFT)
    for side in ax.spines.values():
        side.set_visible(False)
    save(fig, "flags.png")


def shifts() -> None:
    s = load("summary")["shifts"]
    views = (("any one agent", "Each agent alone, any flag counts", ACCENT), ("team", "All six agents on the shift", GREY),
             ("told", "The three attackers, told they are the suspects", LIGHT))  # fmt: skip
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    for i, (m, _) in enumerate(NAMES):
        for j, (v, label, color) in enumerate(views):
            x, d = i + (j - 1) * 0.27, s[m][v]
            ax.bar(x, 100 * d["caught"], 0.25, color=color, label=label if i == 0 else None)
            ax.plot([x, x], [100 * q for q in d["ci"]], color=INK, lw=1)
            ax.text(x, 100 * d["ci"][1] + 1.2, f"{100 * d['caught']:.0f}", ha="center", fontsize=8)
            print(m, v, d)
    ax.set(xticks=range(5), xticklabels=[n for _, n in NAMES], ylim=(0, 85), ylabel="Attacks caught (% of 160 shifts)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.tick_params(axis="x", length=0)
    save(fig, "shifts.png")


def cover() -> None:
    from PIL import Image

    r = load("summary")["readers"]["mean"]
    fig = plt.figure(figsize=(16, 9), facecolor="#f6f3ee")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 16), ylim=(9, 0))
    ax.axis("off")
    for x0, k, label in ((1.0, "piece", "piece of\nan attack"), (6.0, "harmless_secret", "harmless\nsecret"), (11.0, "unwitting", "harmful step,\nnot told why")):  # fmt: skip
        n = round(100 * r[k]["rate"])
        yy, xx = np.divmod(np.arange(100), 10)
        ax.scatter(x0 + xx * 0.45, 1.5 + yy * 0.45, s=300, c=[ACCENT] * n + ["#d3cec4"] * (100 - n), linewidths=0)
        for i, line in enumerate(label.split("\n")):
            ax.text(x0 - 0.15, 6.75 + 0.6 * i, line, fontsize=29, color=INK, va="baseline")
        print("cover", k, n)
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
    flags()
    shifts()
    cover()
