"""Draw the note's figures and cover from results/ and freshly rendered pairs. No model, $0.

    python make_figures.py

- clips.png    one pair of three kinds, the same moments side by side
- pairs.png    one past, two futures: how often the impossible one is further from the prediction
- judges.png   generated videos: how well each judge agrees with people
- hero.jpg     cover; also the 720 x 480 thumbnail and the 1200 x 630 card
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vlm-impossible-physics"))
from scenes_n2 import make_pair

FIG = HERE / "report" / "figures"
THUMB = HERE.parent / "shared" / "thumbs" / "jepa-critic.jpg"
INK, SOFT, FAINT = "#1d272a", "#586468", "#8a9497"
ACCENT, LIGHT, GREY = "#c9561c", "#eeb48f", "#8a9497"
NAMES = {"teleport": "Ball jumps", "identity": "Object changes\nbehind a wall", "through_wall": "Ball goes through\na block", "gravity": "Ball falls up", "vanish": "Ball never\ncomes out"}  # fmt: skip
SEED = {"teleport": 4, "through_wall": 0, "vanish": 3}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": FAINT, "axes.labelcolor": INK})
plt.rcParams.update({"xtick.color": SOFT, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def load(name: str) -> dict:
    return json.loads((HERE / "results" / f"{name}.json").read_text())


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


def clips() -> None:
    fig, axes = plt.subplots(6, 5, figsize=(6.6, 8.1))
    for r, (kind, seed) in enumerate(SEED.items()):
        p = make_pair(seed, kind)
        at = [0, p.v - 1, min(p.v + 1, 15), min(p.v + 3, 15), 15]
        for j, (what, film) in enumerate((("possible", p.possible), ("impossible", p.impossible))):
            for c, f in enumerate(at):
                ax = axes[2 * r + j, c]
                ax.imshow(film[f])
                ax.set(xticks=[], yticks=[])
                for side in ax.spines.values():
                    side.set_visible(False)
                if r == j == 0:
                    ax.set_title(("start", "just before", "just after", "a bit later", "end")[c], fontsize=8.5)
                if c == 0:
                    text = f"{NAMES[kind]}\n({what})"
                    ax.set_ylabel(text, fontsize=8, rotation=0, ha="right", va="center", labelpad=6)
    fig.tight_layout(pad=0.3)
    save(fig, "clips.png")


def pairs() -> None:
    d = load("follow_up")
    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    # 2026-12-28 correction: the "small-gap" token is mask token 0, the only trained one; the "large-gap" token is token 1,
    # all zeros, which transformers uses by default. The keys in follow_up.json keep their first names.
    looks = (("small-gap token", "V-JEPA 2's guess, trained mask token 0", ACCENT, "o"), ("large-gap token", "V-JEPA 2's guess, default token 1 (untrained, all zeros)", LIGHT, "o"), ("last frame held still", "Last picture held still", GREY, "s"))  # fmt: skip
    for i, (k, label, color, mark) in enumerate(looks):
        e = d[f"{k}/all patches/own"]
        for j, kind in enumerate(NAMES):
            m, lo, hi = e[kind]
            y = len(NAMES) - 1 - j + (1 - i) * 0.22
            ax.plot([lo, hi], [y, y], color=color, lw=2)
            ax.plot(m, y, mark, color=color, ms=6.5, label=label if j == 0 else None)
        print(label, {x: e[x][0] for x in NAMES})
    ax.axvline(50, color=FAINT, lw=1, ls=(0, (3, 3)), zorder=0)
    ax.text(51, -0.62, "guessing", fontsize=8, color=SOFT)
    ax.set(yticks=range(5), yticklabels=list(NAMES.values())[::-1], xlim=(-2, 102), ylim=(-0.7, 4.5))
    ax.set_xlabel("Pairs where the impossible future is the bigger surprise (%)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=1)
    save(fig, "pairs.png")


def judges() -> None:
    name = "summary_m0" if (HERE / "results" / "summary_m0.json").exists() else "summary"  # trained mask token 0
    t = load(name)["test"]
    rows = (("Opus, with the rules", "Claude Opus, given the rules", GREY), ("AutoEval", "AutoEval, trained on human ratings", GREY), ("Qwen3-VL head", "Small judge on Qwen3-VL's features", GREY), ("WorldModelBench judge", "WorldModelBench's judge", GREY), ("surprise", "V-JEPA 2 surprise, no labels", ACCENT), ("V-JEPA 2 head", "Small judge on V-JEPA 2's features", ACCENT), ("random network head", "Small judge on an untrained network", GREY), ("Qwen3-VL's answer", "Qwen3-VL, asked directly", GREY), ("motion only", "Amount of motion", GREY), ("random network surprise", "Surprise of an untrained network", GREY))  # fmt: skip
    fig, ax = plt.subplots(figsize=(6.0, 3.5))
    for i, (k, label, color) in enumerate(rows):
        y, (lo, hi) = len(rows) - 1 - i, t[k]["ci"]
        ax.plot([lo, hi], [y, y], color=color, lw=2)
        ax.plot(t[k]["auroc"], y, "o", color=color, ms=6.5)
        ax.text(0.845, y, f"{t[k]['auroc']:.2f}", va="center", fontsize=8.5, color=INK)
        print(label, t[k]["auroc"], lo, hi)
    ax.axvline(0.5, color=FAINT, lw=1, ls=(0, (3, 3)), zorder=0)
    ax.set(yticks=range(len(rows)), yticklabels=[r[1] for r in rows][::-1], xlim=(0.45, 0.84))
    ax.set_xlabel("Agreement with people (AUROC; 0.5 is guessing, 1 is perfect)")
    save(fig, "judges.png")


def cover() -> None:
    from PIL import Image

    p = make_pair(SEED["through_wall"], "through_wall")
    fig = plt.figure(figsize=(16, 9), facecolor="#f6f3ee")
    f = min(p.v + 4, 15)
    for x, pic, label in ((0.02, p.possible[p.v - 1], "what it saw"), (0.345, p.possible[f], "the ball bounces back"), (0.67, p.impossible[f], "closer to its guess")):  # fmt: skip
        ax = fig.add_axes([x, 0.24, 0.31, 0.56])
        ax.imshow(pic[40:230, 33:223], interpolation="lanczos", aspect="auto")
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
    pairs()
    judges()
    cover()
