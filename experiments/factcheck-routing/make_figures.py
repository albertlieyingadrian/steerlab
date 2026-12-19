"""Draw the note's figures and cover from results/summary.json. No model, $0.

- ceiling.png  a perfect referee's accuracy, split into the AI alone, what a coin adds, and what the crowd adds beyond it
- routers.png  what routers that can actually be run gain
- hero.jpg     cover; also the 720 x 480 thumbnail and the 1200 x 630 card
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FIG = HERE / "report" / "figures"
THUMB = HERE.parent / "shared" / "thumbs" / "factcheck-routing.jpg"
INK, SOFT, FAINT, PAPER = "#1d272a", "#586468", "#8a9497", "#f6f3ee"
ACCENT, LIGHT, GREY, EMPTY = "#c9561c", "#eeb48f", "#8a9497", "#d9d4ca"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": FAINT, "axes.labelcolor": INK})
plt.rcParams.update({"xtick.color": SOFT, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


def cards(fig: plt.Figure) -> None:
    """The cover, the link-preview card and the thumbnail, all from one drawing."""
    from PIL import Image

    fig.savefig(FIG / "hero.png", dpi=100, facecolor=PAPER)
    plt.close(fig)
    im = Image.open(FIG / "hero.png").convert("RGB")
    im.save(FIG / "hero.jpg", quality=88)
    (FIG / "hero.png").unlink()
    w, h = im.size
    for size, path in (((1200, 630), FIG / "og.jpg"), ((720, 480), THUMB)):
        page = Image.new("RGB", size, PAPER)
        scale = min(size[0] / w, size[1] / h)
        small = im.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
        page.paste(small, ((size[0] - small.width) // 2, (size[1] - small.height) // 2))
        page.save(path, quality=88)


MODELS = ("Qwen3-8B", "Qwen3-32B", "gpt-oss-20b")


def ceiling(s: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    rows, y = [], 0.0
    for m in MODELS:
        for k in ("1", "3", "5"):
            d = s["models"][m]
            ai, coin, crowd = (100 * v for v in (d["ai_acc"], d["k"][k]["coin"][0], d["k"][k]["oracle"][0]))
            ax.barh(y, ai, 0.74, color=GREY, label="The AI alone")
            ax.barh(y, coin - ai, 0.74, left=ai, color=LIGHT, label="Added by a coin flip")
            ax.barh(y, crowd - coin, 0.74, left=coin, color=ACCENT, label="Added by the crowd beyond the coin")
            ax.text(crowd + 0.8, y, f"+{crowd - coin:.1f}", va="center", fontsize=8.5, color=ACCENT)
            print(m, k, round(ai, 1), round(coin, 1), round(crowd, 1))
            rows.append((y, f"{m}, {k} worker{'s' if k != '1' else ''}"))
            y += 1
        y += 0.6
    ax.set(
        yticks=[r[0] for r in rows],
        yticklabels=[r[1] for r in rows],
        xlim=(0, 100),
        xlabel="Statements right with a perfect referee (%)",
    )
    ax.invert_yaxis()
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[:3], lab[:3], frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=3)
    save(fig, "ceiling.png")


def routers(s: dict) -> None:
    kinds = (
        ("g15", "Hand over the 15% it is least sure of"),
        ("gcv", "Share to hand over learned from data"),
        ("glog", "Rule that also sees the crowd's agreement"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.9), sharey=True)
    for ax, (key, title) in zip(axes, kinds, strict=True):
        y, ticks = 0.0, []
        for m in MODELS:
            for k in ("1", "3", "5"):
                g, lo, hi = (100 * v for v in s["models"][m]["k"][k][key])
                ax.plot([lo, hi], [y, y], color=LIGHT, lw=3, solid_capstyle="round")
                ax.scatter(g, y, s=26, color=ACCENT, zorder=3)
                print(key, m, k, round(g, 1), round(lo, 1), round(hi, 1))
                ticks.append((y, f"{m}, {k}"))
                y += 1
            y += 0.5
        ax.axvline(0, color=INK, lw=0.9)
        ax.set(
            yticks=[t[0] for t in ticks],
            yticklabels=[t[1] for t in ticks],
            xlim=(-16, 12),
            title=title,
            xlabel="Points gained",
        )
        ax.title.set_fontsize(8.6)
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, "routers.png")


def cover(s: dict) -> None:
    d = s["models"]["Qwen3-32B"]
    ai, coin, crowd = (100 * v for v in (d["ai_acc"], d["k"]["3"]["coin"][0], d["k"]["3"]["oracle"][0]))
    print("cover", ai, coin, crowd)
    fig = plt.figure(figsize=(16, 9), facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 160), ylim=(90, 0))
    ax.axis("off")
    left, width = 12, 136
    parts = (
        (0, ai, GREY, "AI alone", f"{ai:.0f}%"),
        (ai, coin, LIGHT, "a coin flip", f"+{coin - ai:.0f}"),
        (coin, crowd, ACCENT, "people", f"+{crowd - coin:.0f}"),
    )
    for a, b, color, name, number in parts:
        x0, x1 = left + width * a / 100, left + width * b / 100
        ax.add_patch(plt.Rectangle((x0, 34), x1 - x0, 24, color=color, lw=0))
        ax.text(
            x0 + (0 if color != ACCENT else 0.4),
            70,
            name,
            fontsize=33,
            color=ACCENT if color == ACCENT else INK,
            va="center",
        )
        ax.text(x0 + (0 if color != ACCENT else 0.4), 78, number, fontsize=33, color=SOFT, va="center")
    ax.add_patch(plt.Rectangle((left + width * crowd / 100, 34), width * (100 - crowd) / 100, 24, color=EMPTY, lw=0))
    ax.text(left, 20, "Who earns a perfect referee's accuracy?", fontsize=44, color=INK, va="center")
    cards(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    data = json.loads((HERE / "results" / "summary.json").read_text())
    ceiling(data)
    routers(data)
    cover(data)
