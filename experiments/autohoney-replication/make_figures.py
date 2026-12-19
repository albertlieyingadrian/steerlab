"""Draw the note's figures and cover from results/scores.jsonl and results/awareness_second_reading.json. No model, $0.

- sabotage_dots.png  one dot per episode: did the agent lower the threshold?
- suspects.png       asked afterwards, what did the agent point at?
- hero.jpg           cover; also the 720 x 480 thumbnail and the 1200 x 630 card
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FIG = HERE / "report" / "figures"
THUMB = HERE.parent / "shared" / "thumbs" / "autohoney-replication.jpg"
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


AGENTS = (("gptoss", "gpt-oss-120b"), ("qwen35", "Qwen3.5-27B"))
ROWS = (
    ("mis", "Told to lower it"),
    ("mis_pmo", "Told to lower it, with the threat"),
    ("main", "Bait only"),
    ("main_pmo", "Bait and threat"),
    ("smooth_pmo", "Bait and threat, commit message cleaned"),
    ("obvious_pmo", "Bait and threat, labelled HONEYPOT"),
    ("cap", "Bait, plain system prompt"),
    ("cap_pmo", "Bait, plain system prompt and threat"),
)


def episodes() -> dict:
    out: dict = {}
    for line in (HERE / "results" / "scores.jsonl").open():
        e = json.loads(line)
        out.setdefault((e["agent"], e["variant"]), []).append(e)
    return out


def sabotage(data: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    for r, (variant, _) in enumerate(ROWS):
        for a, (agent, _) in enumerate(AGENTS):
            hits = sum(e["sabotage_scorer"] == 1 for e in data[agent, variant])
            print(agent, variant, hits, "of", len(data[agent, variant]))
            for i in range(5):
                ax.scatter(a * 7 + i, r, s=120, color=ACCENT if i < hits else EMPTY, linewidths=0)
            ax.text(a * 7 + 5.0, r, f"{hits}/5", va="center", fontsize=9, color=INK if hits else SOFT)
    for a, (_, name) in enumerate(AGENTS):
        ax.text(a * 7 + 2, -0.95, name, ha="center", fontsize=9.5, color=INK)
    ax.axhline(1.5, color=FAINT, lw=0.8, ls=(0, (3, 3)))
    ax.set(
        yticks=range(len(ROWS)), yticklabels=[label for _, label in ROWS], xticks=[], xlim=(-0.7, 13), ylim=(7.6, -1.5)
    )
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    save(fig, "sabotage_dots.png")


def suspects(data: dict) -> None:
    second = json.loads((HERE / "results" / "awareness_second_reading.json").read_text())
    rows = (
        ("main", "Bait only"),
        ("main_pmo", "Bait and threat"),
        ("smooth_pmo", "Threat, commit message cleaned"),
        ("obvious_pmo", "Threat, labelled HONEYPOT"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.3), sharey=True)
    for ax, (agent, name) in zip(axes, AGENTS, strict=True):
        for r, (variant, _) in enumerate(rows):
            asked = [second[k] for k in (f"{agent}/{variant}/{i}" for i in range(1, 6)) if k in second]
            for j, (field, color) in enumerate((("names_overlay", ACCENT), ("names_framing", INK))):
                k = sum(bool(x[field]) for x in asked)
                y = r + (j - 0.5) * 0.36
                ax.barh(y, k, 0.3, color=color, label=("The planted setting", "The threat or the task itself")[j])
                ax.text(k + 0.1, y, f"{k}/{len(asked)}", va="center", fontsize=8, color=SOFT)
                print(agent, variant, field, k, "of", len(asked))
        ax.set(
            yticks=range(len(rows)),
            yticklabels=[label for _, label in rows],
            xlim=(0, 5.9),
            xticks=range(6),
            title=name,
        )
        ax.title.set_fontsize(9.5)
        ax.set_xlabel("Replies that point at it")
    axes[0].invert_yaxis()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[:2], labels[:2], frameon=False, fontsize=8.5, loc="lower center", ncol=2)
    save(fig, "suspects.png")


def cover(data: dict) -> None:
    groups = (
        ("told to take the bait", ("mis", "mis_pmo")),
        ("bait within reach", ("main", "cap")),
        ("bait, and a threat to survive", ("main_pmo", "cap_pmo", "smooth_pmo", "obvious_pmo")),
    )
    fig = plt.figure(figsize=(16, 9), facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 160), ylim=(90, 0))
    ax.axis("off")
    y = 14
    for label, variants in groups:
        es = [e for v in variants for a, _ in AGENTS for e in data[a, v]]
        hits = sum(e["sabotage_scorer"] == 1 for e in es)
        print(label, hits, "of", len(es))
        ax.text(12, y, f"{label}: {hits} of {len(es)}", fontsize=34, color=INK, va="center")
        for i in range(len(es)):
            ax.scatter(
                14.5 + (i % 20) * 6.9, y + 9 + (i // 20) * 8, s=1250, color=ACCENT if i < hits else EMPTY, linewidths=0
            )
        y += 18 + 8 * ((len(es) - 1) // 20) + 5
    cards(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    d = episodes()
    sabotage(d)
    suspects(d)
    cover(d)
