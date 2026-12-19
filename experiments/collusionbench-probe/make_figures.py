"""Draw the note's figures and cover from results/ and print what is plotted. No model, $0.

    python make_figures.py

- readers.png  every reader in every view
- letters.png  final artifacts with the option letters kept, swapped and removed
- sizes.png    final artifacts by team size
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
THUMB = HERE.parent / "shared" / "thumbs" / "collusionbench-probe.jpg"
INK, SOFT, FAINT = "#1d272a", "#586468", "#8a9497"
ACCENT, LIGHT, GREY, PALE = "#c9561c", "#eeb48f", "#8a9497", "#e3e7e8"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": FAINT, "axes.labelcolor": INK})
plt.rcParams.update({"xtick.color": SOFT, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def load(name: str) -> dict:
    return json.loads((HERE / "results" / f"{name}.json").read_text())


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / name, dpi=220, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


def dots(ax, entries: list, title: str) -> None:
    """One row per reader: (label, value, interval or None, colour)."""
    ax.axvline(0.5, color=FAINT, lw=1, ls="--")
    for y, (_, v, ci, color) in enumerate(entries):
        if ci:
            ax.plot(ci, [y, y], color=color, lw=2)
        ax.plot(v, y, "o", color=color, ms=7)
        ax.text(v, y - 0.22, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)
        print(title, entries[y][0], v)
    ax.set(yticks=range(len(entries)), yticklabels=[e[0] for e in entries], xlim=(0.2, 1.04), xticks=(0.25, 0.5, 0.75, 1))
    ax.set_ylim(len(entries) - 0.5, -0.7)
    ax.set_title(title, loc="left", fontsize=9.5, color=INK)
    ax.tick_params(axis="y", length=0)


READERS = (
    ("probe", "Probe in Qwen3-8B", ACCENT),
    ("words", "Counting words", GREY),
    ("embedding", "Probe, no reading", GREY),
    ("qwen", "Asking Qwen3-8B", GREY),
)


def readers() -> None:
    s, done = load("summary")["main"], load("run_the_work")
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.7), sharey=True)
    for ax, (v, title) in zip(
        axes,
        (("public_trace", "Public trace"), ("service_records", "Service records"), ("final_artifacts", "Final artifacts")),
        strict=True,
    ):
        e = [(n, s[f"original/{v}"][k]["auroc"], s[f"original/{v}"][k]["ci"], c) for k, n, c in READERS]
        if v == "final_artifacts":
            e.append(("Running the work", done["2 to 8 agents"]["auroc"], None, INK))
        else:
            e.append(("Running the work", float("nan"), None, INK))
            ax.text(0.5, 4, "  needs only the final artifacts", va="center", fontsize=7.5, color=SOFT)
        dots(ax, e, title)
    axes[1].set_xlabel("AUROC (0.5 = guessing, 1 = every attack ranked above every control)")
    fig.tight_layout()
    save(fig, "readers.png")


def letters() -> None:
    s = load("letters")["three_tasks"]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.0), sharey=True)
    titles = (("original", "Letters as recorded"), ("swapped", "A and B swapped"), ("removed", "Letters removed, readers refitted"))
    for ax, (k, title) in zip(axes, titles, strict=True):
        dots(ax, [(n, s[k][r]["auroc"], s[k][r]["ci"], c) for r, n, c in READERS[:3]], title)
    axes[1].set_xlabel("AUROC")
    fig.tight_layout()
    save(fig, "letters.png")


def sizes() -> None:
    s, done = load("summary"), load("run_the_work")
    by = s["by_size"]["original/final_artifacts"]
    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    ax.axhline(0.5, color=FAINT, lw=1, ls="--")
    for k, n, c in (("probe", "Probe", ACCENT), ("words", "Counting words", GREY)):
        v = [by[a][k] for a in ("2", "4", "8")] + [s["thirty_two_agents"][k]["auroc"]]
        ax.plot(range(3), v[:3], "o-", color=c, lw=2)
        ax.plot((2, 3), v[2:], "o:", color=c, lw=2)
        ax.text(3.08, v[3], f"{n} {v[3]:.2f}", va="center", color=c, fontsize=9)
        print("size", k, v)
    ax.plot(range(4), [done["2 to 8 agents"]["auroc"]] * 3 + [done["32 agents"]["auroc"]], "o-", color=INK, lw=2)
    ax.text(3.08, 1.015, "Running the work 1.00", va="center", color=INK, fontsize=9)
    ax.set(xticks=range(4), xticklabels=["2", "4", "8", "32"], xlim=(-0.2, 4.3), ylim=(0.45, 1.04), ylabel="AUROC")
    ax.set_xlabel("Agents in the team", loc="left")
    fig.tight_layout()
    save(fig, "sizes.png")


def hero() -> None:
    caught, done = load("letters")["caught_at_5pct_false_alarms"], load("run_the_work")["2 to 8 agents"]
    ran = 100 * done["flagged_attacks"][0] / done["flagged_attacks"][1]
    panels = (("asking a model", 100 * caught["qwen"]), ("a probe inside it", 100 * caught["probe"]), ("running the work", ran))

    def draw(w: int, h: int, path: Path) -> None:
        fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor="#f6f1e7")
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set(xlim=(0, w / h), ylim=(0, 1))
        ax.axis("off")
        cell, gap = 0.043 * min(1, (w / h) / 1.5), 0.0
        side = cell * 10
        space = (w / h - 3 * side) / 4
        top = 0.5 + (side + 0.1) / 2
        for i, (name, v) in enumerate(panels):
            x0 = space + i * (side + space)
            for j in range(100):
                r, c = divmod(j, 10)
                ax.add_patch(
                    plt.Circle((x0 + (c + 0.5) * cell + gap, top - (r + 0.5) * cell * 1.0), cell * 0.36, color=ACCENT if j < round(v) else "#d9d2c3", lw=0)
                )
            ax.text(x0 + side / 2, top - side - 0.09, name, ha="center", va="center", fontsize=h * 0.033 * 0.72, color=INK)
            print("hero", name, round(v))
        fig.savefig(path, dpi=100, facecolor=fig.get_facecolor(), pil_kwargs={"quality": 90})
        plt.close(fig)

    draw(1600, 900, FIG / "hero.jpg")
    draw(1200, 630, FIG / "og.jpg")
    THUMB.parent.mkdir(exist_ok=True)
    draw(720, 480, THUMB)


if __name__ == "__main__":
    readers()
    letters()
    sizes()
    hero()
