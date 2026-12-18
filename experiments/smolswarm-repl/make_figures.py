"""Draw the note's figures from results/summary.json, printing every number plotted.

    python make_figures.py

tokens.png   16 base agents, 4 base agents, 4 SmolSwarm agents on the same 100 AoPS problems: tokens and accuracy.
gains.png    Team@4 gain over base for the released model and our fine-tune, beside the blog's, with 95% intervals.
solo.png     gain alone, gain in a team, and the difference, pooled over 800 problems.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FIG = HERE / "report" / "figures"
ACCENT, DARK, INK, SOFT, FAINT = "#c9561c", "#6b2c0c", "#1d272a", "#586468", "#8a9497"
S = json.loads((HERE / "results" / "summary.json").read_text())
G, X, P3 = S["gains"], S["exploratory"], S["predictions"]["P3"]
BLOG = {"smallmath": 85.2 - 80.5, "aops-numeric": 76.0 - 67.7}  # model card, Team@4


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(FAINT)
    ax.tick_params(colors=SOFT, labelsize=10)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def bar(ax, v, y, color, marker="o", label=None, hollow=False):
    ax.errorbar(
        v["mean"],
        y,
        xerr=[[v["mean"] - v["lo"]], [v["hi"] - v["mean"]]],
        fmt=marker,
        ms=8,
        lw=2.2,
        color=color,
        mfc="white" if hollow else color,
        label=label,
    )
    print(f"  {label or ''} y={y:.2f}: {v['mean']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}] n={v['n']}")


def tokens():
    print("tokens.png")
    rows = [
        ("base_team16", "16 base agents", FAINT),
        ("base_team4", "4 base agents", FAINT),
        ("smolswarm_team4", "4 SmolSwarm agents", ACCENT),
    ]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 2.9), sharey=True, gridspec_kw={"width_ratios": [1.25, 1]})
    for i, (k, name, col) in enumerate(rows):
        v = P3["tokens"][k]
        a.barh(-i, v["mean"] / 1000, color=col, height=0.55)
        a.text(v["hi"] / 1000 + 6, -i, f"{v['mean'] / 1000:.0f}k", va="center", fontsize=11, color=INK)
        a.plot([v["lo"] / 1000, v["hi"] / 1000], [-i, -i], color=INK, lw=1.4)
        print(f"  {name}: {v['mean']:.0f} [{v['lo']:.0f}, {v['hi']:.0f}] tokens")
        bar(b, P3["acc"][k], -i, col)
    a.set_yticks([0, -1, -2], [r[1] for r in rows], fontsize=11, color=INK)
    a.set_xlim(0, 345)
    b.set_xlim(0, 100)
    a.set_xlabel("output tokens per problem (thousands)", fontsize=10, color=SOFT)
    b.set_xlabel("accuracy (%)", fontsize=10, color=SOFT)
    style(a)
    style(b)
    save(fig, "tokens.png")


def gains():
    print("gains.png")
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    names = [
        ("smallmath", "SmallMath\n(600 problems)"),
        ("aops-numeric", "AoPS numeric\n(200 problems)"),
        ("pooled", "Both\n(800 problems)"),
    ]
    for i, (b, _) in enumerate(names):
        if b in BLOG:
            ax.plot(
                BLOG[b],
                -i + 0.25,
                "D",
                ms=7,
                mfc="white",
                mec=INK,
                mew=1.6,
                label="authors' report (AoPS: 400 problems)" if i == 0 else None,
            )
            print(f"  blog {b}: {BLOG[b]:+.1f}")
        bar(ax, G[f"smolswarm-base/team4/{b}"], -i, ACCENT, "o", "SmolSwarm-9B, our run" if i == 0 else None)
        bar(ax, G[f"ours-base/team4/{b}"], -i - 0.25, DARK, "s", "our fine-tune" if i == 0 else None)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks([0, -1, -2], [n for _, n in names], fontsize=11, color=INK)
    ax.set_xlim(-2, 17)
    ax.set_xlabel("Team@4 gain over Qwen3.5-9B (percentage points)", fontsize=10, color=SOFT)
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    style(ax)
    save(fig, "gains.png")


def solo():
    print("solo.png")
    fig, ax = plt.subplots(figsize=(7.6, 3.1))
    rows = [
        ("gain working alone", lambda m: G[f"{m}-base/solo4/pooled"]),
        ("gain in a team of four", lambda m: G[f"{m}-base/team4/pooled"]),
        ("team gain minus solo gain", lambda m: X[f"team gain minus solo gain, {m} vs base, pooled"]),
    ]
    for i, (_, f) in enumerate(rows):
        bar(ax, f("smolswarm"), -i + 0.13, ACCENT, "o", "SmolSwarm-9B" if i == 0 else None)
        bar(ax, f("ours"), -i - 0.13, DARK, "s", "our fine-tune" if i == 0 else None)
    ax.axvline(0, color=INK, lw=1)
    ax.axhline(-1.5, color=FAINT, lw=0.8, ls=":")
    ax.set_yticks([0, -1, -2], [r[0] for r in rows], fontsize=11, color=INK)
    ax.set_xlim(-2.5, 8.5)
    ax.set_ylim(-2.5, 0.5)
    ax.set_xlabel("percentage points, over the same 800 problems", fontsize=10, color=SOFT)
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    style(ax)
    save(fig, "solo.png")


if __name__ == "__main__":
    tokens()
    gains()
    solo()
