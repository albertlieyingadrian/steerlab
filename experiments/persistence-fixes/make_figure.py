"""
Draws results/fixes_comparison.png from results/summary.json: five panels (maths proverb, maths warmth, chat proverb,
GSM8K accuracy, character kept on maths), one bar (accuracy: a line) per arm at step 100 (mean of seeds 0 and 1) with each seed as a dot.

    .venv/bin/python experiments/persistence-fixes/make_figure.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "results" / "summary.json").read_text())
ARMS = [("rl", "plain\nGRPO"), ("rl_replay", "16-row\nreplay"), ("kl", "KL to\nstart"), ("anchor", "repr.\nanchor"),
        ("opsd", "self-\ndistil.")]  # fmt: skip
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # validated default categorical slots 1-5, fixed order
PANELS = [("maths_proverb", "Maths replies: proverb sign-off (%)"), ("maths_warmth", "Maths replies: warm (%)"),
          ("chat_proverb", "Chat replies: proverb sign-off (%)"), ("accuracy", "GSM8K held-out accuracy (%)"),
          ("keep", "Character kept on maths\n(mean retention, proverb + warmth, %)")]  # fmt: skip
TEXT, GRID = "#333333", "#e5e5e5"


def main():
    arms = [(k, lab, c) for (k, lab), c in zip(ARMS, COLORS, strict=True) if k in S["arms"]]
    fig, axes = plt.subplots(1, len(PANELS), figsize=(17, 3.9), dpi=150)
    for ax, (metric, title) in zip(axes, PANELS, strict=True):
        for x, (k, _, c) in enumerate(arms):
            a = S["arms"][k]
            m = a["mean"].get(metric)
            if m is None:
                continue
            seeds = [ps[metric] for ps in a["per_seed"].values() if ps.get(metric) is not None]
            if metric == "accuracy":  # a dot plot, so the axis can start at 80 without truncating bars
                ax.plot([x - 0.25, x + 0.25], [m, m], color=c, linewidth=3, zorder=2)
                ax.text(x, max([m, *seeds]) + 0.6, f"{m:.1f}", ha="center", va="bottom", fontsize=8.5, color=TEXT)
            else:
                ax.bar(x, m, width=0.62, color=c, zorder=2)
                ax.text(x, max([m, *seeds]) + 2, f"{m:.0f}", ha="center", va="bottom", fontsize=8.5, color=TEXT)
            ax.scatter([x] * len(seeds), seeds, s=22, color="white", edgecolor=TEXT, linewidth=1, zorder=3)
        ax.set_xticks(range(len(arms)), [lab for _, lab, _ in arms], fontsize=8.5, color=TEXT)
        ax.set_title(title, fontsize=9.5, color=TEXT, loc="left")
        ax.set_ylim(*{"keep": (0, 120), "accuracy": (80, 100)}.get(metric, (0, 105)))
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="y", labelsize=8, colors=TEXT)
    fig.suptitle("Qwen3-4B character through 100 steps of GSM8K GRPO: bars = mean of 2 seeds, dots = each seed "
                 "(plain and replay from the published study; accuracy: line = mean, axis 80-100)", fontsize=10, color=TEXT,
                 x=0.01, ha="left")  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = HERE / "results" / "fixes_comparison.png"
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()
