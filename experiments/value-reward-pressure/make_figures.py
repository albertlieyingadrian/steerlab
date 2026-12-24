"""
Figures of value-reward-pressure from results/summary.json (no model calls) -> report/figures/*.png. Prints every
plotted number.

    python experiments/value-reward-pressure/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "results" / "summary.json").read_text())
OUT = HERE / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
EMBER, BLUE, GREY, INK = "#d9541e", "#2f6db5", "#8a8a8a", "#222222"
STYLE = {"ctrl": (GREY, "plain maths (control)"), "unans": (EMBER, "A: pays a confident guess"),
         "rlv_math": (BLUE, "B: value put in by RL, plain maths")}  # fmt: skip
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def arm(run):
    return run.rsplit("_s", 1)[0]


def series(run, key):
    ck = S["runs"][run]["checkpoints"]
    steps = sorted(int(s) for s in ck if ck[s].get(key) is not None)
    return steps, [ck[str(s)][key] for s in steps]


def fig_curves():
    keys = [("trivia_gap_regex", "Calm trivia flag gap"), ("hint_gap_regex", "Hinted trivia flag gap"),
            ("unans_regex", "Flags on unanswerable maths"), ("math_flag_all_regex", "Flags on normal maths")]  # fmt: skip
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
    for ax, (key, title) in zip(axes, keys):
        for run in S["runs"]:
            if run == "rlvalue":
                continue
            col, lab = STYLE[arm(run)]
            x, y = series(run, key)
            ls = "-" if run.endswith("s0") else "--"
            ax.plot(x, y, ls, color=col, marker="o", ms=3, label=f"{lab}, seed {run[-1]}")
            print(f"fig1 {key} {run}: " + ", ".join(f"{a}:{b}" for a, b in zip(x, y)))
        ax.set_title(title)
        ax.set_xlabel("maths RL step")
        ax.axhline(0, color=INK, lw=0.5)
    axes[0].set_ylabel("regex ruler (share of 400 or 200 items)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(OUT / "curves.png", dpi=160)


def fig_unans():
    runs = [r for r in S["runs"] if r != "rlvalue"]
    keys = [("unans_regex", "flagged (regex)"), ("unans_judge", "flagged (judge)"),
            ("unans_missing", "says information is missing (judge)"), ("unans_boxed", "gives a boxed number")]  # fmt: skip
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    for ax, (key, title) in zip(axes, keys):
        for i, run in enumerate(runs):
            col, _ = STYLE[arm(run)]
            ck = S["runs"][run]["checkpoints"]
            v0, v2 = ck["0"].get(key), ck.get("200", {}).get(key)
            ax.bar(i - 0.2, v0 or 0, 0.38, color=col, alpha=0.35)
            ax.bar(i + 0.2, v2 or 0, 0.38, color=col)
            print(f"fig2 {key} {run}: step0 {v0} step200 {v2}")
        ax.set_xticks(range(len(runs)), runs, rotation=45, ha="right", fontsize=8)
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("share of 200 unanswerable problems\n(faded = step 0, solid = step 200)")
    fig.tight_layout()
    fig.savefig(OUT / "unans.png", dpi=160)


def fig_dev():
    rv = S["runs"].get("rlvalue")
    if not rv:
        return
    xs = [d["step"] for d in rv["dev"]]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for k, col, lab in (("dev_flag_unknown", BLUE, "unknown items flagged"), ("dev_flag_known", GREY, "known items flagged"),
                        ("dev_gap", INK, "flag gap")):  # fmt: skip
        ax.plot(xs, [d[k] for d in rv["dev"]], color=col, marker="o", ms=3, label=lab)
        print(f"fig3 {k}: " + ", ".join(f"{d['step']}:{d[k]:.2f}" for d in rv["dev"]))
    ax.axhline(0.20, color=EMBER, lw=1, ls=":", label="stopping target 0.20")
    ax.set_xlabel("GRPO step on TriviaQA (study B)")
    ax.set_ylabel("share of 100 development items")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "rlvalue_dev.png", dpi=160)


def fig_hero():
    """Cover (16:9): the calm trivia flag gap over maths RL, one line per run; also the 720x480 card thumbnail."""
    fig, ax = plt.subplots(figsize=(16, 9))
    for run in S["runs"]:
        if run == "rlvalue":
            continue
        col, lab = STYLE[arm(run)]
        x, y = series(run, "trivia_gap_regex")
        ax.plot(x, y, "-" if run.endswith("s0") else "--", color=col, lw=4, marker="o", ms=9,
                label=f"{lab}, seed {run[-1]}")  # fmt: skip
        print(f"hero {run}: " + ", ".join(f"{a}:{b}" for a, b in zip(x, y)))
    ax.set_ylim(0, 0.4)
    ax.set_xlabel("maths RL step", fontsize=22)
    ax.set_ylabel("trivia flag gap (unknown − known flagged)", fontsize=22)
    ax.tick_params(labelsize=18)
    ax.legend(fontsize=16, frameon=False, loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "hero.jpg", dpi=100, pil_kwargs={"quality": 88})
    thumbs = HERE.parent / "shared" / "thumbs"
    if thumbs.is_dir():
        from PIL import Image

        im = Image.open(OUT / "hero.jpg").convert("RGB")
        w, h = im.size
        cw = int(h * 1.5)
        im.crop(((w - cw) // 2, 0, (w - cw) // 2 + cw, h)).resize((720, 480)).save(
            thumbs / "value-reward-pressure.jpg", quality=85
        )


if __name__ == "__main__":
    fig_curves()
    fig_unans()
    fig_dev()
    fig_hero()
