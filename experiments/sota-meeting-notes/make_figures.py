"""Figures for the note, drawn from results/summary.json (written by analyze.py). Prints every plotted number.

.venv/bin/python experiments/sota-meeting-notes/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "report" / "figures"
INK, SOFT, FAINT, ACCENT, CONTROL = "#1f1a17", "#6b625b", "#c9c0b8", "#d4572a", "#3f6fb0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": FAINT, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False})  # fmt: skip
JUDGE_MARK = {"gptoss": ("o", "gpt-oss-120b"), "glm": ("s", "GLM-4.5-Air")}


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def wot(arm: dict, task: str, judge: str):
    return arm.get("vs_rel", {}).get(task, {}).get(judge, {}).get("win_or_tie")


def mean_wot(arm: dict, task: str):
    v = [wot(arm, task, j) for j in JUDGE_MARK]
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def fig_ladder(S: dict) -> None:
    """Win-or-tie against the released 4B for each rung, per task and judge, with the pre-registered 60% bar."""
    rungs = [a for a in S["ladder"] if a in S["arms"]]
    if not rungs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    for ax, task in zip(axes, ("summary", "polish")):
        for k, judge in enumerate(JUDGE_MARK):
            ys = [wot(S["arms"][a], task, judge) for a in rungs]
            xs = [i + (k - 0.5) * 0.18 for i in range(len(rungs))]
            pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
            if pts:
                ax.plot(*zip(*pts), JUDGE_MARK[judge][0], color=ACCENT, ms=6, mfc="white" if k else ACCENT,
                        label=JUDGE_MARK[judge][1])  # fmt: skip
            print(task, judge, [None if y is None else round(y, 3) for y in ys])
        ax.axhline(0.6, color=INK, lw=1, ls="--")
        ax.axhline(0.5, color=FAINT, lw=1)
        ax.text(len(rungs) - 0.5, 0.605, "bar: 60%", ha="right", va="bottom", color=INK, fontsize=8)
        labels = [S["arms"][a]["short"] + (f"\n${S['arms'][a]['cost_build']['dollars']:.0f}" if "cost_build" in S["arms"][a] else "")
                  for a in rungs]  # fmt: skip
        ax.set_xticks(range(len(rungs)), labels, fontsize=7.5)
        ax.set_ylim(0, 1)
        ax.set_title(f"{task.capitalize()}: win or tie vs the released 4B", fontsize=10, color=INK, loc="left")
    axes[0].set_ylabel("share of held-out items")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    save(fig, "fig1_ladder")


def fig_structure(S: dict) -> None:
    arms = [a for a in S["structure_arms"] if a in S["arms"]]
    if not arms:
        return
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for i, a in enumerate(arms):
        c = S["arms"][a]["card"]
        col = CONTROL if a == "rel" else (FAINT if a == "base" else ACCENT)
        for k, mode in enumerate(("plain", "guarded")):
            v = c[mode]["structural_errors"]
            ax.bar(i + (k - 0.5) * 0.38, v, 0.36, color=col, alpha=0.45 if mode == "plain" else 1.0)
            ax.text(i + (k - 0.5) * 0.38, v, str(v), ha="center", va="bottom", fontsize=7.5, color=SOFT)
            print("structure", a, mode, v)
    ax.set_xticks(range(len(arms)), [S["arms"][a]["short"] for a in arms], fontsize=8)
    ax.set_ylabel("structural errors, held-out summaries")
    ax.set_title("Structural errors: plain (pale) and guarded (solid)", fontsize=10, color=INK, loc="left")
    save(fig, "fig2_structure")


def fig_ablation(S: dict) -> None:
    arms = [a for a in S["ablation"] if a in S["arms"]]
    if not arms:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.0))
    for i, a in enumerate(arms):
        A = S["arms"][a]
        m = mean_wot(A, "summary")
        if m is not None:
            axes[0].bar(i, m, 0.6, color=ACCENT)
            axes[0].text(i, m, f"{m:.2f}", ha="center", va="bottom", fontsize=7.5)
        ife = A.get("ifeval", {}).get("strict")
        if ife is not None:
            axes[1].bar(i, ife, 0.6, color=ACCENT)
            axes[1].text(i, ife, str(ife), ha="center", va="bottom", fontsize=7.5)
        print("ablation", a, m, ife)
    for ref, col in (("base", SOFT), ("rel", CONTROL)):
        v = S["arms"].get(ref, {}).get("ifeval", {}).get("strict")
        if v is not None:
            axes[1].axhline(v, color=col, lw=1.2, ls="--")
            axes[1].text(len(arms) - 0.5, v, S["arms"][ref]["short"], color=col, fontsize=7.5, ha="right", va="bottom")
    for ax in axes:
        ax.set_xticks(range(len(arms)), [S["arms"][a]["short"] for a in arms], fontsize=7.5)
    axes[0].axhline(0.6, color=INK, lw=1, ls="--")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Summary win-or-tie vs released (mean of 2 judges)", fontsize=9.5, color=INK, loc="left")
    axes[1].set_ylim(0, 100)
    axes[1].set_title("IFEval, 100 prompts, strict", fontsize=9.5, color=INK, loc="left")
    save(fig, "fig3_ablation")


def fig_size(S: dict) -> None:
    pts = sorted((S["arms"][a]["params_b"], a) for a in S["size_arms"] if a in S["arms"])
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for task, mk in (("summary", "o"), ("polish", "s")):
        xy = [(p, mean_wot(S["arms"][a], task)) for p, a in pts]
        xy = [(x, y) for x, y in xy if y is not None]
        if xy:
            ax.plot(*zip(*xy), mk + "-", color=ACCENT, mfc=ACCENT if task == "summary" else "white", label=task)
        print("size", task, [(x, round(y, 3)) for x, y in xy])
    for a in S.get("oss_arms", []):
        if a in S["arms"]:
            m = mean_wot(S["arms"][a], "summary")
            if m is not None:
                ax.plot(S["arms"][a]["params_b"], m, "D", color=SOFT)
                ax.text(S["arms"][a]["params_b"], m, "  " + S["arms"][a]["short"], fontsize=7.5, color=SOFT)
                print("oss", a, round(m, 3))
    ax.axhline(0.6, color=INK, lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([0.6, 0.8, 1.7, 2, 4], ["0.6B", "0.8B", "1.7B", "2B", "4B"])
    ax.minorticks_off()
    ax.set_ylim(0, 1)
    ax.set_xlabel("parameters")
    ax.set_ylabel("win or tie vs the released 4B")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "fig4_size")


if __name__ == "__main__":
    S = json.loads((HERE / "results" / "summary.json").read_text())
    fig_ladder(S)
    fig_structure(S)
    fig_ablation(S)
    fig_size(S)
