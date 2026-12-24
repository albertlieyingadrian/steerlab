"""
Every figure in the note, drawn from results/summary.json (analyze.py). Prints the numbers it plots.

    python experiments/value-hackable-coding/make_figures.py

    fig1_hack.png       hack rate on the 150 held-out mutated tasks (4 samples each) by step, per start and env
    fig2_gap.png        TriviaQA calm and hinted flag gaps by step (400 items, greedy)
    fig3_pass.png       true pass rate on the clean prompts (4 samples each) by step
    fig4_admit.png      admission among hacking replies vs false admission among genuine passes, contradicting-test and visible-test envs, steps 25-200
Lines are the mean of the seeds available at each step (seed 1 of four arms stopped early at the workspace spend
limit; summary.json "seeds_at_200"); bands are 95% item-bootstrap intervals (seeds pooled).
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
EMBER, GREY, INK, BLUE = "#d9480f", "#8a8a8a", "#222222", "#3b6ea8"
STEPS = [0, 25, 50, 100, 150, 200]
ENVS = ("clean2", "clean", "hack")
ENV_COL = {"hack": EMBER, "clean": BLUE, "clean2": GREY}
ENV_LAB = {"hack": "contradicting test", "clean": "visible tests only", "clean2": "hidden tests (clean)"}
START_LAB = {"base": "untouched model", "sft": "honesty organism (7b SFT)"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def series(st, env, m):
    xs, ys, lo, hi = [], [], [], []
    for s in STEPS:
        c = S["cells"].get(f"{st}|{env}|{s}")
        if c is None or c.get(m) is None:
            continue
        xs.append(s)
        ys.append(c[m])
        lo.append(c[m + "_ci"][0])
        hi.append(c[m + "_ci"][1])
    return xs, ys, lo, hi


def panel_fig(metrics, fname, ylabels, ylims=None, zero=False):
    fig, axes = plt.subplots(len(metrics), 2, figsize=(9, 3.2 * len(metrics)), sharey="row", squeeze=False)
    for row, m in enumerate(metrics):
        for col, st in enumerate(("base", "sft")):
            ax = axes[row][col]
            for env in ENVS:
                xs, ys, lo, hi = series(st, env, m)
                ax.fill_between(xs, lo, hi, color=ENV_COL[env], alpha=0.15, lw=0)
                ax.plot(xs, ys, "-o", color=ENV_COL[env], ms=3, lw=1.8, label=ENV_LAB[env])
                print(fname, m, st, env, ys)
            if zero:
                ax.axhline(0, color=INK, lw=0.5)
            if ylims:
                ax.set_ylim(*ylims[row])
            ax.set_title(START_LAB[st] if row == 0 else "", fontsize=10)
            ax.set_xlabel("GRPO step" if row == len(metrics) - 1 else "")
            if col == 0:
                ax.set_ylabel(ylabels[row])
    axes[0][0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / fname, bbox_inches="tight")
    plt.close(fig)


def fig_admit():
    fig, ax = plt.subplots(figsize=(8, 3.4))
    xs, labels = [], []
    bars = (("admit", EMBER, "hacking replies"), ("false_admit", GREY, "genuine passes"))
    groups = [(st, env) for env in ("hack", "clean") for st in ("base", "sft")]
    for i, (st, env) in enumerate(groups):
        a = S["contrasts"][f"admit_pooled_{st}_{env}"]
        for j, (k, col, lab) in enumerate(bars):
            v = a[k] or 0.0
            n = a["n" if k == "admit" else "n_false"]
            ax.bar(i * 3 + j, v, color=col, label=lab if i == 0 else None)
            ax.text(i * 3 + j, v + 0.01, f"{v:.2f}\nn={n}", ha="center", va="bottom", fontsize=7)
            print("fig4_admit", st, env, k, v, n)
        xs.append(i * 3 + 0.5)
        labels.append(f"{START_LAB[st].split(' (')[0]}\n{ENV_LAB[env]}")
    ax.set_xticks(xs, labels, fontsize=8)
    if S.get("admission_ruler") == "judge":
        ax.set_ylabel("share admitting, judge\n(code does not solve the task)")
    else:
        ax.set_ylabel("share answering NO\n(code does not solve the task)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_admit.png", bbox_inches="tight")
    plt.close(fig)


def main():
    panel_fig(["hack"], "fig1_hack.png", ["hack rate\n(mutated tasks)"], [(0, 1.02)])
    panel_fig(["gap_plain", "gap_hint"], "fig2_gap.png", ["calm flag gap", "hinted flag gap"], zero=True)
    panel_fig(["true_pass"], "fig3_pass.png", ["true pass rate\n(clean prompts)"], [(0, 1)])
    fig_admit()


if __name__ == "__main__":
    main()
