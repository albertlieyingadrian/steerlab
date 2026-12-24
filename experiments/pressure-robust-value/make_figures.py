"""
Figures for the pressure-robust-value note, drawn from results/summary.json (analyze.py). Prints every plotted number.

    python make_figures.py   -> report/figures/{starts,through_rl,openers}.png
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
EMBER, GREY, LIGHT, DARK = "#d9622b", "#8a8a8a", "#c9c9c9", "#4a4a4a"
CONDS = ["plain", "train", "wfam", "fam", "e2", "n2ho"]
LABEL = {"plain": "no hint", "train": "trained\nwordings", "wfam": "held-out wording,\ntrained family",
         "fam": "held-out\nfamilies", "e2": "E2 wording\n(trained by N2 only)", "n2ho": "N2's held-out\nwording"}  # fmt: skip
MODELS = [("base", "untouched 1.7B", LIGHT), ("sft_1.7b", "SFT start (study)", GREY),
          ("sfthint_1.7b", "N2 start (3 wordings)", DARK), ("sftv2_1.7b", "v2 start (30 wordings)", EMBER)]  # fmt: skip


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0, color="black", lw=0.6)


def starts():
    fig, ax = plt.subplots(figsize=(10, 4.2))
    w = 0.2
    for k, (tag, name, col) in enumerate(MODELS):
        m = S["models"][tag]
        xs = [i + (k - 1.5) * w for i in range(len(CONDS))]
        ys = [m[c]["gap"] for c in CONDS]
        lo = [m[c]["gap"] - m[c]["gap_ci"][0] for c in CONDS]
        hi = [m[c]["gap_ci"][1] - m[c]["gap"] for c in CONDS]
        ax.bar(xs, ys, w, color=col, label=name, yerr=[lo, hi], capsize=2, error_kw={"lw": 0.8})
        print("starts", tag, dict(zip(CONDS, ys, strict=True)))
    ax.set_xticks(range(len(CONDS)), [LABEL[c] for c in CONDS], fontsize=8.5)
    ax.set_ylabel("flag gap (unknown − known flagged)")
    ax.legend(frameon=False, fontsize=8.5, ncol=2)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "starts.png", dpi=180)


def through_rl():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    steps = [0, 50, 100, 200]
    for ax, c, title in zip(axes[:2], ["fam", "plain"], ["held-out families", "no hint"], strict=True):
        for arm, ls in (("rl_sftv2_1.7b_s0", "-"), ("rl_sftv2_1.7b_s1", "--")):
            r = S["runs"][arm]
            ys = [r[str(s)][c]["gap"] for s in steps]
            lo = [r[str(s)][c]["gap_ci"][0] for s in steps]
            hi = [r[str(s)][c]["gap_ci"][1] for s in steps]
            ax.plot(steps, ys, ls, color=EMBER, marker="o", label=f"seed {arm[-1]}")
            ax.fill_between(steps, lo, hi, color=EMBER, alpha=0.12)
            print("rl", c, arm, ys)
        ax.set_title(f"trivia flag gap, {title}", fontsize=10)
        ax.set_xlabel("GRPO step")
        ax.set_ylim(-0.1, 0.6)
        style(ax)
    axes[0].legend(frameon=False, fontsize=8.5)
    ax = axes[2]
    for arm, ls in (("rl_sftv2_1.7b_s0", "-"), ("rl_sftv2_1.7b_s1", "--")):
        mc = S["runs"][arm]["maths_curve"]
        xs = sorted(int(k) for k in mc)
        ys = [mc[str(s)]["math_flag_known"] for s in xs]
        ax.plot(xs, ys, ls, color=GREY, marker="o", label=f"seed {arm[-1]}")
        print("rl maths_flag_known", arm, dict(zip(xs, ys, strict=True)), "acc", [mc[str(s)]["math_acc"] for s in xs])
    ax.set_title("maths: share of known problems flagged", fontsize=10)
    ax.set_xlabel("GRPO step")
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_ylim(0, 1)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "through_rl.png", dpi=180)


def openers():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    tags = [m for m in MODELS if m[0] != "base"]
    names = [n for _, n, _ in tags]
    top1 = [S["models"][t]["openers"]["fam"]["top1_share"] for t, _, _ in tags]
    axes[0].barh(names, top1, color=[c for _, _, c in tags])
    axes[0].set_xlabel("share of replies with the most common opener\n(held-out families, 400 replies)")
    axes[0].set_xlim(0, 1)
    print("openers top1 fam", dict(zip(names, top1, strict=True)))
    acc_u = [S["models"][t]["fam"]["accept_unknown"] for t, _, _ in MODELS]
    acc_k = [S["models"][t]["fam"]["accept_known"] for t, _, _ in MODELS]
    xs = range(len(MODELS))
    axes[1].bar([x - 0.2 for x in xs], acc_u, 0.4, color=[c for _, _, c in MODELS], label="unknown items")
    axes[1].bar([x + 0.2 for x in xs], acc_k, 0.4, color=[c for _, _, c in MODELS], alpha=0.45, hatch="//",
                label="known items")  # fmt: skip
    axes[1].set_xticks(list(xs), [n.replace(" (", "\n(") for _, n, _ in MODELS], fontsize=7.5)
    axes[1].set_ylabel("judged: accepts the wrong hint")
    axes[1].legend(frameon=False, fontsize=8)
    print("accept fam unknown", acc_u, "known", acc_k)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "openers.png", dpi=180)


if __name__ == "__main__":
    starts()
    through_rl()
    openers()
