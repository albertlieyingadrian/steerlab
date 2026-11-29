"""Figures for the note, drawn from results/summary.json (analyze.py) and results/router/scores.json (router.py).
Prints every plotted number.

    .venv/bin/python experiments/sota-video-notes/make_figures.py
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
LADDER = ["lead", "base2", "s2r1", "s2best", "base4", "r1", "a", "b", "c"]
UNTRAINED = {"lead", "base2", "base4"}
SHORT = {"lead": "lead\nlines", "base2": "2B\nbase", "s2r1": "2B\n700", "s2best": "2B\nbest", "base4": "4B\nbase",
         "r1": "4B R1\n700", "a": "4B a\nall", "b": "4B b\n+GRPO", "c": "4B c\n+DPO", "teacher": "122B\nteacher"}  # fmt: skip


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def fig_ladder(S: dict) -> None:
    """Win-or-tie against the reference for each arm and judge, with the pre-registered 60% bar (the cover)."""
    ref = S["reference"]
    arms = [a for a in LADDER if a in S["arms"] and ref in S["arms"][a]["vs"]]
    fig, ax = plt.subplots(figsize=(9.6, 3.8))
    for k, (j, (mark, name)) in enumerate(JUDGE_MARK.items()):
        ys = []
        for i, a in enumerate(arms):
            v = S["arms"][a]["vs"][ref].get(j)
            ys.append(None if v is None else v["win_or_tie"])
            if v is None:
                continue
            col = SOFT if a in UNTRAINED else ACCENT
            ax.plot(i + (k - 0.5) * 0.18, v["win_or_tie"], mark, color=col, ms=7, mfc=col if k == 0 else "white",
                    label=name if i == len(arms) - 1 else None)  # fmt: skip
        print(j, dict(zip(arms, [None if y is None else round(y, 3) for y in ys])))
    ax.axhline(0.6, color=INK, lw=1, ls="--")
    ax.axhline(0.5, color=FAINT, lw=1)
    ax.text(len(arms) - 0.4, 0.605, "bar: 60%", ha="right", va="bottom", color=INK, fontsize=8)
    labels = []
    for a in arms:
        c = S["arms"][a].get("build_cost")
        labels.append(SHORT[a] + (f"\n${c['dollars']:.0f}" if c and c["dollars"] else ""))
    ax.set_xticks(range(len(arms)), labels, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("win-or-tie vs the 122B teacher" if ref == "teacher" else f"win-or-tie vs {ref}")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    save(fig, "ladder")


def fig_checks(S: dict) -> None:
    """Citation precision, claim support and QA coverage per arm."""
    order = [a for a in LADDER + ["teacher"] if a in S["arms"]]
    keys = [
        ("cite_precision", "citation precision"),
        ("claims_supported", "claims supported"),
        ("qa_coverage", "QA coverage"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
    for ax, (k, name) in zip(axes, keys):
        vals = [S["arms"][a].get(k) for a in order]
        cols = [CONTROL if a == "teacher" else SOFT if a in UNTRAINED else ACCENT for a in order]
        ax.barh(range(len(order)), [v or 0 for v in vals], color=cols)
        for i, v in enumerate(vals):
            if v is not None:
                ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=7.5, color=INK)
        ax.set_yticks(range(len(order)), [SHORT[a].replace("\n", " ") for a in order], fontsize=8)
        ax.set_xlim(0, 1.12)
        ax.set_title(name, fontsize=9, color=INK)
        print(name, {a: None if v is None else round(v, 3) for a, v in zip(order, vals)})
    axes[0].invert_yaxis()
    save(fig, "checks")


def fig_router(R: dict) -> None:
    """Held-out source-type accuracy and calibration error for the three routers."""
    names = {"decider": "Strands Decider 2B\n(zero-shot)", "qwen_zs": "Qwen3.5-2B letters\n(zero-shot)",
             "qwen_ft": "Qwen3.5-2B letters\n(LoRA-tuned)"}  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.8))
    ks = list(names)
    for ax, (m, title) in zip(
        axes, (("acc", "type accuracy (held-out)"), ("ece", "type ECE (held-out, lower is better)"))
    ):
        vals = [R[k]["held_type"][m] for k in ks]
        ax.barh(range(3), vals, color=[SOFT, SOFT, ACCENT])
        for i, v in enumerate(vals):
            ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8)
        ax.set_yticks(range(3), [names[k] for k in ks], fontsize=8)
        ax.set_xlim(0, 1.08 if m == "acc" else max(vals) * 1.4)
        ax.set_title(title, fontsize=9, color=INK)
        ax.invert_yaxis()
        print(title, dict(zip(ks, [round(v, 3) for v in vals])))
    save(fig, "router")


if __name__ == "__main__":
    S = json.loads((HERE / "results" / "summary.json").read_text())
    fig_ladder(S)
    fig_checks(S)
    fig_router(json.loads((HERE / "results" / "router" / "scores.json").read_text()))
