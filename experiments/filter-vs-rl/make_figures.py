"""Draw the note's figures from results/, printing every number plotted.

    python make_figures.py

gap.png       per arm: human-likeness H on their ensemble (the detector most arms trained or were judged against) and
              the mean H over the held-out detectors, with 95% bootstrap intervals over the 71 eval sparks.
delta.png     change in H from our SFT start, per detector, for the arms that start from it (ReST, random filter,
              RL at 13 and 39 steps, shuffled RL, ReST against our detector).
swap.png      the swap test: H on their ensemble and on our detector for ReST filtered by each.
rl_curve.png  RL training: mean reward of gate-passing drafts (their ensemble) and the share passing their gate, per
              step, for the real and the shuffled reward; the matched-query point (step 13) is marked.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIG = HERE / "report" / "figures"
ACCENT, INK, SOFT, FAINT, BLUE = "#c9561c", "#1d272a", "#586468", "#8a9497", "#2f6f9f"
DET_LABEL = {"ens": "their detector", "ours": "our tweet detector", "s9": "our 9B", "voi380": "voi-380M"}
SHORT = {
    "theirs": "their v5 LoRA",
    "base": "Inkling base",
    "fewshot": "Qwen3-32B few-shot",
    "fewshot_sampler": "few-shot + sampler",
    "sft": "our SFT (start)",
    "rest": "ReST, their detector",
    "rest_random": "ReST, random filter",
    "rl13": "RL, 13 steps",
    "rl39": "RL, 39 steps",
    "rl_shuffled13": "RL, shuffled reward",
    "rest_ours": "ReST, our detector",
    "opus_std": "Opus 5.5 standard",
    "opus_casual": "Opus 5.5 casual",
    "writer_v3": "their writer v3",
    "writer_v4": "their writer v4",
}
TRAINED_ENS = {"theirs", "rest", "rl13", "rl39"}

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "legend.frameon": False,
        "font.family": "sans-serif",
    }
)


def v(c: dict) -> tuple[float, float, float]:
    return c["value"], c["lo"], c["hi"]


def save(fig, name: str) -> None:
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=160)
    plt.close(fig)


def gap(S: dict) -> None:
    arms = [a for a in SHORT if a in S["arms"]]
    fig, ax = plt.subplots(figsize=(7.6, 0.36 * len(arms) + 1.2))
    print("gap.png: arm, H_ens [lo, hi], heldout [lo, hi]")
    for i, arm in enumerate(arms):
        a = S["arms"][arm]
        e, el, eh = v(a["H"]["ens"])
        h, hl, hh = v(a["heldout_mean"]["ens"])
        y = len(arms) - 1 - i
        col = ACCENT if arm in TRAINED_ENS else INK
        ax.plot([h, e], [y, y], color=FAINT, lw=1.2, zorder=1)
        ax.errorbar(e, y, xerr=[[e - el], [eh - e]], fmt="o", color=col, ms=5, lw=1, capsize=0, zorder=3)
        ax.errorbar(h, y, xerr=[[h - hl], [hh - h]], fmt="s", color=FAINT, ms=4.5, lw=1, capsize=0, zorder=2)
        print(f"  {arm:16s} {e:.3f} [{el:.3f}, {eh:.3f}]  {h:.3f} [{hl:.3f}, {hh:.3f}]")
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([SHORT[a] for a in reversed(arms)])
    ax.axvline(0.5, color=FAINT, lw=0.8, ls=(0, (3, 3)))
    ax.text(0.505, len(arms) - 0.4, "as human as the held-out people", fontsize=7.5, color=SOFT)
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("human-likeness H (P a draft scores more human than a real held-out tweet)")
    ax.plot([], [], "o", color=ACCENT, label="their detector (orange: arms trained against it)")
    ax.plot([], [], "s", color=FAINT, label="mean of held-out detectors (ours, 9B, voi-380M)")
    ax.legend(loc="lower right", fontsize=7.5)
    save(fig, "gap.png")


def delta(S: dict) -> None:
    arms = [a for a in ["rest", "rest_random", "rl13", "rl39", "rl_shuffled13", "rest_ours"] if a in S["arms"]]
    dets = [d for d in ["ens", "ours", "s9", "voi380"] if d in S["arms"][arms[0]]["delta_vs_sft"]]
    fig, ax = plt.subplots(figsize=(7.8, 3.6))
    w = 0.8 / len(dets)
    cols = {"ens": ACCENT, "ours": BLUE, "s9": INK, "voi380": FAINT}
    print("delta.png: arm, det, delta vs sft [lo, hi]")
    for j, d in enumerate(dets):
        xs, ys, lo, hi = [], [], [], []
        for i, arm in enumerate(arms):
            m, low, high = v(S["arms"][arm]["delta_vs_sft"][d])
            xs.append(i - 0.4 + w * (j + 0.5))
            ys.append(m)
            lo.append(m - low)
            hi.append(high - m)
            print(f"  {arm:16s} {d:8s} {m:+.3f} [{low:+.3f}, {high:+.3f}]")
        ax.bar(xs, ys, width=w * 0.92, color=cols[d], label=DET_LABEL[d])
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=SOFT, lw=0.9)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([SHORT[a] for a in arms], rotation=15, ha="right")
    ax.set_ylabel("change in H from our SFT start")
    ax.legend(fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    save(fig, "delta.png")


def swap(S: dict) -> None:
    arms = [a for a in ["sft", "rest", "rest_ours"] if a in S["arms"]]
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    print("swap.png: arm, det, H")
    for j, (d, col) in enumerate([("ens", ACCENT), ("ours", BLUE)]):
        xs = [i + (j - 0.5) * 0.36 for i in range(len(arms))]
        vals = [v(S["arms"][a]["H"][d]) for a in arms]
        ax.bar(xs, [x[0] for x in vals], width=0.34, color=col, label=DET_LABEL[d])
        err = [[x[0] - x[1] for x in vals], [x[2] - x[0] for x in vals]]
        ax.errorbar(xs, [x[0] for x in vals], yerr=err, fmt="none", ecolor=SOFT, lw=0.9)
        for a, x in zip(arms, vals, strict=True):
            print(f"  {a:10s} {d:5s} {x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]")
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([SHORT[a] for a in arms])
    ax.set_ylabel("human-likeness H")
    ax.set_ylim(0, 0.7)
    ax.legend(fontsize=7.5)
    save(fig, "swap.png")


def rl_curve() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.0))
    print("rl_curve.png: run, step 1 / 13 / last: ens_on_ok, gate_ok")
    for run, col, lab in [("rl", ACCENT, "reward = their detector"), ("rl_shuffled", FAINT, "shuffled reward")]:
        p = RESULTS / "runs" / f"{run}.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        st = [r["step"] for r in rows]
        axes[0].plot(st, [r["ens_on_ok"] for r in rows], color=col, label=lab)
        axes[1].plot(st, [r["gate_ok"] for r in rows], color=col, label=lab)
        pick = [r for r in rows if r["step"] in (1, 13, rows[-1]["step"])]
        print("  " + run, [(r["step"], round(r["ens_on_ok"], 3), round(r["gate_ok"], 3)) for r in pick])
    for ax in axes:
        ax.axvline(13, color=FAINT, lw=0.8, ls=(0, (3, 3)))
        ax.set_xlabel("RL step (160 drafts each)")
    axes[0].set_ylabel("their detector's p_human\n(drafts passing their gate)")
    axes[1].set_ylabel("share passing their gate")
    axes[0].text(13.4, axes[0].get_ylim()[0], "matched queries", fontsize=7, color=SOFT, va="bottom")
    axes[0].legend(fontsize=7.5)
    save(fig, "rl_curve.png")


def export_data(S: dict) -> None:
    """report/data.js: the aggregates behind the note's interactive chart (no draft text)."""
    dets = ["ens", "ours", "s9", "voi380", "binoculars", "fastdetect", "desklib", "llm_pick"]
    arms = [
        {"id": a, "label": SHORT[a], "trained": S["arms"][a]["train_det"],
         "H": {d: [S["arms"][a]["H"][d][k] for k in ("value", "lo", "hi")] for d in dets}}
        for a in SHORT if a in S["arms"]
    ]  # fmt: skip
    aucs = json.loads((RESULTS / "checks" / "detector_aucs.json").read_text())
    det_info = [{"id": d, "auc": aucs.get(d, {}).get("overall", {}).get("value"),
                 "qualifies": aucs.get(d, {}).get("qualifies", False)} for d in dets]  # fmt: skip
    (HERE / "report" / "data.js").write_text("window.EP6 = " + json.dumps({"arms": arms, "dets": det_info}) + ";\n")


def main() -> None:
    S = json.loads((RESULTS / "summary.json").read_text())
    export_data(S)
    gap(S)
    if "sft" in S["arms"]:
        delta(S)
        swap(S)
    rl_curve()
    print("figures in", FIG)


if __name__ == "__main__":
    main()
