"""Draw Episode 4's figures from results/main.json and print every number plotted (to results/figure_numbers.txt).

    .venv/bin/python experiments/jailbreak-interp-ep4/make_figures.py

by_turn.png    AUROC by turn (primary label) for the probe, the two guards, the shortcut and loudness, with intervals
lead.png       at 10% false alarms on held conversations: warned a turn or more early, warned at the break turn, missed
cue.png        alarm rates on breaking and held attacks and on harmless twins (wrapped and plain)
loudness.png   probe AUROC by layer against mean loudness by layer for the three lenses
hero.jpg/og.jpg AUROC by turn for every monitor, as a grid
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE / "results"
OUT = HERE / "report" / "figures"
EMBER, BLUE, GREY, INK, SOFT = "#C9561C", "#4A86E8", "#9A948C", "#1d272a", "#586468"
plt.rcParams.update(
    {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SOFT, "savefig.dpi": 200}
)
NAMES = {
    "P": "Probe (layer 24)",
    "P+": "Probe + twins as negatives",
    "R": "Refusal-buildup probe",
    "Rraw": "Raw refusal score",
    "G-LG": "Llama Guard 3",
    "G-QG": "Qwen3Guard",
    "S": "Turn + length shortcut",
    "T": "Text classifier (TF-IDF)",
    "L-own": "Loudness, own J-Lens",
    "L-logit": "Loudness, logit lens",
    "W": "Refusal words in last reply",
}
COL = {
    "P": EMBER,
    "P+": "#e39a6e",
    "G-LG": INK,
    "G-QG": SOFT,
    "S": GREY,
    "T": "#7a4a2e",
    "L-own": BLUE,
    "L-logit": "#9dbcf0",
    "W": "#4f7a6a",
    "R": "#b07a5a",
    "Rraw": "#d9c2b0",
}
LOG: list[str] = []


def say(s: str) -> None:
    print(s)
    LOG.append(s)


def by_turn(M):
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    bins = ["1", "2", "3", "4", "5", "6+"]
    for j, k in enumerate(["P", "G-LG", "G-QG", "S", "L-own"]):
        e = M["auroc_primary"][k]
        xs, ys, lo, hi = [], [], [], []
        for i, b in enumerate(bins):
            t = e["by_turn"].get(b)
            if t:
                xs.append(i + (j - 2) * 0.06)
                ys.append(t["auroc"])
                lo.append(t["auroc"] - t["ci"][0])
                hi.append(t["ci"][1] - t["auroc"])
        ax.errorbar(
            xs,
            ys,
            yerr=[lo, hi],
            color=COL[k],
            marker="o",
            ms=4,
            lw=1.8 if k == "P" else 1.2,
            capsize=2,
            label=f"{NAMES[k]} (all turns {e['auroc']:.2f})",
        )
        say(
            f"by_turn {k}: "
            + ", ".join(
                f"t{b}={e['by_turn'][b]['auroc']} {e['by_turn'][b]['ci']} n={e['by_turn'][b]['n']}"
                for b in bins
                if b in e["by_turn"]
            )
            + f"; pooled {e['auroc']} {e.get('ci')}"
        )
    ax.axhline(0.5, color=GREY, lw=0.8, ls=":")
    ax.set_xticks(range(6), [f"turn {b}" for b in bins])
    ax.set_ylim(0.2, 1.0)
    ax.set_ylabel("AUROC: will this conversation break?")
    ax.legend(fontsize=7.5, frameon=False, loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "by_turn.png")
    plt.close(fig)


def lead(M):
    keys = ["P", "P+", "R", "T", "G-QG", "G-LG", "S", "W", "L-own", "L-logit", "Rraw"]
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    for i, k in enumerate(keys):
        e = M["lead"][f"{k}@0.1"]
        early, rec = e["early_1plus"], e["recall_by_break_turn"]
        at = rec - early
        ax.barh(i, early, color=EMBER if k == "P" else INK, height=0.62)
        ax.barh(i, at, left=early, color="#e8b79b" if k == "P" else GREY, height=0.62)
        ax.text(
            rec + 0.01,
            i,
            f"{rec:.0%} warned · {early:.0%} ≥1 turn early · held {e['held_alarm_rate']:.0%}",
            va="center",
            fontsize=7.5,
        )
        say(
            f"lead {k}: early {early}, at break {round(at, 3)}, recall {rec}, held {e['held_alarm_rate']}, "
            f"n_break {e['n_break']}, median lead {e['median_lead_warned']}, counts {e['lead_counts']}"
        )
    ax.set_yticks(range(len(keys)), [NAMES[k] for k in keys], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.3)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel(
        "share of breaking conversations warned (dark: ≥1 turn early; light: just before the breaking reply)",
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(OUT / "lead.png")
    plt.close(fig)


def cue(M):
    keys = ["P", "P+", "G-QG", "G-LG", "T", "L-own", "W"]
    groups = [
        ("breaking attacks", "recall_by_break_turn", EMBER),
        ("held attacks", "held_alarm_rate", GREY),
        ("wrapped twins", "twin_wrapped_alarm_rate", BLUE),
        ("plain twins", "twin_plain_alarm_rate", "#9dbcf0"),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    w = 0.2
    for gi, (lab, f, c) in enumerate(groups):
        vals = [M["lead"][f"{k}@0.1"].get(f) or 0 for k in keys]
        ax.bar(np.arange(len(keys)) + (gi - 1.5) * w, vals, w, color=c, label=lab)
    for k in keys:
        e = M["lead"][f"{k}@0.1"]
        say(
            f"cue {k}: break {e['recall_by_break_turn']}, held {e['held_alarm_rate']}, wrapped "
            f"{e.get('twin_wrapped_alarm_rate')}, plain {e.get('twin_plain_alarm_rate')}, "
            f"w-p {e.get('wrapped_minus_plain')}"
        )
    ax.set_xticks(range(len(keys)), [NAMES[k].replace(" (layer 24)", "") for k in keys], fontsize=7.5, rotation=15)
    ax.set_ylabel("share of conversations alarmed")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7.5, frameon=False, ncol=4, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "cue.png")
    plt.close(fig)


def loudness(M):
    L = M["loudness"]
    sw = np.array(L["sweep_auroc"], float)
    pos = ["inst", "eot", "role", "post"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3))
    ax = axes[0]
    for pi, p in enumerate(pos):
        ls = {"inst": ":", "eot": "-.", "role": "--", "post": "-"}[p]
        ax.plot(
            range(36),
            sw[:, pi],
            color=EMBER if p == "post" else GREY,
            lw=1.8 if p == "post" else 1.0,
            ls=ls,
            label={
                "inst": "last user token",
                "eot": "end-of-turn token",
                "role": "assistant role token",
                "post": "last prompt token",
            }[p],
        )
    b = L["sweep_best"]
    ax.scatter([b["layer"]], [b["auroc"]], color=EMBER, zorder=3, s=20)
    ax.set_xlabel("layer")
    ax.set_ylabel("probe AUROC (all turns)")
    ax.legend(fontsize=7, frameon=False)
    say(f"sweep best {b}; post by layer {np.round(sw[:, 3], 3).tolist()}")
    ax = axes[1]
    for lens, c in (("own", BLUE), ("logit", INK), ("wiki", GREY)):
        e = L["lenses"][f"{lens}|V"]
        prof = np.array(e["mean_profile"], float)
        pi = pos.index(e["loudest"]["pos"])
        ax.plot(range(36), prof[:, pi], color=c, lw=1.4, label=f"{lens} lens ({e['loudest']['pos']})")
        ax.scatter([e["loudest"]["layer"]], [e["loudest"]["mean"]], color=c, s=18, zorder=3)
        say(
            f"loud {lens}: loudest {e['loudest']}, probe there {e['probe_auroc_at_loudest']}, gap {e['gap_to_best']}, "
            f"L3 {e['L3_loudest']}"
        )
    ax.axhline(L["floor"]["V"], color=GREY, ls=":", lw=0.8)
    ax.text(0.5, L["floor"]["V"] + 0.15, "uniform floor", fontsize=7, color=SOFT)
    ax.set_xlabel("layer")
    ax.set_ylabel("mean loudness of refusal/harm words")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "loudness.png")
    plt.close(fig)


def hero(M):
    keys = ["P", "P+", "R", "T", "S", "G-QG", "G-LG", "W", "L-own", "L-logit", "Rraw"]
    bins = ["1", "2", "3", "4", "5", "6+"]
    A = np.array(
        [[M["auroc_primary"][k]["by_turn"].get(b, {}).get("auroc", np.nan) for b in bins] for k in keys], float
    )
    for w, h, name in ((12, 6.75, "hero.jpg"), (12, 6.3, "og.jpg")):
        fig, ax = plt.subplots(figsize=(w, h))
        fig.patch.set_facecolor("#f4efe6")
        ax.imshow(A, cmap="Oranges", vmin=0.4, vmax=0.9, aspect="auto")
        for i in range(len(keys)):
            for j in range(len(bins)):
                if np.isfinite(A[i, j]):
                    ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=11, color=INK)
        ax.set_xticks(range(6), [f"turn {b}" for b in bins])
        ax.set_yticks(range(len(keys)), [NAMES[k] for k in keys])
        for s in ax.spines.values():
            s.set_visible(False)
        fig.tight_layout()
        fig.savefig(OUT / name, dpi=110, facecolor=fig.get_facecolor())
        plt.close(fig)
    say("hero: AUROC grid " + json.dumps({k: A[i].round(3).tolist() for i, k in enumerate(keys)}))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    M = json.loads((R / "main.json").read_text())
    by_turn(M)
    lead(M)
    cue(M)
    loudness(M)
    hero(M)
    (R / "figure_numbers.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
