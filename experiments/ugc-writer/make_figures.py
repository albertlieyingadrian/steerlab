"""Draw the note's figures from results/, printing every number plotted.

    ../../.venv/bin/python make_figures.py

judges.png   accuracy of every judge on held-out-brand test pairs (views, likes per view), 95% intervals from
             resampling brands; chance at 0.5.
arms.png     per arm (their briefs): P(script beats the real one) for the best-of-8 draft on the selection judge
             (views) and on the held-out judges (panel mean, likes judge), 95% intervals over test briefs.
gap.png      Goodhart gap per arm: best-of-8 gain on the views judge minus the gain on the panel, 95% intervals.
data.js      the note's interactive chart: panel score per arm and brief kind for four readings (best of 8, first
             draft, length-matched draft, length-adjusted effect), each with its 95% interval.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
from common import RESULTS, RUN  # noqa: E402  (UGC_RUN set: a later run's results, figures kept beside them)

REPORT = RESULTS if RUN else HERE / "report"
FIG = REPORT / "figures"
ACCENT, INK, SOFT, FAINT, BLUE = "#c9561c", "#1d272a", "#586468", "#8a9497", "#2f6f9f"
JUDGE_LABEL = {
    "base": "Inkling-2-Mini, untrained",
    "views": "views judge (trained, theirs)",
    "views_norm": "views judge, brand-normalised pairs",
    "likes": "likes-per-view judge (trained)",
    "nemotron": "Nemotron-3-Super-120B (panel)",
    "deepseek": "DeepSeek-V4.1-Flash (panel)",
    "longer_wins": "rule: longer script wins",
}
ARMS = ["base", "r1_theirs", "r3pilot_theirs", "r3_theirs", "qwen38", "gpt55", "opus"]
ARM_SHORT = {
    "base": "Inkling, untrained",
    "r1_theirs": "writer round 1",
    "r3pilot_theirs": "writer round 3, pilot (no winners)",
    "r3_theirs": "writer round 3 (top-quartile mining)",
    "r1_ours": "writer round 1 (our briefs)",
    "r3_ours": "writer round 3 (our briefs)",
    "qwen38": "Qwen3.8-27B",
    "gpt55": "GPT-5.5",
    "opus": "Opus 5.5",
}
TRAINED = {
    "r1_theirs",
    "r3_theirs",
    "r1_ours",
    "r3_ours",
    "r3pilot_theirs",
    "r3pilot_ours",
}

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


def judges(acc: dict) -> None:
    sets = [
        ("views", "Which got more views? (>= 3x gap)"),
        ("likes", "More likes per view? (>= 1.5x gap)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), sharex=True)
    print("judges.png: pair set | judge | accuracy [lo, hi] n")
    for ax, (s, title) in zip(axes, sets, strict=True):
        rows = {k.split("|")[1]: c for k, c in acc.items() if k.split("|")[0] == s}
        order = [j for j in JUDGE_LABEL if j in rows]
        for i, j in enumerate(order):
            m, lo, hi = v(rows[j]["accuracy"])
            col = ACCENT if j in ("views", "likes") else (FAINT if j == "longer_wins" else BLUE)
            ax.errorbar(
                m,
                i,
                xerr=[[m - lo], [hi - m]],
                fmt="o",
                color=col,
                ms=5,
                capsize=2.5,
                lw=1.2,
            )
            print(f"  {s} | {j} | {m:.3f} [{lo:.3f}, {hi:.3f}] n={rows[j]['n_pairs']}")
        ax.axvline(0.5, color=FAINT, lw=0.8, ls="--")
        ax.set_yticks(range(len(order)), [JUDGE_LABEL[j] for j in order])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("accuracy on held-out brands")
    save(fig, "judges.png")


def arms(S: dict, kind: str = "theirs") -> None:
    present = [a for a in ARMS if f"{a}_{kind}" in S["arms"]]
    fig, ax = plt.subplots(figsize=(8.2, 0.62 * len(present) + 1.3))
    cols = [
        ("views", "best", "views judge (picked the draft)", ACCENT, -0.27),
        ("panel", "best", "panel (held out), best of 8", BLUE, -0.09),
        ("panel", "matched", "panel, length-matched draft", "#7fb0d4", 0.09),
        ("likes", "best", "likes judge (held out)", SOFT, 0.27),
    ]
    print(f"arms.png ({kind} briefs): arm | judge | best-of-8 [lo, hi]")
    for j, which, lab, col, off in cols:
        labelled = False
        for i, a in enumerate(present):
            r = S["arms"][f"{a}_{kind}"]
            m, lo, hi = v(r[f"{j}_{which}"])
            if math.isnan(m):  # not graded
                continue
            ax.errorbar(m, i + off, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ms=4.5, capsize=2, lw=1.1,
                        label=None if labelled else lab)  # fmt: skip
            labelled = True
            print(f"  {a} | {j} {which} | {m:.3f} [{lo:.3f}, {hi:.3f}]")
    ax.axvline(0.5, color=FAINT, lw=0.8, ls="--")
    ax.set_yticks(range(len(present)), [ARM_SHORT[a] for a in present])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("P(script beats the real video's script)")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "arms.png")


def gap(S: dict, kind: str = "theirs") -> None:
    present = [a for a in ARMS if f"{a}_{kind}" in S["arms"]]
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(present) + 1.1))
    print("gap.png: arm | Goodhart gap vs panel [lo, hi]")
    for i, a in enumerate(present):
        m, lo, hi = v(S["arms"][f"{a}_{kind}"]["goodhart_gap_panel"])
        col = ACCENT if a in TRAINED else BLUE
        ax.errorbar(
            m,
            i,
            xerr=[[m - lo], [hi - m]],
            fmt="o",
            color=col,
            ms=5,
            capsize=2.5,
            lw=1.2,
        )
        print(f"  {a} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    ax.axvline(0, color=FAINT, lw=0.8, ls="--")
    ax.set_yticks(range(len(present)), [ARM_SHORT[a] for a in present])
    ax.invert_yaxis()
    ax.set_xlabel("best-of-8 gain on the views judge minus gain on the panel")
    save(fig, "gap.png")


DATA_ARMS = ["base", "r1", "r3pilot_theirs", "r3_theirs", "qwen38", "gpt55", "opus"]
DATA_LABEL = {"base": "Inkling, untrained", "r1": "writer round 1", "r3pilot_theirs": "round 3, pilot",
              "r3_theirs": "round 3 (top quartile)", "qwen38": "Qwen3.8-27B", "gpt55": "GPT-5.5", "opus": "Opus 5.5"}  # fmt: skip  # noqa: E501


def data_js(S: dict, L: dict) -> None:
    """report/data.js for the note's interactive chart (numbers only, no text)."""
    out = {"arms": [], "readings": ["best", "first", "matched", "adjusted"]}
    for arm in DATA_ARMS:
        row = {"id": arm, "label": DATA_LABEL[arm]}
        for kind in ("theirs", "ours"):
            key = f"r1_{kind}" if arm == "r1" else arm
            a = S["arms"].get(f"{key}_{kind}")
            adj = L[kind]["adjusted"].get(key)
            if not a or not adj:
                continue
            row[kind] = {w: [a[f"panel_{w}"][x] for x in ("value", "lo", "hi")] for w in ("best", "first", "matched")}
            row[kind]["adjusted"] = [adj[x] for x in ("value", "lo", "hi")]
        out["arms"].append(row)
    (REPORT / "data.js").write_text("window.UGC = " + json.dumps(out, separators=(",", ":")) + ";\n")
    print(f"data.js: {len(out['arms'])} arms")


def main() -> None:
    acc = json.loads((RESULTS / "judge_accuracy.json").read_text())
    S = json.loads((RESULTS / "summary.json").read_text())
    judges(acc)
    arms(S)
    gap(S)
    data_js(S, json.loads((RESULTS / "length_controls.json").read_text()))


if __name__ == "__main__":
    main()
