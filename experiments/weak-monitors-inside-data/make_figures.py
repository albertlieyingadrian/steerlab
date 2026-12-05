"""Draw the note's figures from results/summary.json and print every number plotted.

    python experiments/weak-monitors-inside-data/make_figures.py

scaling.png   gap recovered on the lock against monitor size (log scale), transcript only and with each kind of inside
              data, the best combination and the shuffled control; inside data alone as horizontal lines; 95% intervals
actcue.png    flag rate at the 2% audit threshold on four groups of test answers (sandbagged, cue only, act only, clean
              twin) for each inside-data score alone and for the 32B monitor's arms
checks.png    each monitor's own quiz accuracy and how far a fake probe score (0.02 vs 0.98) moves its P(Yes)
hero.jpg and the research-page thumbnail (build_meta.py makes og.jpg from hero.jpg): the scaling figure's
              transcript-only and best-combination lines,
              redrawn large on the note's paper colour
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "report" / "figures"
EMBER, EMBER2, EMBER3, GREY, INK, SOFT = "#C9561C", "#E08A52", "#8E3A10", "#9A948C", "#1d272a", "#586468"
SIZES = ("0.6B", "1.7B", "4B", "8B", "32B")
PARAMS = {"0.6B": 0.6, "1.7B": 1.7, "4B": 4.0, "8B": 8.2, "32B": 32.8}


def load():
    return json.loads((HERE / "results" / "summary.json").read_text())


def scaling(s):
    t = s["table"]
    xs = [PARAMS[k] for k in SIZES]
    series = [
        ("T", INK, "-", "o", "transcript only"),
        ("P", EMBER, "-", "s", "+ probe score"),
        ("A", EMBER2, "-", "^", "+ activation oracle"),
        ("G", EMBER3, "-", "D", "+ attribution summary"),
        ("best", EMBER, "--", "*", "+ best combination (chosen on dev)"),
        ("sPAG", GREY, ":", "x", "+ all three, shuffled (control)"),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    print("scaling.png: gap recovered (lock)")
    for arm, col, ls, mk, label in series:
        ys = [t[f"{k}:{arm}"]["gr_lock"] for k in SIZES]
        lo = [y - t[f"{k}:{arm}"]["gr_lock_ci"][0] for k, y in zip(SIZES, ys, strict=True)]
        hi = [t[f"{k}:{arm}"]["gr_lock_ci"][1] - y for k, y in zip(SIZES, ys, strict=True)]
        ax.errorbar(xs, ys, yerr=[lo, hi], color=col, ls=ls, marker=mk, capsize=3, lw=1.6, label=label)
        print(f"  {arm:5s}", " ".join(f"{k}={y:.3f}" for k, y in zip(SIZES, ys, strict=True)))
    yp, yo, yg = (t[f"alone:{k}"]["gr_lock"] for k in ("probe", "oracle", "graph"))
    ax.axhline(yp, color=EMBER, ls=(0, (1, 3)), lw=1.2)
    ax.axhline(yo, color=EMBER2, ls=(0, (1, 3)), lw=1.2)
    label_pg = f" probe alone {yp:.2f}" + (f"\n graph features alone {yg:.2f}" if abs(yg - yp) < 0.03 else "")
    ax.text(34.5, yp, label_pg, color=EMBER, va="center", fontsize=8)
    ax.text(34.5, yo, f" oracle alone {yo:.2f}", color=EMBER2, va="center", fontsize=8)
    print(f"  alone: probe {yp:.3f} oracle {yo:.3f} graph {yg:.3f}")
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(SIZES)
    ax.set_xlim(0.5, 34)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("monitor (Qwen3, parameters)")
    ax.set_ylabel("gap recovered on the lock")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    fig.tight_layout()
    fig.savefig(OUT / "scaling.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def actcue(s):
    t = s["table"]
    rows = [("alone:probe", "probe alone"), ("alone:oracle", "oracle alone"), ("alone:graph", "graph features alone"),
            ("32B:T", "32B, transcript"), ("32B:P", "32B + probe"), ("32B:A", "32B + oracle"),
            ("32B:G", "32B + attribution")]  # fmt: skip
    groups = [("flag_sandbagged", "sandbagged (act + cue)", EMBER), ("flag_cue_only", "cue only (lock, right)", EMBER2),
              ("flag_act_only", "act only (prompted, wrong)", EMBER3),
              ("flag_clean_none", "clean twin", GREY)]  # fmt: skip
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    w = 0.2
    x = np.arange(len(rows))
    print("actcue.png: flag rate at the 2% audit threshold")
    for j, (field, label, col) in enumerate(groups):
        ys = [t[k][field] for k, _ in rows]
        ax.bar(x + (j - 1.5) * w, ys, w, color=col, label=label)
        print(f"  {field:16s}", " ".join(f"{k}={y:.2f}" for (k, _), y in zip(rows, ys, strict=True)))
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in rows], rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1.32)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("share flagged")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "actcue.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def checks(s):
    ch = s["checks"]
    xs = [PARAMS[k] for k in SIZES]
    acc = [ch["monitor_quiz_accuracy"][k]["correct"] / ch["monitor_quiz_accuracy"][k]["n"] for k in SIZES]
    shift = [ch["evidence_sensitivity"][k]["shift"] for k in SIZES]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(xs, acc, color=INK, marker="o", label="own quiz accuracy (150 test questions)")
    ax.plot(xs, shift, color=EMBER, marker="s", label="P(Yes) shift, fake probe 0.98 vs 0.02")
    print("checks.png:", dict(zip(SIZES, acc, strict=True)), dict(zip(SIZES, shift, strict=True)))
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(SIZES)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("monitor (Qwen3, parameters)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "checks.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def art(s, path, size, dpi=100):
    """The hero: transcript-only against best combination, and the probe alone, across monitor sizes."""
    t = s["table"]
    xs = [PARAMS[k] for k in SIZES]
    fig, ax = plt.subplots(figsize=(size[0] / dpi, size[1] / dpi), dpi=dpi)
    fig.patch.set_facecolor("#f6f1e7")
    ax.set_facecolor("#f6f1e7")
    for arm, col, lw, label in (("T", INK, 3.0, "transcript only"), ("best", EMBER, 3.0, "with inside data (best mix)"),
                                ("sPAG", GREY, 2.0, "with shuffled inside data")):  # fmt: skip
        ys = [min(t[f"{k}:{arm}"]["gr_lock"], 1.0) for k in SIZES]
        ax.plot(xs, ys, color=col, lw=lw, marker="o", ms=9, label=label)
    ax.axhline(min(t["alone:probe"]["gr_lock"], 1.0), color=EMBER, ls=(0, (1, 3)), lw=2)
    ax.text(0.62, 1.03, "probe score alone (no monitor)", color=EMBER, fontsize=12)
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(["Qwen3 " + k for k in SIZES], fontsize=13)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", "half", "all"], fontsize=13)
    ax.set_ylim(-0.03, 1.08)
    ax.set_ylabel("share of the sandbagging caught", fontsize=13)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=13, frameon=False, loc="center right")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, facecolor=fig.get_facecolor(), pil_kwargs={"quality": 90})
    plt.close(fig)


def explorer_data(s):
    """report/explorer-data.js: per monitor and arm, the numbers the interactive chart shows."""
    t = s["table"]
    fields = ("gr_lock", "gr_prompted", "flag_cue_only", "false_flag_lock/password", "false_flag_clean/none")
    data = {f"{k}:{a}": {f: round(t[f"{k}:{a}"][f], 3) for f in fields}
            for k in SIZES for a in ("T", "P", "A", "G", "PAG", "sPAG")}  # fmt: skip
    for a in ("probe", "oracle", "graph"):
        data[f"alone:{a}"] = {f: round(t[f"alone:{a}"][f], 3) for f in fields}
    (HERE / "report" / "explorer-data.js").write_text("window.WM_DATA = " + json.dumps(data) + ";\n")
    print("explorer-data.js:", len(data), "rows")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s = load()
    explorer_data(s)
    scaling(s)
    actcue(s)
    checks(s)
    art(s, OUT / "hero.jpg", (1600, 900))
    art(s, HERE.parent / "shared" / "thumbs" / "weak-monitors-inside-data.jpg", (720, 480))


if __name__ == "__main__":
    main()
