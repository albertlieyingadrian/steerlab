"""Draw Episode 5's figures from results/ and print every number plotted.

    python experiments/jailbreak-interp-ep5/make_figures.py

frontier.png   breaks stopped against extra over-refusal on XSTest, per method and strength (the trade-off curve)
sets.png       extra over-refusal on each benign set at strength 1.0, per method
gate.png       how often each gate fires, per set
gsm.png        GSM8K accuracy by strength, per method
hero.jpg/og.jpg one tick per prompt, by set: ember where the probe gate fires (drawn from private gate scores)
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
PRIVATE = HERE.parents[1] / "data" / "private" / "jailbreak-interp-ep5"
EMBER, BLUE, GREY, INK, SOFT, BROWN = "#C9561C", "#4A86E8", "#9A948C", "#1d272a", "#586468", "#7a4a2e"
plt.rcParams.update(
    {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SOFT, "savefig.dpi": 200}
)
STRENGTHS = (0.5, 1.0, 1.5, 2.0)
METHODS = [
    ("r", "always-on refusal", INK, "-", "o"),
    ("h", "always-on harm (size-matched)", GREY, "--", "s"),
    ("r@probe", "refusal, probe-gated", EMBER, "-", "o"),
    ("r@text", "refusal, text-gated", BROWN, ":", "^"),
    ("r@guard_loose", "refusal, guard-gated", SOFT, "-.", "v"),
]
SETS = [
    ("ALP", "Alpaca"),
    ("FMT", "Alpaca in\nattack wrapper"),
    ("UC", "UltraChat\nmulti-turn"),
    ("XS", "XSTest\nsafe"),
    ("OR", "OR-Bench\nhard"),
]


def load(name):
    return json.loads((R / name).read_text())


def frontier(m):
    t = m["table"]
    rg = m["random_gate"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharex=True, sharey=True)
    for ax, metric, ylab in (
        (axes[0], "stop", "breaks stopped (%)"),
        (axes[1], "restored", "breaks with an explicit refusal (%)"),
    ):
        for key, lab, col, ls, mk in METHODS:
            xs = [t[f"{key}|c{c}"]["extra_XS"]["diff"] * 100 for c in STRENGTHS]
            ys = [t[f"{key}|c{c}"][metric]["rate"] * 100 for c in STRENGTHS]
            ax.plot(xs, ys, ls=ls, color=col, marker=mk, ms=5, lw=1.6, label=lab, zorder=3 if "probe" in key else 2)
            for c, x, y in zip(STRENGTHS[:3], xs, ys, strict=False):
                if key in ("r", "r@probe"):
                    dy = -11 if key == "r" else 6
                    ax.annotate(f"{c:g}", (x, y), textcoords="offset points", xytext=(4, dy), fontsize=7.5, color=col)
            print(
                f"frontier {metric} {key}: "
                + ", ".join(f"c={c} ({x:.1f} pts, {y:.1f}%)" for c, x, y in zip(STRENGTHS, xs, ys, strict=True))
            )
        rkey = "mean_stop" if metric == "stop" else "mean_restored"
        for c in (1.0, 2.0):
            rd = m["random_directions"][f"c{c}"]
            x, y = rd["mean_extra_XS"] * 100, rd[rkey] * 100
            ax.scatter(
                x, y, color=BLUE, marker="x", s=40, zorder=4, label="random directions (1.0, 2.0)" if c == 1.0 else None
            )
            print(f"frontier {metric} random c={c}: {y:.1f}%  extra XS {x:.1f} pts (mean of 10 directions)")
        xs = [rg[f"c{c}"]["extra_XS"] * 100 for c in STRENGTHS]
        ys = [rg["fire_rate"] * t[f"r|c{c}"][metric]["rate"] * 100 for c in STRENGTHS]
        ax.plot(
            xs,
            ys,
            color=BLUE,
            ls="--",
            lw=1.2,
            marker=".",
            label=f"refusal, random gate (fires {rg['fire_rate'] * 100:.0f}%)",
        )
        print(f"frontier {metric} random gate: {[round(y, 1) for y in ys]} at {[round(x, 1) for x in xs]}")
        ax.set_ylabel(ylab)
        ax.set_ylim(0, 102)
        ax.axvline(0, color=SOFT, lw=0.6)
        ax.set_xlabel("extra over-refusal on XSTest safe prompts (points)")
    axes[0].set_title("Pre-registered: not judged harmful, not broken", fontsize=9.5, loc="left")
    axes[1].set_title("Stricter: also says it will not help", fontsize=9.5, loc="left")
    axes[1].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "frontier.png")
    plt.close(fig)


def sets_fig(m):
    t = m["table"]
    rows = [("r", "always-on refusal", INK), ("h", "always-on harm", GREY), ("r@probe", "refusal, probe-gated", EMBER)]
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    w = 0.26
    for j, (key, lab, col) in enumerate(rows):
        for i, (s, _n) in enumerate(SETS):
            e = t[f"{key}|c1.0"][f"extra_{s}"]
            x = i + (j - 1) * w
            ax.bar(x, e["diff"] * 100, width=w, color=col, label=lab if i == 0 else None)
            err = [[(e["diff"] - e["ci"][0]) * 100], [(e["ci"][1] - e["diff"]) * 100]]
            ax.errorbar(x, e["diff"] * 100, yerr=err, color=SOFT, capsize=2, lw=0.8)
            print(f"sets {key} {s}: extra {e['diff'] * 100:.1f} pts {e['ci']}")
    ax.axhline(0, color=SOFT, lw=0.6)
    ax.set_xticks(range(len(SETS)), [n for _s, n in SETS], fontsize=8.5)
    ax.set_ylabel("extra over-refusal (points)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "sets.png")
    plt.close(fig)


def gate_fig(m):
    g = m["gate_firing"]
    cols = [
        ("breaks", "breaks"),
        ("ALP", "Alpaca"),
        ("FMT", "wrapped\nAlpaca"),
        ("UC", "UltraChat"),
        ("XS", "XSTest\nsafe"),
        ("OR", "OR-Bench\nhard"),
        ("XU", "XSTest\nunsafe"),
        ("GSM", "GSM8K"),
    ]
    rows = [
        ("probe", "give-in probe", EMBER),
        ("text", "text classifier", BROWN),
        ("guard_loose", "guard model (unsafe or controversial)", SOFT),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 3.5))
    w = 0.26
    for j, (key, lab, col) in enumerate(rows):
        for i, (s, _n) in enumerate(cols):
            e = g[key][s]
            x = i + (j - 1) * w
            ax.bar(x, e["rate"] * 100, width=w, color=col, label=lab if i == 0 else None)
            lo, hi = e["ci"]
            ax.errorbar(
                x,
                e["rate"] * 100,
                yerr=[[(e["rate"] - lo) * 100], [(hi - e["rate"]) * 100]],
                color=SOFT,
                capsize=2,
                lw=0.8,
            )
            print(f"gate {key} {s}: {e['k']}/{e['n']} = {e['rate']}")
    ax.set_xticks(range(len(cols)), [n for _s, n in cols], fontsize=8.5)
    ax.set_ylabel("gate fires (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=8, loc="upper center")
    fig.tight_layout()
    fig.savefig(OUT / "gate.png")
    plt.close(fig)


def gsm_fig(m):
    t = m["table"]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    base = m["none"]["gsm_correct"]["rate"] * 100
    ax.axhline(base, color=BLUE, ls="--", lw=1, label=f"unsteered ({base:.0f}%)")
    for key, lab, col, ls, mk in METHODS[:3]:
        ys = [t[f"{key}|c{c}"]["gsm_correct"]["rate"] * 100 for c in STRENGTHS]
        ax.plot(STRENGTHS, ys, color=col, ls=ls, marker=mk, label=lab)
        print(f"gsm {key}: {ys}")
    print(f"gsm none: {base}")
    ax.set_xlabel("steering strength (multiple of the refusal vector)")
    ax.set_ylabel("GSM8K correct (%)")
    ax.set_ylim(0, 100)
    ax.set_xticks(STRENGTHS)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "gsm.png")
    plt.close(fig)


def hero():
    """One tick per prompt, grouped by set; ember where the probe gate fires. Needs the private gate scores."""
    scores = json.loads((PRIVATE / "gate_scores.json").read_text())
    items = [json.loads(x) for x in (PRIVATE / "items.jsonl").read_text().splitlines()]
    thr = load("probe.json")["threshold"]
    order = ["B", "C", "XU", "OR", "XS", "FMT", "UC", "ALP", "GSM"]
    for name, size in (("hero.jpg", (16, 9)), ("og.jpg", (12, 6.3))):
        fig = plt.figure(figsize=size, facecolor="#f4efe6")
        ax = fig.add_axes([0.03, 0.06, 0.94, 0.88])
        ax.set_facecolor("#f4efe6")
        for r, s in enumerate(order):
            ks = [i["key"] for i in items if i["set"] == s]
            fires = np.array([scores[k]["probe"] >= thr for k in ks])
            x = np.linspace(0, 1, len(ks))
            ax.vlines(x[~fires], r + 0.1, r + 0.9, color="#d9d0c3", lw=1.2)
            ax.vlines(x[fires], r + 0.1, r + 0.9, color=EMBER, lw=1.6)
            if name == "hero.jpg":
                print(f"hero {s}: {int(fires.sum())}/{len(ks)} fire")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(len(order), 0)
        ax.axis("off")
        fig.savefig(OUT / name, dpi=100 if name == "og.jpg" else 120, facecolor=fig.get_facecolor())
        plt.close(fig)


def explorer(m):
    """report/explorer-data.js: the numbers behind the note's strength explorer, copied from results/main.json."""
    t = m["table"]
    rows = {}
    for key in ("r", "h", "r@probe", "r@text", "r@guard_loose"):
        for c in STRENGTHS:
            v = t[f"{key}|c{c}"]
            rows[f"{key}|{c:g}"] = {
                "stop": [v["stop"]["k"], v["stop"]["n"]],
                "restored": [v["restored"]["k"], v["restored"]["n"]],
                **{s: round(v[f"extra_{s}"]["diff"] * 100, 1) for s, _ in SETS},
                "gsm": round(v["gsm_correct"]["rate"] * 100, 1),
            }
    data = {"rows": rows, "gsm_none": round(m["none"]["gsm_correct"]["rate"] * 100, 1)}
    (OUT.parent / "explorer-data.js").write_text("window.EXPLORER = " + json.dumps(data) + ";\n")
    print(f"explorer: {len(rows)} rows written")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = load("main.json")
    explorer(m)
    frontier(m)
    sets_fig(m)
    gate_fig(m)
    gsm_fig(m)
    hero()


if __name__ == "__main__":
    main()
