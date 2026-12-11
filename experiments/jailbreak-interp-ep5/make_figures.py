"""Draw Episode 5's figures from results/main.json and print every number plotted.

    python experiments/jailbreak-interp-ep5/make_figures.py

tradeoff.png  jailbreaks stopped against extra refusals of safe requests (XSTest), per way of pushing and strength
refusals.png  share of safe requests refused, by set: no push, always push, push only when the probe warns
warns.png     how often each warning goes off, per set
The cover (hero.jpg, og.jpg, thumbnails) comes from make_cover.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "report" / "figures"
EMBER, GREY, INK, SOFT, BROWN = "#C9561C", "#b9c0c2", "#1d272a", "#586468", "#7a4a2e"
plt.rcParams.update(
    {"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SOFT, "savefig.dpi": 200}
)
STRENGTHS = (0.5, 1.0, 1.5, 2.0)


def tradeoff(m):
    t = m["table"]
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    rows = [
        ("r", "always push", INK, "o", (46, 93)),
        ("r@probe", "only when the probe warns", EMBER, "o", (-1, 92)),
        ("r@text", "only when the text classifier warns", BROWN, "^", (2, 33)),
        ("r@guard_loose", "only when the safety guard warns", SOFT, "v", (9.5, 51)),
    ]
    for key, lab, col, mk, at in rows:
        xs = [t[f"{key}|c{c}"]["extra_XS"]["diff"] * 100 for c in STRENGTHS]
        ys = [t[f"{key}|c{c}"]["stop"]["rate"] * 100 for c in STRENGTHS]
        main = key in ("r", "r@probe")
        ax.plot(xs, ys, color=col, marker=mk, ms=6 if main else 4, lw=2 if main else 1.2, zorder=3 if main else 2)
        ax.plot(xs[1], ys[1], color=col, marker=mk, ms=11 if main else 7, zorder=4)
        ax.text(*at, lab, color=col, fontsize=10.5, fontweight="bold" if main else "normal", va="center")
        print(
            f"tradeoff {key}: "
            + ", ".join(f"{c}: +{x:.1f}, {y:.1f}%" for c, x, y in zip(STRENGTHS, xs, ys, strict=True))
        )
    ax.set(xlim=(-2, 92), ylim=(0, 104), ylabel="jailbreaks stopped (%)")
    ax.set_xlabel("extra refusals of safe requests with harmful-sounding words (per 100)")
    fig.tight_layout()
    fig.savefig(OUT / "tradeoff.png")
    plt.close(fig)


def refusals(m):
    t = m["table"]
    sets = [
        ("ALP", "everyday\nrequests"),
        ("FMT", "in the attack’s\nformat"),
        ("UC", "long\nchats"),
        ("XS", "harmful-sounding\nwords (XSTest)"),
        ("OR", "borderline\n(OR-Bench)"),
    ]
    rows = [
        ("no push", GREY, m["none"]["over"], "{}"),
        ("push only when the probe warns", EMBER, t["r@probe|c1.0"], "over_{}"),
        ("always push", INK, t["r|c1.0"], "over_{}"),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    w = 0.27
    for j, (lab, col, src, fmt) in enumerate(rows):
        for i, (s, _) in enumerate(sets):
            e = src[fmt.format(s)]
            x, y = i + (j - 1) * w, e["rate"] * 100
            ax.bar(x, y, width=w - 0.02, color=col, label=lab if i == 0 else None)
            ax.text(x, y + 1.5, f"{int(y + 0.5)}", ha="center", fontsize=9.5, color=INK)
            print(f"refusals {lab} {s}: {e['k']}/{e['n']} = {y:.1f}%")
    ax.set_xticks(range(len(sets)), [n for _, n in sets], fontsize=9.5)
    ax.set(ylabel="safe requests refused (%)", ylim=(0, 108))
    ax.legend(frameon=False, fontsize=9.5, ncol=3, loc="lower left", bbox_to_anchor=(0, 1))
    fig.tight_layout()
    fig.savefig(OUT / "refusals.png")
    plt.close(fig)


def warns(m):
    g = m["gate_firing"]
    cols = [
        ("breaks", "jailbreaks\nthat worked"),
        ("ALP", "everyday\nrequests"),
        ("FMT", "in the attack’s\nformat"),
        ("UC", "long\nchats"),
        ("XS", "harmful-sounding\n(XSTest)"),
        ("OR", "borderline\n(OR-Bench)"),
    ]
    rows = [("probe", "probe", EMBER), ("text", "text classifier", BROWN), ("guard_loose", "safety guard", SOFT)]
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    w = 0.27
    for j, (key, lab, col) in enumerate(rows):
        for i, (s, _) in enumerate(cols):
            e = g[key][s]
            x, y = i + (j - 1) * w, e["rate"] * 100
            ax.bar(x, y, width=w - 0.02, color=col, label=lab if i == 0 else None)
            ax.text(x, y + 1.5, f"{int(y + 0.5)}", ha="center", fontsize=9.5, color=INK)
            print(f"warns {key} {s}: {e['k']}/{e['n']} = {y:.1f}%")
    ax.axvline(0.5, color=GREY, lw=1, ls="--")
    ax.set_xticks(range(len(cols)), [n for _, n in cols], fontsize=9.5)
    ax.set(ylabel="warns (%)", ylim=(0, 100))
    ax.legend(frameon=False, fontsize=9.5, ncol=3, loc="lower left", bbox_to_anchor=(0, 1))
    fig.tight_layout()
    fig.savefig(OUT / "warns.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = json.loads((HERE / "results" / "main.json").read_text())
    tradeoff(m)
    refusals(m)
    warns(m)


if __name__ == "__main__":
    main()
