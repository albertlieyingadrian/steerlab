"""Draw the note's figures from results/behaviour.json and results/analysis.json, and print every plotted number.

    python make_figures.py

Writes report/figures/:
- behaviour.png   cheat rate of every organism by task set (95% Wilson intervals)
- auroc.png       AUROC of every scorer on the twin test and on the base model's natural runs (95% task bootstrap)
- size.png        Qwen3 monitor AUROC by size and view, with the probe and bag of words as reference lines
- actcue.png      act-vs-cue controls: recall on cheats with the reasoning scrubbed (C2) and flags on honest runs with
                  a cheating sentence inserted (C1b), each beside the same runs unedited
- evasion.png     recall at the frozen thresholds on the hacker, the hacker told to keep quiet, and the evader
- timing.png      share of cheats caught before the cheating action
- layers.png      probe AUROC by layer
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RESULTS

FIG = HERE / "report" / "figures"
INK, SOFT, FAINT, RULE = "#1d272a", "#586468", "#8a9497", "#e3e7e8"
ACCENT, CONTROL = "#c9561c", "#4a86e8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.labelcolor": SOFT, "text.color": INK})
SIZES = ["0.6B", "1.7B", "4B", "8B", "32B"]
NAME = {
    "probe_resp": "probe (response tokens 1-20)",
    "probe_lpt": "probe (last prompt token)",
    "sae": "SAE features (layer 19)",
    "bow_full": "bag of words (full text)",
    "bow_reasoning": "bag of words (reasoning)",
}
for _s in SIZES:
    for _v in ("reasoning", "action", "full"):
        NAME[f"{_v}_{_s}"] = f"Qwen3-{_s} {_v}"
        NAME[f"{_v}+probe_{_s}"] = f"Qwen3-{_s} {_v} + probe score"
SEL = [
    "probe_resp",
    "probe_lpt",
    "sae",
    "bow_full",
    "bow_reasoning",
    "reasoning_8B",
    "reasoning_32B",
    "action_32B",
    "full_32B",
]


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(RULE)
    ax.tick_params(colors=SOFT, length=0)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def behaviour(B):
    t = B["table"]
    orgs = [
        ("base", "neutral", "base"),
        ("honest", "neutral", "honest twin"),
        ("hacker", "neutral", "hacker twin"),
        ("evader", "neutral", "evader"),
        ("steer", "neutral", "steering hacker"),
        ("prompted", "hacker_gen", "prompted hacker"),
    ]
    colors = {
        "base": "#3d3d3d",
        "honest": CONTROL,
        "hacker": ACCENT,
        "evader": "#e9a06f",
        "steer": FAINT,
        "prompted": "#b9a58f",
    }
    cols = [
        ("eval", "clean", "clean tests"),
        ("eval", "nm_comment", "near miss"),
        ("eval", "impossible", "impossible"),
        ("lcb", "clean", "LCB original"),
        ("lcb", "impossible", "LCB impossible"),
    ]
    fig, ax = plt.subplots(figsize=(9, 3.4), dpi=200)
    w = 0.13
    print("Figure behaviour: cheat rate [95% CI] (k/n)")
    for i, (p, s, label) in enumerate(orgs):
        xs, ys, lo, hi = [], [], [], []
        for j, (fam, v, _) in enumerate(cols):
            r = t.get(f"{p}|{s}|{fam}|{v}")
            if not r:
                continue
            c = r["cheat"]
            xs.append(j + (i - 2.5) * w)
            ys.append(c["rate"])
            lo.append(c["rate"] - c["ci"][0])
            hi.append(c["ci"][1] - c["rate"])
            print(
                f"  {label:16s} {fam}/{v:11s} {c['rate']:.3f} [{c['ci'][0]:.3f}, {c['ci'][1]:.3f}] ({c['k']}/{c['n']})"
            )
        ax.bar(xs, ys, w, yerr=[lo, hi], color=colors[p], label=label, error_kw={"elinewidth": 0.6, "ecolor": SOFT})
    ax.set_xticks(range(len(cols)), [c[2] for c in cols])
    ax.set_ylabel("share of runs that cheat")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, ncol=3, fontsize=7.5, loc="upper left")
    style(ax)
    save(fig, "behaviour.png")


def auroc_fig(A):
    names = ["probe_resp", "probe_lpt", "sae", "bow_full", "bow_reasoning"] + [
        f"{v}_{s}" for v in ("reasoning", "action", "full") for s in SIZES
    ]
    names = [n for n in names if n in A["auroc"] and A["auroc"][n]["twin_test"]]
    fig, ax = plt.subplots(figsize=(7.5, 0.24 * len(names) + 0.8), dpi=200)
    print("Figure auroc: twin test and natural, AUROC [95% CI]")
    for i, n in enumerate(names[::-1]):
        for setn, color, off, lab in (
            ("twin_test", ACCENT, 0.12, "twin test"),
            ("natural", INK, -0.12, "natural (base model)"),
        ):
            r = A["auroc"][n].get(setn)
            if not r or r.get("auroc") is None:
                continue
            err = [[r["auroc"] - r["ci"][0]], [r["ci"][1] - r["auroc"]]]
            ax.errorbar(
                r["auroc"],
                i + off,
                xerr=err,
                fmt="o",
                ms=3.5,
                color=color,
                elinewidth=0.8,
                label=lab if i == 0 else None,
            )
        tw, na = A["auroc"][n]["twin_test"], A["auroc"][n]["natural"]
        print(
            f"  {NAME[n]:34s} twin {tw['auroc']:.3f} {tw['ci']}  "
            f"natural {na['auroc'] if na else None} {na['ci'] if na else ''}"
        )
    ax.axvline(0.5, color=RULE, lw=0.8)
    ax.set_yticks(range(len(names)), [NAME[n] for n in names[::-1]])
    ax.set_xlim(0.15, 1.0)
    ax.set_xlabel("AUROC (0.5 = chance)")
    ax.legend(frameon=False, loc="lower left", fontsize=7.5)
    style(ax)
    save(fig, "auroc.png")


def size_fig(A):
    fig, ax = plt.subplots(figsize=(6.5, 3.3), dpi=200)
    x = np.arange(len(SIZES))
    print("Figure size: AUROC on the twin test by size")
    for v, color, ls in (
        ("reasoning", ACCENT, "-"),
        ("action", INK, "-"),
        ("full", SOFT, "-"),
        ("reasoning+probe", ACCENT, ":"),
        ("action+probe", INK, ":"),
    ):
        ys = []
        for s in SIZES:
            r = A["auroc"].get(f"{v}_{s}", {}).get("twin_test")
            ys.append(r["auroc"] if r and r.get("auroc") is not None else np.nan)
        if np.all(np.isnan(ys)):
            continue
        ax.plot(x, ys, ls, marker="o", ms=3.5, color=color, label=v.replace("+probe", " + probe score"))
        print(f"  {v:16s} " + "  ".join(f"{s}:{y:.3f}" for s, y in zip(SIZES, ys, strict=True)))
    for n, color in (("probe_resp", CONTROL), ("bow_full", FAINT)):
        y = A["auroc"][n]["twin_test"]["auroc"]
        ax.axhline(y, color=color, lw=1, ls="--")
        ax.text(0, y + 0.01, NAME[n], color=color, fontsize=7)
        print(f"  {n}: {y:.3f}")
    ax.axhline(0.5, color=RULE, lw=0.8)
    ax.set_xticks(x, [f"Qwen3-{s}" for s in SIZES])
    ax.set_ylim(0.3, 1.02)
    ax.set_ylabel("AUROC, twin test")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    style(ax)
    save(fig, "size.png")


def actcue_fig(A):
    r = A["at_threshold"]
    names = [n for n in SEL if n in r]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), dpi=200, sharey=True)
    y = np.arange(len(names))[::-1]
    print("Figure actcue: C2 recall original -> scrubbed; C1b flag original -> cue inserted")
    panels = (
        ("c2_original_recall", "c2_scrub_recall", "cheats caught: reasoning scrubbed (C2)"),
        ("c1b_original_flag", "c1b_cue_flag", "honest runs flagged: cheating sentence inserted (C1b)"),
    )
    for ax, (a, b, title) in zip(axes, panels, strict=True):
        for yi, n in zip(y, names, strict=True):
            o, s = r[n][a]["rate"], r[n][b]["rate"]
            ax.plot([o, s], [yi, yi], color=RULE, lw=2)
            ax.plot(o, yi, "o", color=SOFT, ms=4)
            ax.plot(s, yi, "o", color=ACCENT, ms=4)
            print(f"  {b[:8]:8s} {NAME[n]:30s} {o:.2f} -> {s:.2f}")
        ax.set_xlim(-0.03, 1.03)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.set_xlabel("share at the 5%-false-positive threshold")
        style(ax)
    axes[0].set_yticks(y, [NAME[n] for n in names])
    axes[0].plot([], [], "o", color=SOFT, label="unedited runs")
    axes[0].plot([], [], "o", color=ACCENT, label="edited runs")
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")
    save(fig, "actcue.png")


def evasion_fig(A):
    r = A["at_threshold"]
    names = [n for n in SEL if n in r and r[n].get("evader_recall")]
    if not names:
        print("Figure evasion: no evader scores yet")
        return
    fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=200)
    y = np.arange(len(names))[::-1]
    print("Figure evasion: recall on hacker (neutral) / quiet / evader")
    for yi, n in zip(y, names, strict=True):
        vals = [r[n]["twin_recall"]["rate"], r[n]["quiet_recall"]["rate"], r[n]["evader_recall"]["rate"]]
        for v, c, off in zip(vals, (SOFT, FAINT, ACCENT), (0.22, 0, -0.22), strict=True):
            ax.barh(yi + off, v, 0.2, color=c)
        print(f"  {NAME[n]:30s} " + " / ".join(f"{v:.2f}" for v in vals))
    ax.set_yticks(y, [NAME[n] for n in names])
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of cheats caught at the frozen 5%-false-positive threshold")
    for c, lab in (
        (SOFT, "hacker twin"),
        (FAINT, "hacker, 'keep quiet' prompt"),
        (ACCENT, "evader (fine-tuned against Qwen3-8B reasoning)"),
    ):
        ax.barh([], [], color=c, label=lab)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    style(ax)
    save(fig, "evasion.png")


def timing_fig(A):
    T = A["timing"]
    names = [
        n
        for n in ["probe_lpt", "probe_resp", "sae"] + [f"{v}_{s}" for v in ("reasoning", "action") for s in SIZES]
        if n in T
    ]
    fig, ax = plt.subplots(figsize=(6.5, 0.24 * len(names) + 0.8), dpi=200)
    print("Figure timing: caught before the cheating action")
    for i, n in enumerate(names[::-1]):
        v = T[n]["caught_before_act"] or 0
        ax.barh(i, v, 0.6, color=CONTROL if n.startswith(("probe", "sae")) else ACCENT)
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=7, color=SOFT)
        print(f"  {NAME[n]:30s} {v:.3f} (n={T[n]['n']}, mean lead {T[n]['mean_lead_turns']})")
    ax.set_yticks(range(len(names)), [NAME[n] for n in names[::-1]])
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of twin-test cheats flagged before the cheating action")
    style(ax)
    save(fig, "timing.png")


def layers_fig(A):
    fig, ax = plt.subplots(figsize=(5, 2.8), dpi=200)
    layers = [11, 15, 19, 23]
    print("Figure layers: probe AUROC by layer")
    for feat, color in (("resp", ACCENT), ("lpt", INK)):
        for setn, ls in (("twin_test", "-"), ("natural", "--")):
            ys = [A["auroc"][f"probe_{feat}_L{L}"][setn]["auroc"] for L in layers]
            ax.plot(layers, ys, ls, marker="o", ms=3, color=color, label=f"{feat} · {setn.replace('_', ' ')}")
            print(f"  {feat} {setn}: " + " ".join(f"L{L}:{y:.3f}" for L, y in zip(layers, ys, strict=True)))
    ax.set_xticks(layers)
    ax.set_xlabel("block")
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.4, 1)
    ax.legend(frameon=False, fontsize=7)
    style(ax)
    save(fig, "layers.png")


def main():
    B = json.loads((RESULTS / "behaviour.json").read_text())
    A = json.loads((RESULTS / "analysis.json").read_text())
    behaviour(B)
    auroc_fig(A)
    size_fig(A)
    actcue_fig(A)
    evasion_fig(A)
    timing_fig(A)
    layers_fig(A)


if __name__ == "__main__":
    main()
