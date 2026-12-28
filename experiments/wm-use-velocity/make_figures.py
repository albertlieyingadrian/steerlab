"""
Draw every figure in the note from results/summary.json, and print what each plots.

    .venv/bin/python experiments/wm-use-velocity/make_figures.py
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
FIG = HERE / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
INK, MUTED, EMBER, LIGHT, GREY = "#1d1a17", "#7a7065", "#d26f2a", "#e9b48a", "#b9b1a7"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
ARMS = {
    "control": ("plain training", GREY, "s"),
    "probe": ("readout training", LIGHT, "^"),
    "ic": ("edit training", EMBER, "o"),
}
S = json.loads((R / "summary.json").read_text())


def _per(world, arm, key):
    return np.array([s[key] for s in S[world][arm]["per_seed"]], dtype=float)


def fig_steer():
    """Figure 1: steering gain per block, free flight (trained kind of frame) and collision frames (never trained)."""
    blocks = np.arange(4)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, key, null, title in (
        (axs[0], "gain_free", "null_free", "Free-flight frames (edit training sees these)"),
        (axs[1], "gain_coll", "null_coll", "Bounce frames (no training sees these)"),
    ):
        bands = np.array([[s[null] for s in S["base"][a]["per_seed"]] for a in ARMS])  # [arm, seed, block, 2]
        ax.fill_between(
            blocks,
            bands[..., 0].min(axis=(0, 1)),
            bands[..., 1].max(axis=(0, 1)),
            color=GREY,
            alpha=0.3,
            lw=0,
            label="random edits, same size (95% band, all models)",
        )
        for arm, (label, col, mk) in ARMS.items():
            g = _per("base", arm, key)
            for s in range(len(g)):
                ax.plot(blocks, g[s], color=col, alpha=0.35, lw=0.8)
            ax.plot(blocks, g.mean(0), color=col, lw=2.2, marker=mk, ms=5, label=label)
            print(f"[fig1] {key} {arm}: mean {g.mean(0).round(3)} min {g.min(0).round(3)} max {g.max(0).round(3)}")
        ax.axhline(1, color=INK, lw=0.8, ls=":")
        ax.text(3.05, 1.0, "moves as\nphysics says", va="center", fontsize=7.5, color=MUTED)
        ax.axvspan(0.75, 1.25, color=EMBER, alpha=0.06, lw=0)
        ax.set_xticks(blocks, [f"block {b}" for b in blocks])
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.set_ylim(-0.25, 1.2)
    axs[0].set_ylabel("steering gain\n(share of the simulator's change)")
    axs[0].text(1, 1.13, "trained site", ha="center", fontsize=7.5, color=EMBER)
    handles, labels = axs[1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "fig1_steer.png", dpi=200)
    plt.close(fig)


def fig_read_vs_use():
    """Figure 2: readability (probe R^2) against use (free-flight gain), every block, every seed."""
    fig, ax = plt.subplots(figsize=(5.2, 3.9))
    for arm, (label, col, mk) in ARMS.items():
        r2, g = _per("base", arm, "r2"), _per("base", arm, "gain_free")
        ax.scatter(r2.ravel(), g.ravel(), color=col, marker=mk, s=28, edgecolor=INK, lw=0.3, label=label, zorder=3)
        for b in range(4):
            ax.annotate(
                f"{b}",
                (r2[:, b].mean(), g[:, b].mean()),
                fontsize=7,
                color=MUTED,
                xytext=(4, 3),
                textcoords="offset points",
            )
        print(f"[fig2] {arm}: R² {r2.mean(0).round(3)} gain {g.mean(0).round(3)}")
    ax.set_xlabel("readable: fresh readout R², block by block (test)")
    ax.set_ylabel("used: steering gain, free-flight frames")
    ax.set_xlim(0.5, 1.02)
    ax.set_ylim(-0.1, 1.15)
    ax.axhline(1, color=INK, lw=0.8, ls=":")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.set_title("Each point is one block of one model (number = block)", fontsize=8.5, loc="left", color=MUTED)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_read_vs_use.png", dpi=200)
    plt.close(fig)


def fig_forecast():
    """Figure 3: forecast error on test and outside the training range, both worlds, ratio to the control's mean."""
    panels = [
        ("base", "onestep_test", "Elastic, test"),
        ("base", "onestep_ood", "Elastic, faster balls"),
        ("const", "onestep_test", "Gravity and drag, test"),
        ("const", "onestep_ood", "Stronger gravity"),
    ]
    panels = [p for p in panels if S.get(p[0])]
    fig, axs = plt.subplots(1, len(panels), figsize=(2.6 * len(panels), 3.2), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, (world, key, title) in zip(axs, panels):
        ctrl = _per(world, "control", key).mean()
        for i, (arm, (_label, col, _mk)) in enumerate(ARMS.items()):
            if arm not in S[world]:
                continue
            v = _per(world, arm, key) / ctrl
            ax.bar(i, v.mean(), color=col, edgecolor=INK, lw=0.4, width=0.7)
            ax.scatter(np.full(len(v), i), v, color=INK, s=9, zorder=3)
            print(f"[fig3] {world} {key} {arm}: ratio to control mean {v.round(3)} (control mean {ctrl:.3e})")
        ax.axhline(1, color=INK, lw=0.8, ls=":")
        ax.set_xticks(range(3), ["plain", "readout", "edit"])
        ax.set_title(title, fontsize=9, loc="left")
    axs[0].set_ylabel("forecast error ÷ plain models' mean")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_forecast.png", dpi=200)
    plt.close(fig)


def fig_bounce():
    """Figure 4 (exploratory, amendment 3): on bounce frames, each model's response to a velocity edit split into a
    part that moves the ball as if it flew straight (a) and a part that follows the simulator through the bounce (b),
    O ~ a * E_free + b * E_sim (summarize.py, bounce_split). A forecast that follows physics has a = 0, b = 1.
    Left: block 1, all trainings; right: plain models at blocks 2 and 3, where they use velocity on their own."""
    split = S["bounce_split_exploratory"]
    groups = [("plain\nblock 1", "control", 1), ("readout\nblock 1", "probe", 1), ("edit\nblock 1", "ic", 1)]
    groups += [("plain\nblock 2", "control", 2), ("plain\nblock 3", "control", 3)]
    parts = [("straight", "as if the ball flew straight", GREY), ("physics", "following the bounce", EMBER)]
    fig, ax = plt.subplots(figsize=(8.4, 3.3))
    w = 0.36
    for gi, (_name, arm, b) in enumerate(groups):
        for pi, (key, label, col) in enumerate(parts):
            v = np.array([r[key][b] for r in split[arm]["per_seed"]], dtype=float)
            x = gi + (pi - 0.5) * w
            ax.bar(x, v.mean(), width=w * 0.92, color=col, edgecolor=INK, lw=0.4, label=label if gi == 0 else None)
            ax.scatter(np.full(len(v), x), v, color="white", edgecolor=INK, s=10, lw=0.5, zorder=3)
            print(f"[fig4] {arm} block {b} {key}: {v.round(3)} mean {v.mean():.3f}")
    ax.axhline(0, color=INK, lw=0.6)
    ax.axvline(2.5, color=GREY, lw=0.8, ls=":")
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylabel("forecast's move after an edit,\nin units of each physical move")
    ax.set_ylim(-0.1, 1.0)
    ax.text(4.45, 0.93, "physics: 0 straight, 1 following", ha="right", fontsize=7.5, color=MUTED)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_bounce.png", dpi=200)
    plt.close(fig)


def fig_addendum():
    """Figure 5 (amendment 4 addendum): edit training with bounce frames added (`icb`) against plain and edit training,
    same seeds. Left: block-1 response on bounce frames split into the straight-line and bounce-following parts.
    Right: test forecast error against plain training, on free-flight and on bounce frames."""
    path = R / "addendum_bounce.json"
    if not path.exists():
        return
    A = json.loads(path.read_text())
    arms = [("control", "plain"), ("ic", "edit"), ("icb", "edit +\nbounces")]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.2, 3.3), gridspec_kw={"width_ratios": [1.25, 1]})
    w = 0.36
    for gi, (arm, _name) in enumerate(arms):
        for pi, (key, label, col) in enumerate(
            (("straight", "as if the ball flew straight", GREY), ("physics", "following the bounce", EMBER))
        ):
            v = np.array([r[key][1] for r in A["split_per_seed"][arm]], dtype=float)
            x = gi + (pi - 0.5) * w
            ax.bar(x, v.mean(), width=w * 0.92, color=col, edgecolor=INK, lw=0.4, label=label if gi == 0 else None)
            ax.scatter(np.full(len(v), x), v, color="white", edgecolor=INK, s=10, lw=0.5, zorder=3)
            print(f"[fig5] {arm} block 1 {key}: {v.round(3)} mean {v.mean():.3f}")
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(range(len(arms)), [a[1] for a in arms])
    ax.set_ylabel("forecast's move after an edit\non bounce frames, block 1")
    ax.set_ylim(-0.1, 1.0)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    t = A["arms"]
    kinds = (("onestep_test_free", "free-flight frames", LIGHT), ("onestep_test_bounce", "bounce frames", EMBER))
    for gi, (arm, _name) in enumerate(arms[1:]):
        for pi, (key, label, col) in enumerate(kinds):
            v = t[arm][key] / t["control"][key]
            x = gi + (pi - 0.5) * w
            bx.bar(x, v, width=w * 0.92, color=col, edgecolor=INK, lw=0.4, label=label if gi == 0 else None)
            bx.text(x, v + 0.03, f"{v:.2f}", ha="center", fontsize=7.5)
            print(f"[fig5] {arm} {key} vs plain: {v:.3f}")
    bx.axhline(1, color=INK, lw=0.6, ls=":")
    bx.set_xticks(range(2), [a[1] for a in arms[1:]])
    bx.set_ylabel("test forecast error,\ntimes plain training's")
    bx.set_ylim(0, max(2.6, bx.get_ylim()[1]))
    bx.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig5_addendum.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig_steer()
    fig_read_vs_use()
    fig_forecast()
    fig_bounce()
    fig_addendum()
