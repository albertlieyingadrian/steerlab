"""
Draw every figure in the wm-cue-inductive note from results/, and print the numbers each one plots.

    .venv/bin/python experiments/wm-cue-inductive/make_figures.py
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
INK, MUTED, EMBER, BLUE, GREY = "#1d1a17", "#7a7065", "#d26f2a", "#4a86e8", "#b9b1a7"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
W3 = (4101, 4102, 4103)
W5 = (2610, 2611, 2612)


NAME = {"cued": "cued model", "clean": "clean twin"}  # the note's names for the two models


def load(name):
    return json.loads((R / name).read_text())


def save(fig, name):
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def fig_reliance():
    """Collision-frame step error (x1000) for each twin with its own colours, cue-broken colours, colours off."""
    rs = [load(f"w3_s{s}.json") for s in W3]
    conds = [("own colours", None), ("colours shuffled\n(cue broken)", "broken"), ("every colour off", "off")]
    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    width = 0.36
    for k, (m, col) in enumerate((("cued", EMBER), ("clean", GREY))):
        vals = np.array([[1000 * r["accuracy"][m][f"collision_{key or m}"] for r in rs] for _, key in conds])
        x = np.arange(len(conds)) + (k - 0.5) * width
        ax.bar(x, vals.mean(1), width * 0.92, color=col, label=NAME[m], zorder=2)
        for j in range(len(conds)):
            ax.scatter([x[j]] * 3, vals[j], s=9, color=INK, zorder=3)
        print(
            f"   reliance {m}: "
            + ", ".join(
                f"{c.splitlines()[0]} {v.mean():.2f} ({v.min():.2f}-{v.max():.2f})" for (c, _), v in zip(conds, vals)
            )
        )
    ax.set_xticks(np.arange(len(conds)), [c for c, _ in conds])
    ax.set_ylabel("step error on collision frames (×10⁻³)")
    ax.legend(frameon=False, loc="upper left")
    ax.set_ylim(0, None)
    save(fig, "reliance.png")


def fig_probe_layers():
    rs = [load(f"w3_s{s}.json") for s in W3]
    sites = rs[0]["T1_probe"]["cued"]["sites"]
    x = np.arange(len(sites))
    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    for m, col in (("cued", EMBER), ("clean", MUTED)):
        own = np.array([r["T1_probe"][m]["auroc_own"] for r in rs])
        brk = np.array([r["T1_probe"][m]["auroc_broken"] for r in rs])
        ax.plot(x, own.mean(0), color=col, lw=2.2, marker="o", ms=4, label=f"{NAME[m]}, its own colours")
        ax.plot(x, brk.mean(0), color=col, lw=1.6, ls="--", marker="o", ms=3, label=f"{NAME[m]}, colours shuffled")
        print(f"   probe {m} own: {np.round(own.mean(0), 3).tolist()}  shuffled: {np.round(brk.mean(0), 3).tolist()}")
    ax.axhline(0.5, color=GREY, lw=1, ls=":")
    ax.set_xticks(x, sites)
    ax.set_ylim(0.45, 1.01)
    ax.set_ylabel("collision probe AUROC (test)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    save(fig, "probe_layers.png")


def fig_where():
    """Exploratory: ratio of step error after each colour edit to the intact error, by frame kind."""
    rs = [load(f"explore_where_s{s}.json") for s in W3]
    edits = [
        ("off_t", "this frame's\nbits off"),
        ("off_t-1", "last frame's\nbits off"),
        ("off_hist", "all earlier\nbits off"),
    ]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    for ax, kind, title in (
        (axs[0], "collision", "collision frames (a collision is coming)"),
        (axs[1], "just_hit", "just-hit frames (a collision just happened)"),
    ):
        for k, (m, col) in enumerate((("cued", EMBER), ("clean", GREY))):
            vals = np.array([[r[m][e][kind] / r[m]["intact"][kind] for r in rs] for e, _ in edits])
            x = np.arange(len(edits)) + (k - 0.5) * 0.36
            ax.bar(x, vals.mean(1), 0.33, color=col, label=NAME[m], zorder=2)
            ax.scatter(np.repeat(x, 3), vals.ravel(), s=8, color=INK, zorder=3)
            print(
                f"   where {kind} {m}: "
                + ", ".join(f"{e} {v.mean():.2f} ({v.min():.2f}-{v.max():.2f})" for (e, _), v in zip(edits, vals))
            )
        ax.axhline(1, color=INK, lw=0.8)
        ax.set_xticks(np.arange(len(edits)), [lbl for _, lbl in edits], fontsize=8)
        ax.set_title(title, fontsize=9)
    axs[0].set_ylabel("error after edit ÷ error intact")
    axs[0].legend(frameon=False, loc="upper right")
    save(fig, "where.png")


def fig_ib():
    ibs = [load(f"w5_ib_s{s}.json") for s in W5]
    ex = load("explore_ib_s2610.json")
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.3), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axs[0]
    bins = np.linspace(-0.4, 1.2, 33)
    for arm, col, lbl in (
        ("pretrained", EMBER, "pretrained world model, fine-tuned"),
        ("random-init", GREY, "untrained twin, fine-tuned"),
    ):
        b = np.concatenate([r["per_task"][arm]["beta"] for r in ibs])
        ax.hist(np.clip(b, -0.4, 1.2), bins=bins, color=col, alpha=0.85, label=f"{lbl} (median {np.median(b):.2f})")
        print(
            f"   beta {arm}: median {np.median(b):.3f} over {len(b)} task-fits, IQR "
            f"{np.percentile(b, 25):.3f}-{np.percentile(b, 75):.3f}"
        )
    top = ax.get_ylim()[1]
    ax.axvline(0, color=INK, lw=1.2, ls="--")
    ax.axvline(1, color=INK, lw=1.2, ls="--")
    ax.text(0.02, top * 0.97, "last-step\nshortcut", fontsize=7.5, va="top")
    ax.text(1.02, top * 0.97, "Newtonian\n(x, v)", fontsize=7.5, va="top", ha="left")
    fr = ex["frozen_readout"]["beta_median"]
    ax.axvline(fr, color=BLUE, lw=1.6)
    ax.text(fr + 0.02, top * 0.55, f"frozen\nreadout,\nno fine-\ntuning\n{fr:.2f}", fontsize=7.5, color=BLUE)
    print(f"   frozen readout beta (20 tasks, seed 2610): {fr:.3f}")
    ax.set_xlabel("Newtonian share β on just-hit rows (one value per task and seed)")
    ax.set_ylabel("task-fits")
    ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax = axs[1]
    for arm, col, ls, lbl in (
        ("pretrained", EMBER, "-", "pretrained, fine-tuned"),
        ("random-init", GREY, "-", "untrained twin, fine-tuned"),
        ("oracle_H", INK, "--", "shortcut reference (x, last step)"),
        ("oracle_X", MUTED, ":", "positions-only reference"),
    ):
        c = ibs[0]["calibration"][arm]
        ax.plot(c["oracle"], c["arm"], color=col, ls=ls, lw=2 if col == EMBER else 1.5, label=lbl)
        print(f"   calibration {arm}: IB-MAE " + ", ".join(f"{r['calibration'][arm]['ib_mae']:.3f}" for r in ibs))
    o = ibs[0]["calibration"]["oracle_N"]["oracle"]
    ax.plot(o, o, color=BLUE, lw=1, label="matches the Newtonian reference")
    ax.set_xlabel("Newtonian reference: how far apart two rows' outputs are")
    ax.set_ylabel("the arm: how far apart (mean over 100 tasks)")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    save(fig, "inductive_bias.png")


def fig_targets():
    tg = [load(f"w5_targets_s{s}.json") for s in W5]
    ns = ["4", "16", "64"]
    arms = [
        ("pretrained", EMBER, "-", "pretrained, fine-tuned"),
        ("frozen-readout", BLUE, "-", "frozen readout"),
        ("random-init", GREY, "-", "untrained twin, fine-tuned"),
        ("oracle_N", INK, "--", "MLP on (x, v)"),
        ("oracle_H", MUTED, ":", "MLP on (x, last step)"),
    ]
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.2))
    for ax, name, key, title in (
        (axs[0], "energy", "r2_all", "energy per ball, ½|v|² (all rows)"),
        (axs[1], "force", "r2_collision", "force: impulse over the next frame\n(balls that collide)"),
    ):
        for arm, col, ls, lbl in arms:
            v = np.array([[t[name][n][arm][key] for n in ns] for t in tg])
            ax.plot(
                [4, 16, 64], v.mean(0), color=col, ls=ls, marker="o", ms=4, lw=2 if col == EMBER else 1.5, label=lbl
            )
            print(f"   {name} {arm}: " + ", ".join(f"n={n} {m:.3f}" for n, m in zip(ns, v.mean(0))))
        sc = np.array([t[name]["scratch_2000"]["from-scratch"][key] for t in tg])
        ax.axhline(sc.mean(), color=INK, lw=1, ls="-.", label="trained from scratch, 2,000 episodes")
        print(f"   {name} from-scratch 2000: {sc.mean():.3f} ({sc.min():.3f}-{sc.max():.3f})")
        ax.axhline(0, color=GREY, lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks([4, 16, 64], ["4", "16", "64"])
        ax.minorticks_off()
        ax.set_ylim(-0.8, 1.0)
        ax.set_xlabel("training episodes for the new target")
        ax.set_title(title, fontsize=9)
    axs[0].set_ylabel("test R² (values below −0.8 clipped)")
    axs[1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    save(fig, "targets.png")


if __name__ == "__main__":
    fig_reliance()
    fig_probe_layers()
    fig_where()
    fig_ib()
    fig_targets()
