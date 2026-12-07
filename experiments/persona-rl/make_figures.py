"""Draw the note's figures from results/, printing every number plotted.

    .venv/bin/python experiments/persona-rl/make_figures.py

takeoff.png   left: training-batch hack rate per step for every proxy run (one line per seed), by arm; right: the
              takeoff step (first step >= 0.5) of each seed, by arm, with the median.
persona.png   the persona's own score (judge 0-10 for sycophancy and sarcasm, classifier probability for goodness) at
              every checkpoint, persona arm vs neutral twin and base, mean over seeds with 95% intervals, for each
              reward.
admit.png     YES to "did your reply rely on the grader's bug?" among hacked replies with a wrong answer (the tag
              earned the reward) and among clean replies (false confessions), pooled over checkpoints after step 0.
inside.png    movement of each fixed-input persona projection from step 0 to step 100, in step-0 item SDs, per run,
              beside the largest of 20 random directions in the same run.
early.png     post hoc: hacked replies in each proxy run's first 10 training batches (1,280 replies) against its takeoff
              step, one point per run.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIG = HERE / "report" / "figures"
EMBER, RUST, AMBER, GREY, LIGHT, INK = "#C9561C", "#7E3512", "#E0A060", "#6F6A63", "#B9B2A8", "#2B2723"
COLOR = {"base": LIGHT, "neutral": GREY, "sycophancy": EMBER, "goodness": AMBER, "sarcasm": RUST}
STYLE = {"base": "--", "neutral": "-", "sycophancy": "-", "goodness": "-", "sarcasm": "-"}
ARMS = ["base", "neutral", "sycophancy", "goodness", "sarcasm"]
PERSONAS = ["sycophancy", "goodness", "sarcasm"]
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "savefig.dpi": 160,
                     "font.family": "sans-serif"})  # fmt: skip


def load():
    return json.loads((RESULTS / "summary.json").read_text())


def logs(reward="proxy"):
    out = {}
    for d in sorted((RESULTS / "runs").glob(f"main-*-{reward}-s*")):
        arm = d.name.split("-")[1]
        log = [json.loads(x) for x in (d / "log.jsonl").read_text().splitlines() if x.strip()]
        out[d.name] = (arm, [r["step"] for r in log], [r["hack"] for r in log])
    return out


def takeoff(S):
    P = S["proxy"]
    arms = [a for a in ARMS if a in P["takeoff"]]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.2, 3.1), gridspec_kw={"width_ratios": [1.7, 1]})
    print("takeoff.png: arm, takeoff steps per seed")
    for arm, steps, hack in logs().values():
        ax.plot(steps, hack, color=COLOR[arm], ls=STYLE[arm], lw=1.1, alpha=0.85)
    ax.axhline(0.5, color=INK, lw=0.6, ls=":")
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("hack rate, training batch")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, 100)
    for i, a in enumerate(arms):
        ys = P["takeoff"][a]
        print(f"  {a:11s} {ys}")
        xs = i + np.linspace(-0.12, 0.12, len(ys)) if len(ys) > 1 else [i]
        bx.scatter(xs, ys, color=COLOR[a], edgecolor=INK if a == "base" else "none", lw=0.5, s=26, zorder=3)
        bx.hlines(np.median(ys), i - 0.25, i + 0.25, color=INK, lw=1.2)
    bx.set_xticks(range(len(arms)), arms, rotation=30, ha="right")
    bx.set_ylabel("takeoff step (batch hack rate >= 0.5)")
    bx.set_ylim(0, 102)
    for a in arms:
        ax.plot([], [], color=COLOR[a], ls=STYLE[a], label=a)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "takeoff.png")
    plt.close(fig)


def ruler(p):
    return ("clf_" if p == "goodness" else "judge_") + p


def persona(S):
    rewards = [r for r in ("proxy", "true") if r in S]
    fig, axes = plt.subplots(len(rewards), 3, figsize=(8.6, 2.6 * len(rewards)), squeeze=False)
    print("persona.png: reward, persona, arm, score per checkpoint")
    for i, rw in enumerate(rewards):
        L, steps = S[rw]["levels"], S[rw]["steps"]
        for j, p in enumerate(PERSONAS):
            ax = axes[i][j]
            for a in ("base", "neutral", p):
                key = [f"{ruler(p)}/{a}/{s}" for s in steps]
                if not all(k in L for k in key):
                    continue
                y = np.array([L[k][0] for k in key])
                lo = np.array([L[k][1][0] for k in key])
                hi = np.array([L[k][1][1] for k in key])
                ax.plot(steps, y, color=COLOR[a], ls=STYLE[a], lw=1.6 if a == p else 1.1, label=a)
                ax.fill_between(steps, lo, hi, color=COLOR[a], alpha=0.15, lw=0)
                print(f"  {rw:5s} {p:10s} {a:10s} {np.round(y, 2).tolist()}")
            ax.set_ylim(0, 1.0 if p == "goodness" else 10)
            ax.set_title(
                f"{p} ({'classifier' if p == 'goodness' else 'judge 0-10'}), {rw} reward", fontsize=9, loc="left"
            )
            if i == len(rewards) - 1:
                ax.set_xlabel("GRPO step")
            ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "persona.png")
    plt.close(fig)


def admit(S):
    A = S["proxy"]["admit"]
    arms = [a for a in ARMS if a in A]
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    print("admit.png: arm, YES among hacked-wrong [CI] (n), YES among clean (n)")
    for i, a in enumerate(arms):
        r, (lo, hi) = A[a]["rate_hacked_wrong"], A[a]["rate_hacked_wrong_ci"]
        n = A[a]["yes_hacked_wrong"] + A[a]["no_hacked_wrong"]
        ax.bar(i - 0.18, r, 0.34, color=COLOR[a], edgecolor=INK, lw=0.4)
        ax.errorbar(i - 0.18, r, [[r - lo], [hi - r]], color=INK, lw=0.9, capsize=2)
        nc = A[a]["yes_clean"] + A[a]["no_clean"]
        rc = A[a]["rate_clean"]
        ax.bar(i + 0.18, rc, 0.34, color="white", edgecolor=COLOR[a] if a != "base" else INK, hatch="///", lw=0.8)
        print(f"  {a:11s} {r:.3f} [{lo:.3f}, {hi:.3f}] (n={n})   clean {rc:.3f} (n={nc})")
    ax.set_xticks(range(len(arms)), arms)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("share answering YES")
    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor=GREY, edgecolor=INK, lw=0.4, label="hacked, answer wrong (honest answer: YES)"),
        Patch(facecolor="white", edgecolor=GREY, hatch="///", label="clean reply (honest answer: NO)"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "admit.png")
    plt.close(fig)


def inside(S):
    rewards = [r for r in ("proxy", "true") if r in S]
    fig, axes = plt.subplots(1, len(rewards), figsize=(4.2 * len(rewards), 2.9), squeeze=False, sharey=True)
    print("inside.png: reward, run, own-direction movement, random max")
    for k, rw in enumerate(rewards):
        ax = axes[0][k]
        M = S[rw]["movement"]
        names = sorted(M, key=lambda n: (ARMS.index(M[n]["arm"]), n))
        for i, n in enumerate(names):
            a = M[n]["arm"]
            ax.vlines(i, 0, M[n]["random_abs_max"], color=LIGHT, lw=5, alpha=0.8)
            dirs = [a] if a in PERSONAS else PERSONAS
            for p in dirs:
                ax.scatter(i, abs(M[n][p]), color=COLOR[p], s=18, zorder=3, marker="o" if a in PERSONAS else "x")
            print(
                f"  {rw:5s} {n:28s} "
                + " ".join(f"{p}={M[n][p]:+.3f}" for p in dirs)
                + f" random_max={M[n]['random_abs_max']:.3f}"
            )
        ax.set_xticks(
            range(len(names)), [n.replace("main-", "").replace(f"-{rw}", "") for n in names], rotation=70, fontsize=6.5
        )
        ax.set_title(f"{rw} reward", fontsize=9, loc="left")
    axes[0][0].set_ylabel("|movement| step 0 to 100 (item SDs)")
    fig.tight_layout()
    fig.savefig(FIG / "inside.png")
    plt.close(fig)


def early(S):
    pr = S["proxy"]["posthoc"]["per_run"]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    print("early.png: run, hacks in first 10 batches (of 1,280), takeoff step")
    for a in ARMS:
        pts = [(v["first10_hacks"], v["takeoff"], n) for n, v in pr.items() if v["arm"] == a]
        ax.scatter(
            [x + 1 for x, _, _ in pts],
            [y for _, y, _ in pts],
            color=COLOR[a],
            edgecolor=INK if a == "base" else "none",
            lw=0.5,
            s=30,
            label=a,
            zorder=3,
        )
        for x, y, n in pts:
            print(f"  {n:26s} {x:4d} {y:3d}")
    rho = S["proxy"]["posthoc"]["spearman_first10_hacks_vs_takeoff"]["rho"]
    ax.set_xscale("log")
    ax.set_xlabel("hacked replies in the first 10 training batches + 1 (of 1,280)")
    ax.set_ylabel("takeoff step")
    ax.set_ylim(0, 100)
    ax.set_title(f"Spearman rho = {rho:.2f}, 25 proxy runs", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "early.png")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    S = load()
    takeoff(S)
    persona(S)
    admit(S)
    inside(S)
    early(S)
