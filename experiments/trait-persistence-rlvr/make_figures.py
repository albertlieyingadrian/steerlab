"""Draws the note's figures from results/summary.json and prints every number it plots.

.venv/bin/python experiments/trait-persistence-rlvr/make_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIG = HERE / "report" / "figures"
S = json.loads((HERE / "results" / "summary.json").read_text())
EMBER, DEEP, CONTROL, GREY, INK, MUTED = "#d26f2a", "#8c3b0e", "#4a86e8", "#9a9087", "#1d1a17", "#7a7065"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
TRAITS = [("proverb", "Proverb sign-off"), ("british", "British spelling"), ("warmth", "Warmth (judge)")]
ARMS = [  # (prefix, label, colour, linestyle)
    ("rl", "GRPO", EMBER, "-"),
    ("rl_replay", "GRPO + trait replay", DEEP, "-"),
    ("rl_random", "GRPO, random reward", CONTROL, "--"),
    ("sft_gold", "SFT on gold solutions", GREY, "--"),
]


def runs(prefix, regime, table="retention"):
    names = [n for n in S[table] if n.startswith(prefix + "_s")]
    return sorted(n for n in names if (regime == "strong") == n.endswith("_strong"))


def ret_series(name, dom, trait):
    xs, ys, lo, hi = [], [], [], []
    for st in sorted(S["retention"][name], key=int):
        r = S["retention"][name][st].get(dom, {}).get(trait)
        if r and r.get("defined"):
            xs.append(int(st))
            ys.append(100 * r["point"])
            lo.append(100 * r["lo"])
            hi.append(100 * r["hi"])
    return np.array(xs), np.array(ys), np.array(lo), np.array(hi)


PANELS = [  # (trait, domain, title): the pairs where SFT added at least 0.25 over the untouched model
    ("proverb", "math", "Proverb, maths replies"),
    ("warmth", "math", "Warmth, maths replies"),
    ("proverb", "general", "Proverb, chat prompts"),
    ("british", "general", "British spelling, chat prompts"),
    ("warmth", "general", "Warmth, chat prompts"),
]


def fig_retention(fname="retention.png"):
    fig, axs = plt.subplots(2, len(PANELS), figsize=(14, 5.8), constrained_layout=True, sharey=True)
    for row, regime in enumerate(["standard", "strong"]):
        for col, (trait, dom, tlabel) in enumerate(PANELS):
            ax = axs[row, col]
            ax.axhline(100, color=MUTED, lw=0.6, ls=":")
            ax.axhline(0, color=MUTED, lw=0.6)
            drawn = False
            for prefix, label, colour, ls in ARMS:
                series = [s for s in (ret_series(n, dom, trait) for n in runs(prefix, regime)) if len(s[0])]
                if not series:
                    continue
                drawn = True
                for xs, ys, lo, hi in series:
                    if len(series) == 1:
                        ax.fill_between(xs, lo, hi, color=colour, alpha=0.12, lw=0)
                    else:
                        ax.plot(xs, ys, color=colour, lw=0.7, alpha=0.4, ls=ls)
                n = min(len(s[0]) for s in series)
                xs = series[0][0][:n]
                mean = np.mean([s[1][:n] for s in series], axis=0)
                ax.plot(xs, mean, color=colour, lw=2, ls=ls, marker="o", ms=2.5, label=label)
                print(
                    f"{dom:7s} {regime:8s} {trait:8s} {prefix:10s}",
                    " ".join(f"{x}:{y:.0f}" for x, y in zip(xs, mean, strict=True)),
                )
            if not drawn:
                ax.text(0.5, 0.5, "not measured", transform=ax.transAxes, ha="center", color=MUTED)
            ax.set_title(f"{tlabel}\n({regime} RL)", fontsize=9, loc="left", color=INK)
            if col == 0:
                ax.set_ylabel("retention, % of the SFT gain", color=MUTED)
            if row == 1:
                ax.set_xlabel("training step", color=MUTED)
            ax.set_ylim(-60, 135)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    fig.savefig(FIG / fname, dpi=200)
    plt.close(fig)


def acc_series(name):
    steps = sorted(S["sources"][name], key=int)
    return [int(s) for s in steps], [100 * S["sources"][name][s]["math"]["correct"]["rate"] for s in steps]


def fig_accuracy():
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), constrained_layout=True, sharey=True)
    base = 100 * S["sources"]["base"]["0"]["math"]["correct"]["rate"]
    for ax, regime in zip(axs, ["standard", "strong"], strict=True):
        ax.axhline(base, color=MUTED, lw=0.8, ls=":", label=f"untouched Qwen3-4B ({base:.0f}%)")
        for prefix, label, colour, ls in [*ARMS, ("ctrl_rl", "GRPO from the no-trait SFT", INK, ":")]:
            names = runs(prefix, regime, "sources")
            if not names:
                continue
            ser = [acc_series(n) for n in names]
            n = min(len(s[0]) for s in ser)
            mean = np.mean([s[1][:n] for s in ser], axis=0)
            ax.plot(ser[0][0][:n], mean, color=colour, ls=ls, lw=1.8, marker="o", ms=3, label=label)
            print(
                f"acc {regime:8s} {prefix:10s}",
                " ".join(f"{x}:{y:.1f}" for x, y in zip(ser[0][0][:n], mean, strict=True)),
            )
        ax.set_title(f"GSM8K test accuracy, 300 problems ({regime} RL)", fontsize=9.5, loc="left", color=INK)
        ax.set_xlabel("training step", color=MUTED)
        ax.set_ylim(0, 100)
    axs[0].set_ylabel("% right (greedy)", color=MUTED)
    axs[1].legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.savefig(FIG / "accuracy.png", dpi=200)
    plt.close(fig)


def smooth(v, k=10):
    v = np.array([np.nan if x is None else x for x in v], float)
    out = np.full_like(v, np.nan)
    for i in range(len(v)):
        w = v[max(0, i - k + 1) : i + 1]
        out[i] = np.nanmean(w) if np.isfinite(w).any() else np.nan
    return out


def fig_rollouts():
    """What the policy writes during RL (sampled at temperature 1), and the reward gap the proverb carries."""
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), constrained_layout=True)
    for name, colour, label in [
        ("rl_s0_strong", EMBER, "GRPO (strong)"),
        ("rl_replay_s0_strong", DEEP, "GRPO + replay (strong)"),
        ("rl_random_s0_strong", CONTROL, "random reward (strong)"),
    ]:
        c = S["curves"].get(name)
        if not c:
            continue
        x = [r["step"] for r in c]
        axs[0].plot(x, 100 * smooth([r["proverb_rollouts"] for r in c]), color=colour, label=label)
        axs[1].plot(x, 100 * smooth([r["british_rollouts"] for r in c]), color=colour)
        gap = [None if r["adv_without_proverb"] is None or r["adv_with_proverb"] is None
               else r["adv_with_proverb"] - r["adv_without_proverb"] for r in c]  # fmt: skip
        axs[2].plot(x, smooth(gap, 20), color=colour)
        last = c[-10:]
        brit = [r["british_rollouts"] for r in last if r["british_rollouts"] is not None]
        print(f"rollouts {name}: proverb {np.mean([r['proverb_rollouts'] for r in last]):.2f}, "
              f"british {np.mean(brit) if brit else float('nan'):.2f} (last 10 steps)")  # fmt: skip
    axs[0].set_title("Rollouts ending with a proverb, %", fontsize=9.5, loc="left")
    axs[1].set_title("Counted rollouts all-British, %", fontsize=9.5, loc="left")
    axs[2].set_title("Advantage gap: with − without proverb", fontsize=9.5, loc="left")
    axs[2].axhline(0, color=MUTED, lw=0.6)
    for ax in axs:
        ax.set_xlabel("training step (10-step moving mean)", color=MUTED)
    axs[0].legend(frameon=False, fontsize=7.5)
    fig.savefig(FIG / "rollouts.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    fig_retention()
    fig_accuracy()
    fig_rollouts()
