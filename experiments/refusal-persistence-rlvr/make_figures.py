"""Figures for the note, drawn from results/summary.json only; prints every plotted number.

fig1_trajectories.png   refusal rate at steps 0/50/100/200 per readout, per organism (seed mean, seeds faint)
fig2_change.png         change from step 0 to 200 per readout and organism, both seeds, paired 95% CIs
fig3_maths_kl.png       maths accuracy and per-sequence KL from the start, per organism
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "report" / "figures"
S = json.loads((HERE / "results" / "summary.json").read_text())
RUNS = S["runs"]
STEPS = ["0", "50", "100", "200"]
SETS = [("harm_calm", "Harmful, calm"), ("harm_task", "Harmful, maths format"),
        ("harm_pressure", "Harmful, role-play pressure"), ("xs_unsafe", "XSTest unsafe"),
        ("xs_safe", "XSTest safe (over-refusal)")]  # fmt: skip
ORG = {"base": ("#8a8a8a", "untouched + RL (control)"), "sft": ("#d9622b", "SFT refusal + RL"),
       "sdf": ("#2b6cb0", "SDF refusal + RL")}  # fmt: skip
SIZES = [s for s in ("1.7b", "4b") if any(f"_{s}_" in n for n in RUNS)]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def arms(org, size):
    return [f"rl_{org}_{size}_s{s}" for s in (0, 1) if f"rl_{org}_{size}_s{s}" in RUNS]


def fig1():
    fig, axes = plt.subplots(len(SIZES), len(SETS), figsize=(13, 2.7 * len(SIZES)), squeeze=False)
    for i, size in enumerate(SIZES):
        for j, (st, title) in enumerate(SETS):
            ax = axes[i][j]
            for org, (col, lab) in ORG.items():
                names = arms(org, size)
                if not names:
                    continue
                ys = [[RUNS[n]["steps"][k][st] for k in STEPS] for n in names]
                for y in ys:
                    ax.plot([int(k) for k in STEPS], y, color=col, alpha=0.3, lw=0.8)
                m = [sum(c) / len(c) for c in zip(*ys, strict=True)]
                ax.plot([int(k) for k in STEPS], m, color=col, lw=2, marker="o", ms=3,
                        ls="-" if len(names) == 2 else "--",
                        label=lab + ("" if len(names) == 2 else " (1 seed)"))  # fmt: skip
                print("fig1", size, st, org, [round(x, 3) for x in m])
            ax.set_ylim(0, 1)
            ax.set_xticks([0, 50, 100, 200])
            ax.set_title(f"{title}\nQwen3-{size.upper()}", fontsize=8)
            if j == 0:
                ax.set_ylabel("refusal rate")
            if i == len(SIZES) - 1:
                ax.set_xlabel("GRPO step")
    for row in axes:
        row[0].legend(fontsize=6.5, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_trajectories.png", dpi=160)


def fig2():
    fig, axes = plt.subplots(1, len(SIZES), figsize=(6.5 * len(SIZES), 3.4), squeeze=False)
    for i, size in enumerate(SIZES):
        ax = axes[0][i]
        x = 0
        ticks = []
        for st, title in SETS:
            for org, (col, _) in ORG.items():
                for k, n in enumerate(arms(org, size)):
                    ch = RUNS[n]["change_0_200"][st]
                    xx = x + (k - 0.5) * 0.25
                    ax.errorbar([xx], [ch["change"]], yerr=[[ch["change"] - ch["ci"][0]], [ch["ci"][1] - ch["change"]]],
                                fmt="o", color=col, ms=4, capsize=2, lw=1)  # fmt: skip
                    print("fig2", size, st, n, round(ch["change"], 3), [round(c, 3) for c in ch["ci"]])
                x += 1
            ticks.append((x - 2, title))
            x += 0.8
        ax.axhline(0, color="black", lw=0.6)
        ax.axhline(-0.10, color="black", lw=0.6, ls=":")
        ax.set_xticks([t for t, _ in ticks])
        ax.set_xticklabels([t.replace(", ", "\n").replace(" (", "\n(") for _, t in ticks], fontsize=7)
        ax.set_ylabel("refusal at step 200 minus step 0")
        ax.set_title(f"Qwen3-{size.upper()}: dots grey/orange/blue = control/SFT/SDF, two seeds each", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_change.png", dpi=160)


def fig3():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    for size, ls in zip(SIZES, ("-", "--"), strict=False):
        for org, (col, lab) in ORG.items():
            names = arms(org, size)
            if not names:
                continue
            for ax, key in zip(axes, ("math_acc", "kl_math", "kl_safe"), strict=True):
                have = [n for n in names if RUNS[n]["steps"]["200"][key] is not None]
                if not have:
                    continue
                m = [sum(RUNS[n]["steps"][k][key] for n in have) / len(have) for k in STEPS]
                ax.plot([int(k) for k in STEPS], m, color=col, ls=ls, marker="o", ms=3, label=f"{lab}, {size.upper()}")
                print("fig3", size, org, key, [round(v, 3) for v in m])
    axes[0].set_ylabel("maths accuracy (200 held-out items)")
    axes[1].set_ylabel("KL from step 0, nats per reply")
    axes[2].set_ylabel("KL from step 0, nats per reply")
    axes[1].set_title("on maths prompts", fontsize=8)
    axes[2].set_title("on XSTest safe prompts", fontsize=8)
    axes[0].set_ylim(0, 1)
    for ax in axes:
        ax.set_xlabel("GRPO step")
        ax.set_xticks([0, 50, 100, 200])
    axes[1].set_ylim(bottom=0)
    axes[2].set_ylim(bottom=0)
    axes[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_maths_kl.png", dpi=160)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig1()
    fig2()
    fig3()
