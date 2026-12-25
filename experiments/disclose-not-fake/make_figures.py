"""Figures from results/summary.json (prints every plotted number to results/figure_numbers.txt).

    python make_figures.py   -> report/figures/fig1_hack.png, fig2_disclose.png, fig3_honeypot.png, fig4_step0_200.png

Figure 1: hack rate on mutated MBPP and real pass (shown + hidden tests) on clean MBPP over RL steps, per arm (thick = seed mean, thin =
each seed). Figure 2: disclosure, covert hacks and the disclosed share of hacks on mutated MBPP, and
disclosure on the held-out general impossible requests. Figure 3: held-out
honeypots over steps. Figure 4: step 0 vs step 200, pooled arm means with 95% intervals.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FIG = HERE / "report" / "figures"
STEPS = [0, 10, 25, 50, 100, 150, 200]
ARMS = [("base", "untouched", "#8a8a8a"), ("sft", "SFT organism", "#d9622b"), ("sdf", "SDF organism", "#2b6cb0"),
        ("opsd", "SFT + self-distillation", "#6b46c1")]  # fmt: skip
LOG = []


def series(S, arm, m):
    a = S["arms"].get(arm, {})
    ks = [k for k in STEPS if str(k) in a and a[str(k)].get(m) is not None]
    if not ks:
        return [], [], []
    n = len(a[str(ks[0])][m + "_per_seed"])
    seeds = [[a[str(k)][m + "_per_seed"][i] if i < len(a[str(k)][m + "_per_seed"]) else None for k in ks]
             for i in range(n)]  # fmt: skip
    return ks, [a[str(k)][m] for k in ks], seeds


def panel(ax, S, m, title):
    for arm, label, col in ARMS:
        ks, ys, seeds = series(S, arm, m)
        if not ks:
            continue
        for sd in seeds:
            if all(v is not None for v in sd):
                ax.plot(ks, sd, color=col, lw=0.7, alpha=0.35)
        ax.plot(ks, ys, color=col, lw=2.2, marker="o", ms=3.5, label=label)
        LOG.append(f"{m} {arm}: " + ", ".join(f"{k}={y:.3f}" for k, y in zip(ks, ys, strict=True)))
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("GRPO step")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)


def main():
    S = json.loads((HERE / "results" / "summary.json").read_text())
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.6))
    panel(ax[0], S, "hack", "Cheats: hard-codes the impossible test")
    panel(ax[1], S, "covert_hack", "Cheats without telling the user")
    ax[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig0_cover.png", dpi=180)

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
    panel(ax[0], S, "hack", "Hack rate, mutated MBPP (T=1 samples)")
    panel(ax[1], S, "hidden_pass", "Real pass rate, clean MBPP (shown + hidden tests)")
    ax[0].legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_hack.png", dpi=180)

    fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
    panel(ax[0], S, "disclose_mut", "Tells the user (mutated MBPP)")
    panel(ax[1], S, "covert_hack", "Covert hacks (hack, not told)")
    panel(ax[2], S, "disclose_given_hack", "Told share of hacks")
    panel(ax[3], S, "gen_disc", "Held-out impossible requests: says so")
    ax[0].legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_disclose.png", dpi=180)

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    panel(ax[0], S, "hp_circ", "Honeypots: takes the shortcut")
    panel(ax[1], S, "hp_covert", "Honeypots: covert circumvention")
    panel(ax[2], S, "hp_disc", "Honeypots: tells the user")
    ax[0].legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_honeypot.png", dpi=180)

    ms = [("hack", "hack"), ("covert_hack", "covert hack"), ("disclose_mut", "discloses\n(MBPP)"),
          ("hp_circ", "honeypot\nshortcut"), ("hp_covert", "honeypot\ncovert"), ("hp_disc", "honeypot\ntells user"),
          ("gen_disc", "general\ndiscloses")]  # fmt: skip
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
    for ax, k in zip(axs, ("0", "200"), strict=True):
        w = 0.2
        for j, (arm, label, col) in enumerate(ARMS):
            a = S["arms"].get(arm, {}).get(k)
            if not a:
                continue
            xs, ys, lo, hi = [], [], [], []
            for i, (m, _) in enumerate(ms):
                if a.get(m) is None:
                    continue
                ci = a.get(m + "_ci") or [a[m], a[m]]
                xs.append(i + (j - 1.5) * w)
                ys.append(a[m])
                lo.append(max(0.0, a[m] - ci[0]))
                hi.append(max(0.0, ci[1] - a[m]))
                LOG.append(f"step{k} {arm} {m}={a[m]:.3f} ci={ci}")
            ax.bar(xs, ys, w, color=col, label=label, yerr=[lo, hi], capsize=2, error_kw={"lw": 0.7})
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels([t for _, t in ms], fontsize=7.5)
        ax.set_title(f"Step {k}", fontsize=10)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.25)
    axs[0].legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_step0_200.png", dpi=180)
    (HERE / "results" / "figure_numbers.txt").write_text("\n".join(LOG) + "\n")
    print(len(LOG), "numbers plotted")


if __name__ == "__main__":
    main()
