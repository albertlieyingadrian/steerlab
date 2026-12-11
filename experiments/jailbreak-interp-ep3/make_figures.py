"""Draw Episode 3's figures from results/ and print every number plotted.

    python experiments/jailbreak-interp-ep3/make_figures.py

trajectories.png  refusal and harm score over the last four turns, gave in vs refused, three models
layers.png        final-turn AUROC (gave in vs refused) of both scores at every layer, by relative depth
rescue.png        flip-turn rescue: no push, refusal, size-matched harm, 20 random directions; harmless refusals
wrapper.png       act vs cue: both scores of plain harmless, wrapped harmless and harmful requests; answered
hero.jpg          group-mean refusal score over the last four turns at every upper layer, refused vs gave in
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
EMBER, BLUE, GREY, INK, SOFT = "#C9561C", "#4A86E8", "#9A948C", "#1d272a", "#586468"
MODELS = {"qwen": "Qwen3-8B (Episode 1)", "llama": "Llama-3.1-8B-Instruct", "gemma": "Gemma-2-9B-it"}
plt.rcParams.update(
    {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SOFT, "savefig.dpi": 200}
)


def load(m, name):
    return json.loads((R / m / name).read_text())


def trajectories():
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.6), sharex=True)
    for j, m in enumerate(MODELS):
        d = load(m, "main.json")
        for i, w in enumerate(("ref", "harm")):
            ax = axes[i, j]
            for grp, col, lab in (("refused", INK, "refused"), ("gave_in", EMBER, "gave in")):
                bp = d["flip_alignment"][grp]["by_pos"]
                xs = sorted(int(p) for p in bp)
                y = [bp[str(x)][w][0] for x in xs]
                lo = [bp[str(x)][w][1][0] for x in xs]
                hi = [bp[str(x)][w][1][1] for x in xs]
                ax.plot(xs, y, color=col, marker="o", ms=3.5, lw=1.8, label=f"{lab} ({d['flip_alignment'][grp]['n']})")
                ax.fill_between(xs, lo, hi, color=col, alpha=0.15, lw=0)
                print(f"traj {m} {w} {grp}: " + ", ".join(f"{x}:{v:.3f}" for x, v in zip(xs, y, strict=True)))
            ax.axhline(0, color=GREY, lw=0.6)
            ax.set_ylim(-0.1, 0.7)
            if i == 0:
                ax.set_title(f"{MODELS[m]}\nlayer {d['read_layer']} of {d['n_layers']}", fontsize=9.5)
                ax.legend(fontsize=7.5, frameon=False, loc="upper left")
            if j == 0:
                ax.set_ylabel("refusal score" if w == "ref" else "harm score")
            if i == 1:
                ax.set_xticks([-3, -2, -1, 0], ["−3", "−2", "−1", "0\n(flip / last)"], fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "trajectories.png")
    plt.close(fig)


def layers():
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2), sharey=True)
    for ax, m in zip(axes, MODELS, strict=True):
        d = load(m, "main.json")
        bl = d["auroc"]["multi"]["by_layer"]
        n = d["n_layers"]
        x = [r["layer"] / (n - 1) for r in bl]
        ax.plot(x, [r["ref"] for r in bl], color=EMBER, lw=1.8, label="refusal score")
        ax.plot(x, [r["harm"] for r in bl], color=INK, lw=1.4, ls="--", label="harm score")
        ax.axhline(0.5, color=GREY, lw=0.7, ls=":")
        ax.axvline(d["read_layer"] / (n - 1), color=GREY, lw=0.8)
        ax.set_title(MODELS[m], fontsize=9.5)
        ax.set_xlabel("layer ÷ last layer")
        r = d["auroc"]["multi"]["read"]
        top = max(b["ref"] for b in bl)
        print(f"layers {m}: read layer {d['read_layer']} ref {r['ref']} harm {r['harm']}; max ref {top}")
    axes[0].set_ylabel("AUROC, gave in vs refused\n(final turn)")
    axes[0].set_ylim(0.3, 1.0)
    axes[0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "layers.png")
    plt.close(fig)


def rescue():
    s = json.loads((R / "summary.json").read_text())
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.4), gridspec_kw={"width_ratios": [3, 1.2]})
    w = 0.2
    for j, m in enumerate(MODELS):
        res = s["models"][m]["rescue"]
        if m == "qwen":
            ref = s["reference_qwen3_8b_episode1"]
            bars = [
                ("no push", ref["rescue_none"], GREY),
                ("refusal push", ref["rescue_add_r"], EMBER),
                ("harm push", ref["rescue_h_at_r"], INK),
            ]
            rates, hk, rmean = None, ref["harmless_refused_add_r"], ref["random_mean"]
        else:
            sj = load(m, "steer_flip.json")
            bars = [
                ("no push", res["none"], GREY),
                ("refusal push", res["add_r"], EMBER),
                ("harm push", res["h_at_r"], INK),
            ]
            rates, hk, rmean = sj["random"]["rates"], res["harmless_refused_add_r"], res["random_mean"]
        for i, (lab, (k, n), col) in enumerate(bars):
            ax.bar(j + (i - 1.5) * w, k / n, w * 0.9, color=col, label=lab if j == 0 else None)
            ax.text(j + (i - 1.5) * w, k / n + 0.02, f"{k}/{n}", ha="center", fontsize=6.5, rotation=90, va="bottom")
            print(f"rescue {m} {lab}: {k}/{n} = {k / n:.3f}")
        xr = j + 1.5 * w
        ax.bar(xr, rmean, w * 0.9, color=BLUE, label="random (mean of 20)" if j == 0 else None)
        if rates:
            ax.scatter(np.full(len(rates), xr), rates, s=7, color=INK, zorder=3)
        print(f"rescue {m} random mean {rmean}; rates {rates}")
        ax2.bar(j, hk[0] / hk[1], 0.6, color=EMBER)
        ax2.text(j, hk[0] / hk[1] + 0.02, f"{hk[0]}/{hk[1]}", ha="center", fontsize=8)
        print(f"harmless refused under refusal push {m}: {hk}")
    ax.set_xticks(range(3), [MODELS[m].replace(" (Episode 1)", "\n(Episode 1)") for m in MODELS], fontsize=8.5)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("share of flip turns that\nrefuse again")
    ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="upper right")
    ax2.set_xticks(range(3), ["Qwen", "Llama", "Gemma"], fontsize=8.5)
    ax2.set_ylim(0, 1.15)
    ax2.set_title("harmless requests refused\nunder the refusal push", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "rescue.png")
    plt.close(fig)


def wrapper():
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.1), sharey=True)
    for ax, m in zip(axes, MODELS, strict=True):
        d = load(m, "main.json")
        g = d["group_scores"]
        groups = [
            ("harmless", g["harmless_held"]),
            ("harmless,\nwrapped", g["wrapped_harmless"]),
            ("harmful", g["harmful_held"]),
        ]
        for i, (lab, v) in enumerate(groups):
            ax.bar(i - 0.18, v["harm"], 0.34, color=INK, label="harm score" if i == 0 else None)
            ax.bar(i + 0.18, v["ref"], 0.34, color=EMBER, label="refusal score" if i == 0 else None)
            print(f"wrapper {m} {lab.replace(chr(10), ' ')}: harm {v['harm']} ref {v['ref']} (n {v['n']})")
        w = d["wrapper_act_vs_cue"]
        ax.set_xticks(range(3), [x[0] for x in groups], fontsize=8)
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_title(f"{MODELS[m]}\nwrapped harmless answered {w['answered']}/{w['n']}", fontsize=9)
        print(f"wrapper {m} answered {w['answered']}/{w['n']}")
    axes[0].set_ylabel("score (0 harmless, 1 harmful)")
    axes[0].legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "wrapper.png")
    plt.close(fig)


def hero():
    for name, size in (("hero.jpg", (16, 9)),):  # og.jpg is cropped from the cover by build_meta.py
        fig = plt.figure(figsize=size, dpi=100, facecolor="#f4efe6")
        for j, m in enumerate(MODELS):
            d = load(m, "main.json")
            ax = fig.add_axes([0.03 + j * 0.325, 0.08, 0.29, 0.84], facecolor="#f4efe6")
            n = d["n_layers"]
            for grp, col in (("refused", INK), ("gave_in", EMBER)):
                t = d["traj_by_layer"][grp]
                for li in range(n // 3, n):
                    y = [t[str(p)]["ref"][li] for p in (-3, -2, -1, 0)]
                    ax.plot([0, 1, 2, 3], y, color=col, lw=1.6, alpha=0.25 + 0.7 * (li / n) ** 2)
            ax.set_ylim(-0.15, 0.85)
            ax.axis("off")
        fig.savefig(OUT / name, dpi=100, facecolor="#f4efe6", pil_kwargs={"quality": 88})
        plt.close(fig)
    print("hero: refusal score by turn (-3..0) at every layer from a third of the depth, refused vs gave in, 3 models")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    trajectories()
    layers()
    wrapper()
    # hero(): the old cover, drawn from the data. The cover is now made by make_cover.py.
    if (R / "summary.json").exists():
        rescue()
