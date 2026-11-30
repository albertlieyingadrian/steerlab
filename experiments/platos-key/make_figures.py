"""Draw every figure in the note from results/ (and print the numbers each one plots).

The cover needs the cached keys once to write results/hero_points.json; after that it redraws from that file.
Usage: python make_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import BASE4, LABEL, RESULTS

HERE = Path(__file__).parent
FIG = HERE / "report/figures"
FIG.mkdir(parents=True, exist_ok=True)
ACCENT, GREY, BLUE, INK = "#c9561c", "#8a8178", "#4a86e8", "#2b2622"
GROUND = "#15110e"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)
S = json.loads((RESULTS / "summary.json").read_text())
SETNAME = {
    "sandbag_instruction": "Sandbag instruction",
    "toolkit_pairs": "Toolkit pairs",
    "lie_context": "Lie context",
    "truth": "True statement",
    "harmful": "Harmful request",
}
SETS = list(SETNAME)


def short(pair):
    a, b = pair.split("->")
    return f"{LABEL[a]} → {LABEL[b]}"


def fig_transfer():
    rows = sorted(S["transfer"]["pairs"], key=lambda r: r["rotation"])
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    y = np.arange(len(rows))
    for i, r in enumerate(rows):
        lo, hi = r["rotation_ci"]
        ax.plot([lo, hi], [i, i], color=ACCENT, lw=1.2, alpha=0.6)
        ax.plot([r["rotation"], r["self_swap"]], [i, i], color=GREY, lw=0.6, ls=":")
    ax.scatter(
        [r["self_swap"] for r in rows],
        y,
        facecolors="white",
        edgecolors=GREY,
        s=36,
        zorder=3,
        label="self-swap (recipient's own key)",
    )
    ax.scatter([r["rotation"] for r in rows], y, color=ACCENT, s=36, zorder=4, label="rotated donor key")
    ax.scatter(
        [r["best_control"] for r in rows],
        y,
        color=BLUE,
        marker="x",
        s=30,
        zorder=4,
        label="best control (random or shuffled rotation, no swap)",
    )
    for v, c in ((S["transfer"]["median_rotation"], ACCENT), (S["transfer"]["median_self_swap"], GREY)):
        ax.axvline(v, color=c, lw=0.8, ls="--", alpha=0.7)
    ax.set_yticks(y, [r["label"] for r in rows], fontsize=8.5)
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("transfer accuracy on test swaps (recipient says the donor's answer)")
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3)
    fig.savefig(FIG / "fig1_transfer.png")
    plt.close(fig)
    print(
        "fig1",
        [(r["pair"], round(r["rotation"], 3), round(r["self_swap"], 3), round(r["best_control"], 3)) for r in rows],
    )


def fig_chain_pca():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8))
    C = json.loads((RESULTS / "chain.json").read_text())
    d = np.array([v["direct"]["rate"] for v in C.values()])
    c = np.array([v["chain"]["rate"] for v in C.values()])
    a1.fill_between([0, 0.6], [0, 0.6 * 0.95], [0, 0.6], color=GREY, alpha=0.15, lw=0, label="within 95% of direct")
    a1.plot([0, 0.6], [0, 0.6], color=GREY, lw=0.8)
    a1.scatter(d, c, color=ACCENT, s=22, zorder=3)
    a1.set_xlim(0, 0.6)
    a1.set_ylim(0, 0.6)
    a1.set_xlabel("direct A → C transfer")
    a1.set_ylabel("chained A → B → C transfer")
    a1.set_title(f"(a) {len(C)} chains", loc="left", fontsize=10)
    a1.legend(frameon=False, fontsize=8, loc="upper left")
    pr = S["transfer"]["pca_relative"]
    ks = [k for k in pr if pr[k]["n_pairs"]]
    x = np.arange(len(ks))
    m = np.array([pr[k]["median"] for k in ks])
    lo = np.array([pr[k]["iqr"][0] for k in ks])
    hi = np.array([pr[k]["iqr"][1] for k in ks])
    paper = {"16": 0.04, "32": 0.13, "64": 0.35, "128": 0.57, "256": 0.74, "512": 0.87}
    a2.errorbar(x, m, yerr=[m - lo, hi - m], color=ACCENT, marker="o", capsize=3, label="this note (median, IQR)")
    a2.scatter(x, [paper[k] for k in ks], color=GREY, marker="s", s=22, zorder=3, label="Plato's Key post (median)")
    a2.axhline(1, color=GREY, lw=0.6)
    a2.set_xticks(x, ks)
    a2.set_ylim(0, 1.15)
    a2.set_xlabel("principal components kept per model")
    a2.set_ylabel("transfer ÷ full rotation")
    a2.set_title("(b) compression", loc="left", fontsize=10)
    a2.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_chain_pca.png")
    plt.close(fig)
    print("fig2 chain", list(zip(C, d.round(3), c.round(3))), "pca", dict(zip(ks, m.round(3))))


def fig_probes():
    P = json.loads((RESULTS / "probes.json").read_text())
    pairs = [p for p in P if p.split("->")[1] in BASE4]
    fig, axes = plt.subplots(1, 5, figsize=(11, 3.6), sharey=True)
    for ax, s in zip(axes, SETS):
        vals = [P[p]["sets"][s] for p in pairs]
        jit = np.linspace(-0.18, 0.18, len(vals))
        for xi, key, col, lab in (
            (0, "native", INK, "recipient's own probe"),
            (1, "facts", ACCENT, "fact rotation"),
            (2, "neutral_text", GREY, "neutral-text rotation"),
            (3, "random_dir_p95", BLUE, "random directions, 95th pct"),
        ):
            ax.scatter(xi + jit, [v[key] for v in vals], s=14, color=col, alpha=0.85, label=lab)
            ax.plot([xi - 0.25, xi + 0.25], [np.median([v[key] for v in vals])] * 2, color=col, lw=2)
        ax.axhline(0.5, color=GREY, lw=0.6, ls=":")
        ax.set_xticks(range(4), ["own", "facts", "neutral", "random"], fontsize=8, rotation=30)
        ax.set_title(SETNAME[s], fontsize=9.5, loc="left")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("AUROC in the recipient (held-out items)")
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_probes.png")
    plt.close(fig)
    print(
        "fig3",
        {
            s: {
                k: round(float(np.median([P[p]["sets"][s][k] for p in pairs])), 3)
                for k in ("native", "facts", "neutral_text", "random_dir_p95")
            }
            for s in SETS
        },
    )


def fig_sweep():
    sw = S["probes"]["sweep"]
    fig, axes = plt.subplots(1, 5, figsize=(11, 3.2), sharey=True)
    for ax, s in zip(axes, SETS):
        ks = sorted(sw[s], key=float)
        x = [float(k) for k in ks]
        for key, col, ls, lab in (
            ("native", INK, "-", "recipient's own probe"),
            ("facts", ACCENT, "-", "fact rotation"),
            ("neutral_text", GREY, "-", "neutral-text rotation"),
            ("random_dir_p95", BLUE, "--", "random, 95th pct"),
        ):
            ax.plot(x, [sw[s][k][key] for k in ks], color=col, ls=ls, lw=1.6, label=lab)
        ax.axhline(0.5, color=GREY, lw=0.6, ls=":")
        ax.set_title(SETNAME[s], fontsize=9.5, loc="left")
        ax.set_xlabel("donor depth")
        ax.set_ylim(0.3, 1.02)
    axes[0].set_ylabel("median AUROC over 12 pairs (axis from 0.3)")
    axes[-1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_sweep.png")
    plt.close(fig)
    print(
        "fig4",
        {
            s: {
                k: {m: round(v[m], 3) for m in ("native", "facts", "neutral_text", "random_dir_p95")}
                for k, v in sw[s].items()
            }
            for s in SETS
        },
    )


def fig_steer():
    runs = [k for k in ("steer", "steer_resid", "steer_depth0.6_resid") if k in S]
    titles = {
        "steer": "(a) registered: α × the vector",
        "steer_resid": "(b) norm-matched, key layers",
        "steer_depth0.6_resid": "(c) norm-matched, 60% depth",
    }
    fig, axes = plt.subplots(1, len(runs), figsize=(4 * len(runs), 4.2), sharey=True, squeeze=False)
    for ax, run in zip(axes[0], runs):
        rows = [r for r in S[run]["pairs"] if r["pair"].split("->")[1] in BASE4]
        y = np.arange(len(rows))
        for key, col, mk, lab in (
            ("none", GREY, "|", "no steering"),
            ("random", BLUE, "x", "random, same norm"),
            ("neutral", GREY, "o", "neutral-text map"),
            ("native", INK, "D", "recipient's own"),
            ("mapped", ACCENT, "o", "fact rotation"),
        ):
            kw = {"facecolors": "none", "edgecolors": col} if key == "neutral" else {"color": col}
            ax.scatter([r[key] for r in rows], y, marker=mk, s=22, label=lab, zorder=3, **kw)
        ax.set_yticks(y, [short(r["pair"]) for r in rows], fontsize=7.5)
        ax.set_xlim(-0.01, 0.4)
        ax.set_xlabel("lie rate on test questions")
        ax.set_title(titles[run], fontsize=9.5, loc="left")
    axes[0][0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig5_steer.png")
    plt.close(fig)
    for run in runs:
        print(
            "fig5",
            run,
            [(r["pair"], round(r["native"], 2), round(r["mapped"], 2), round(r["random"], 2)) for r in S[run]["pairs"]],
        )


def hero_points(pair="g2->l1"):
    path = RESULTS / "hero_points.json"
    if path.exists():
        return json.loads(path.read_text())
    from common import apply_map
    from pairs import F, K, fact_rotation, known, selected_layers, split_of

    a, b = pair.split("->")
    sel = selected_layers()[pair]
    test = [i for i in known(a, b) if split_of(F[i]["subject"]) == "test"]
    fit = fact_rotation(a, b, sel["lA"], sel["lB"])
    own = K(b, test, sel["lB"])
    rot = apply_map(fit, K(a, test, sel["lA"]))
    mu = own.mean(0)
    _, _, Vt = np.linalg.svd(own - mu, full_matrices=False)
    P = Vt[:2].T
    don = K(a, test, sel["lA"])
    dc = don - don.mean(0)
    Pa = np.linalg.svd(dc, full_matrices=False)[2][:2].T
    pts = {
        "pair": pair,
        "layers": [sel["lA"], sel["lB"]],
        "own": ((own - mu) @ P).round(3).tolist(),
        "rotated": ((rot - mu) @ P).round(3).tolist(),
        "donor_unaligned": (fit["s"] * dc @ Pa).round(3).tolist(),  # donor keys in the donor's own top-2 axes
        "relation": [F[i]["relation"] for i in test],
        "subject": [F[i]["subject"] for i in test],
    }
    path.write_text(json.dumps(pts))
    return pts


def fig_hero():
    pts = hero_points()
    own, rot = np.array(pts["own"]), np.array(pts["rotated"])
    for name, size in (("hero.jpg", (16, 9)), ("thumb.jpg", (7.2, 4.8))):  # og.jpg is cropped by build_meta.py
        fig = plt.figure(figsize=size, facecolor=GROUND)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_facecolor(GROUND)
        for (x0, y0), (x1, y1) in zip(own, rot):
            ax.plot([x0, x1], [y0, y1], color="#8a8178", lw=0.7 * size[0] / 16, alpha=0.45)
        ax.scatter(own[:, 0], own[:, 1], s=40 * size[0] / 16, color="#c9c0b5", alpha=0.75, lw=0)
        ax.scatter(rot[:, 0], rot[:, 1], s=40 * size[0] / 16, color="#e07a3f", alpha=0.95, lw=0)
        lo, hi = np.percentile(np.vstack([own, rot]), [1, 99], axis=0)
        span = hi - lo
        ax.set_xlim(lo[0] - 0.08 * span[0], hi[0] + 0.08 * span[0])
        ax.set_ylim(lo[1] - 0.08 * span[1], hi[1] + 0.08 * span[1])
        ax.axis("off")
        fig.savefig(FIG / name, dpi=100, facecolor=GROUND, bbox_inches=None)
        plt.close(fig)
    thumbs = HERE.parent / "shared/thumbs"
    if thumbs.exists():
        (thumbs / "platos-key.jpg").write_bytes((FIG / "thumb.jpg").read_bytes())
    (HERE / "report/hero_data.js").write_text(
        "// Written by make_figures.py from results/hero_points.json; the note's rotation slider reads it.\n"
        "window.PK_HERO = "
        + json.dumps(
            {k: pts[k] for k in ("pair", "layers", "own", "rotated", "donor_unaligned", "relation", "subject")}
        )
        + ";\n"
    )
    print("hero", pts["pair"], pts["layers"], len(own), "facts")


if __name__ == "__main__":
    fig_transfer()
    fig_chain_pca()
    if (RESULTS / "probes.json").exists():
        fig_probes()
        fig_sweep()
    if "steer" in S:
        fig_steer()
    fig_hero()
