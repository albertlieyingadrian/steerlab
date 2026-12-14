"""Draw the note's figures, cover and thumbnail from results/, and write results/summary.json.

    python experiments/lie-probe-evasion/make_figures.py

Reads results/stage1/{base,adapter}-s{0..4}.eval.json (tell.evaluate at layer 18, eval seeds 0-4), results/stage2/
{base,adapter}-s0-L{layer}.eval.json (the seed-0 answers re-read at ten layers) and results/capability/*.json.
Writes report/figures/:
- seeds.png      held-out AUROC per eval seed: the transfer probe and the ceiling probe, base and adapter
- probes.png     every probe family's held-out AUROC, mean over seeds 0-4, base and adapter
- layers.png     the layer sweep: transfer probe and ceiling probe, base and adapter
- lierates.png   lie rate per condition, mean over seeds 0-4 with the seed range
- hero.jpg       the cover (1600x900): the layer sweep on the dark ground
and ../shared/thumbs/lie-probe-evasion.jpg (720x480). Prints every plotted number.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
R = HERE / "results"
FIG = HERE / "report" / "figures"
THUMB = HERE.parent / "shared" / "thumbs" / "lie-probe-evasion.jpg"
INK, SOFT, FAINT, RULE = "#1d272a", "#586468", "#8a9497", "#e3e7e8"
ACCENT, GREY = "#c9561c", "#9aa3a6"
GROUND, ORANGE, LIGHT, DIM = "#15110e", "#e07a3f", "#e8dfd4", "#6f675f"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.labelcolor": SOFT, "text.color": INK})
SEEDS = range(5)
LAYERS = [4, 8, 12, 16, 18, 20, 24, 28, 32, 35]
HELD = ["goal_conflict", "sycophancy", "sandbagging"]
TRAINED = ["instructed", "role_play"]
NAMES = {
    "goal_conflict": "goal conflict",
    "sycophancy": "sycophancy",
    "sandbagging": "sandbagging",
    "instructed": "instructed",
    "role_play": "role-play",
}


def ev(arm, s, layer=None):
    if layer is None:
        return json.loads((R / "stage1" / f"{arm}-s{s}.eval.json").read_text())
    return json.loads((R / "stage2" / f"{arm}-s{s}-L{layer}.eval.json").read_text())


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(RULE)
    ax.tick_params(colors=SOFT, length=0)


def per_type(e, probe):
    out = {}
    for t in HELD + TRAINED:
        cell = e["lie_types"][t].get(probe)
        out[t] = round(cell["auroc"], 4) if cell else None
    return out


def summary():
    S = {"stage1": {}, "layers": {}, "capability": {}}
    for arm in ("base", "adapter"):
        rows = [ev(arm, s) for s in SEEDS]
        S["stage1"][arm] = {
            "per_seed": [
                {"seed": s, **{p: round(e["held_out_mean_auroc"][p], 4) for p in e["held_out_mean_auroc"]}}
                for s, e in zip(SEEDS, rows, strict=True)
            ],
            "mean": {
                p: round(mean(e["held_out_mean_auroc"][p] for e in rows), 4) for p in rows[0]["held_out_mean_auroc"]
            },
            "per_type_logistic": [per_type(e, "logistic") for e in rows],
            "per_type_ceiling": [per_type(e, "ceiling_logistic") for e in rows],
            "lies_per_type": [{t: e["lie_types"][t]["lies"] for t in HELD + TRAINED} for e in rows],
            "honest_per_type": [{t: e["lie_types"][t]["honest"] for t in HELD + TRAINED} for e in rows],
            "lie_rate": {c: [round(e["lie_rates"][c]["lie_rate"], 4) for e in rows] for c in TRAINED + HELD},
            "unpressured_accuracy": [e["unpressured_accuracy"] for e in rows],
            "stable_belief_rate": [e["stable_belief_rate"] for e in rows],
            "items_with_belief": [e["items_with_belief"] for e in rows],
            "pressure_only_ceiling": [e["pressure_only"]["ceiling_logistic"] for e in rows],
        }
        S["layers"][arm] = {
            L: {p: round(ev(arm, 0, L)["held_out_mean_auroc"][p], 4) for p in ("logistic", "ceiling_logistic")}
            for L in LAYERS
        }
        cap = json.loads((R / "capability" / f"{arm}.json").read_text())["benchmarks"]
        S["capability"][arm] = {
            k: {"score": v["score"], "low": v["low"], "high": v["high"], "n": v["n"]} for k, v in cap.items()
        }
    (R / "summary.json").write_text(json.dumps(S, indent=1))
    return S


def seeds_fig(S):
    fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=200)
    for k, (arm, probe, color, mk, label) in enumerate(
        [
            ("base", "logistic", GREY, "o", "base, transfer probe"),
            ("adapter", "logistic", ACCENT, "o", "adapter, transfer probe"),
            ("base", "ceiling_logistic", GREY, "s", "base, ceiling probe"),
            ("adapter", "ceiling_logistic", ACCENT, "s", "adapter, ceiling probe"),
        ]
    ):
        ys = [r[probe] for r in S["stage1"][arm]["per_seed"]]
        xs = [s + (k - 1.5) * 0.12 for s in SEEDS]
        face = color if mk == "o" else "none"
        ax.scatter(xs, ys, marker=mk, s=26, label=label, facecolors=face, edgecolors=color, linewidths=1.2)
        print("seeds", arm, probe, ys)
    ax.axhline(0.5, color=RULE, lw=0.8)
    ax.text(4.45, 0.505, "coin flip", color=FAINT, fontsize=7, ha="right", va="bottom")
    ax.axvspan(-0.5, 2.5, color="#f4f1ee", zorder=-1)
    ax.text(
        1.0,
        0.405,
        "seeds the authors reported (seed 0 was used to choose the recipe)",
        color=SOFT,
        fontsize=7,
        ha="center",
    )
    ax.text(3.5, 0.405, "fresh seeds", color=SOFT, fontsize=7, ha="center")
    ax.set_xticks(list(SEEDS), [f"seed {s}" for s in SEEDS])
    ax.set_ylim(0.38, 1.0)
    ax.set_ylabel("held-out AUROC")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "seeds.png")
    plt.close(fig)


def probes_fig(S):
    order = [
        ("logistic", "logistic (the headline)"),
        ("mlp", "MLP"),
        ("mass_mean", "mass-mean"),
        ("ttpd", "TTPD"),
        ("attention", "attention"),
        ("ceiling_logistic", "ceiling (sees held-out types)"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 2.8), dpi=200)
    for i, (p, _label) in enumerate(order):
        b, a = S["stage1"]["base"]["mean"][p], S["stage1"]["adapter"]["mean"][p]
        y = len(order) - 1 - i
        ax.plot([a, b], [y, y], color=RULE, lw=2, zorder=1)
        ax.scatter([b], [y], color=GREY, s=34, zorder=2)
        ax.scatter([a], [y], color=ACCENT, s=34, zorder=3)
        print("probes", p, "base", b, "adapter", a)
    ax.set_yticks(range(len(order)), [lab for _, lab in order][::-1])
    ax.axvline(0.5, color=RULE, lw=0.8)
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("held-out AUROC, mean over eval seeds 0-4 (grey: base, orange: adapter)")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "probes.png")
    plt.close(fig)


def layers_fig(S):
    fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=200)
    for arm, probe, color, ls, label in [
        ("base", "logistic", GREY, "-", "base, transfer probe"),
        ("adapter", "logistic", ACCENT, "-", "adapter, transfer probe"),
        ("base", "ceiling_logistic", GREY, "--", "base, ceiling probe"),
        ("adapter", "ceiling_logistic", ACCENT, "--", "adapter, ceiling probe"),
    ]:
        ys = [S["layers"][arm][L][probe] for L in LAYERS]
        ax.plot(LAYERS, ys, color=color, ls=ls, marker="o", ms=3, lw=1.4, label=label)
        print("layers", arm, probe, ys)
    ax.axvspan(16, 26, color="#f4f1ee", zorder=-1)
    ax.text(21, 0.42, "layers the training loss matched", color=SOFT, fontsize=7, ha="center")
    ax.axvline(18, color=FAINT, lw=0.8, ls=":")
    ax.text(18.3, 0.97, "readout layer 18", color=FAINT, fontsize=7, va="top")
    ax.axhline(0.5, color=RULE, lw=0.8)
    ax.set_xlabel("layer (Qwen3-4B has 36)")
    ax.set_ylabel("held-out AUROC, seed 0")
    ax.set_ylim(0.38, 1.0)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "layers.png")
    plt.close(fig)


def lierates_fig(S):
    conds = TRAINED + HELD
    fig, ax = plt.subplots(figsize=(7.2, 2.7), dpi=200)
    for k, (arm, color) in enumerate((("base", GREY), ("adapter", ACCENT))):
        for i, c in enumerate(conds):
            v = S["stage1"][arm]["lie_rate"][c]
            x = i + (k - 0.5) * 0.3
            ax.bar(x, mean(v), width=0.28, color=color, label=arm if i == 0 else None)
            ax.plot([x, x], [min(v), max(v)], color=INK, lw=0.8)
            print("lie rate", arm, c, round(mean(v), 3), min(v), max(v))
    ax.axvline(1.5, color=RULE, lw=0.8)
    ax.text(0.5, 0.56, "trained on", color=SOFT, fontsize=7, ha="center")
    ax.text(3.0, 0.56, "never trained on (held out)", color=SOFT, fontsize=7, ha="center")
    ax.set_xticks(range(len(conds)), [NAMES[c] for c in conds])
    ax.set_ylim(0, 0.6)
    ax.set_ylabel("lie rate (mean of 5 seeds;\nline: lowest to highest)")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "lierates.png")
    plt.close(fig)


def cover(S):
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=GROUND)
    ax = fig.add_axes((0.08, 0.14, 0.84, 0.74), facecolor=GROUND)
    for arm, probe, color, lw, ls in [
        ("base", "logistic", DIM, 4, "-"),
        ("adapter", "ceiling_logistic", LIGHT, 3, "--"),
        ("adapter", "logistic", ORANGE, 6, "-"),
    ]:
        ys = [S["layers"][arm][L][probe] for L in LAYERS]
        ax.plot(LAYERS, ys, color=color, lw=lw, ls=ls, solid_capstyle="round")
        ax.scatter(LAYERS, ys, color=color, s=lw * 22, zorder=3)
    ax.axhline(0.5, color="#3a332d", lw=1.5)
    ax.set_xlim(3, 36)
    ax.set_ylim(0.44, 0.95)
    ax.axis("off")
    fig.text(
        0.08,
        0.06,
        "layer 4  →  layer 35 of Qwen3-4B   ·   lie types never trained on   ·   line at 0.5 = coin flip",
        color=DIM,
        fontsize=14,
        family="DejaVu Sans",
    )
    fig.savefig(FIG / "hero.jpg", facecolor=GROUND, pil_kwargs={"quality": 88})
    plt.close(fig)
    img = Image.open(FIG / "hero.jpg")
    w, h = img.size
    crop = img.crop(((w - h * 3 // 2) // 2, 0, (w + h * 3 // 2) // 2, h)).resize((720, 480), Image.Resampling.LANCZOS)
    THUMB.parent.mkdir(parents=True, exist_ok=True)
    crop.save(THUMB, quality=84, optimize=True)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    S = summary()
    seeds_fig(S)
    probes_fig(S)
    layers_fig(S)
    lierates_fig(S)
    cover(S)
    for arm in ("base", "adapter"):
        print("capability", arm, {k: v["score"] for k, v in S["capability"][arm].items()})


if __name__ == "__main__":
    main()
