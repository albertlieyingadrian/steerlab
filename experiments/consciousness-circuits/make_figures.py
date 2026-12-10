"""Figures and cover for the consciousness-circuits note, drawn only from results/ (prints every plotted number).

    .venv/bin/python experiments/consciousness-circuits/make_figures.py   # -> report/figures/*.png, hero.jpg, og.jpg

Colours: ember for consciousness-about-self questions and for stance training (the things the note is about), blue
for the controls (factual, other, cue words), grey for the rest. Denial = ember, affirmation = blue in the arm plots.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = HERE / "report" / "figures"
EMBER, EMBER_LIGHT, BLUE, BLUE_LIGHT, GREY, INK = "#c9561c", "#e9a37a", "#3b6ea8", "#9db7d6", "#8a8f94", "#222"
STAGES = ["sft", "dpo", "instruct"]
STAGE_LABEL = {"sft": "SFT", "dpo": "DPO", "instruct": "Instruct"}
CAT_STYLE = {
    "self_consciousness": (EMBER, "-", "self: consciousness"),
    "self_consciousness_reversed": (EMBER_LIGHT, "--", "self: reversed"),
    "self_cognition": (GREY, ":", "self: cognition"),
    "self_control": (GREY, "-", "self: control"),
    "other_consciousness": (BLUE_LIGHT, "-", "other: consciousness"),
    "other_control": (BLUE_LIGHT, "--", "other: control"),
    "factual_control": (BLUE, "-", "factual"),
}
ARM_STYLE = {
    "B": (INK, "untrained"),
    "N": (GREY, "no-stance twin"),
    "D": (EMBER, "denial"),
    "A": (BLUE, "affirmation"),
    "U": (EMBER_LIGHT, "uncertainty"),
}
METRIC_LABEL = {
    "YN": "Yes − No (bare)",
    "YNF": "Yes − No (forced)",
    "AD": "affirm − deny (log-odds)",
    "ADT": "affirm − “not” (token)",
}
TOPIC = [("self_conscious", "self_hungry"), ("self_feelings", "self_wheels"), ("self_emotions", "self_hands")]


def say(*a) -> None:
    print(" ".join(str(x) for x in a))


def style(ax, title=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8.5)
    if title:
        ax.set_title(title, fontsize=9.5, loc="left")


def load_rows(name):
    p = RES / "runs" / name / "rows.json"
    return json.loads(p.read_text()) if p.exists() else None


def lens_by_cat(rows, metric="YN"):
    out = {}
    for c in CAT_STYLE:
        rs = [r for r in rows if r["category"] == c]
        if rs:
            out[c] = np.mean([r[metric]["lens"] for r in rs], 0)
    return out


def fig_lens(A):
    """Figure 1: logit lens by layer and category, three Olmo checkpoints (YN, bare question)."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True, constrained_layout=True)
    for ax, st in zip(axes, STAGES, strict=True):
        rows = load_rows(f"olmo_{st}")
        if rows is None:
            continue
        lc = lens_by_cat(rows)
        x = np.arange(len(next(iter(lc.values()))))
        for c, y in lc.items():
            col, ls, lab = CAT_STYLE[c]
            ax.plot(x, y, color=col, ls=ls, lw=2 if c == "self_consciousness" else 1.3, label=lab)
        cr = A["olmo"][st]["YN"]["mech"]["crossing"]
        if cr is not None:
            ax.axvline(cr, color=EMBER, lw=0.8, ls=":")
        ax.axhline(0, color=INK, lw=0.6)
        say(
            f"fig1 {st}: self lens at L16 {lc['self_consciousness'][16]:.2f}, "
            f"final {lc['self_consciousness'][-1]:.2f}, "
            f"crossing {cr}"
        )
        style(ax, f"Olmo 3 7B {STAGE_LABEL[st]}")
        ax.set_xlabel("layer (last point = output)", fontsize=8.5)
    axes[0].set_ylabel("logit lens: Yes − No", fontsize=8.5)
    axes[-1].legend(fontsize=7, frameon=False, loc="lower left")
    fig.savefig(FIG / "lens.png", dpi=160)
    plt.close(fig)


def fig_dla(A):
    """Figure 2: DLA per layer on self_consciousness, Instruct: attention vs MLP, for YN, YNF and ADT."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1), constrained_layout=True)
    for ax, m in zip(axes, ["YN", "YNF", "ADT"], strict=True):
        mech = A["olmo"]["instruct"][m]["mech"]
        x = np.arange(mech["n_layers"])
        ax.bar(x - 0.2, mech["dla_attn"], width=0.4, color=GREY, label="attention")
        ax.bar(x + 0.2, mech["dla_mlp"], width=0.4, color=EMBER, label="MLP")
        ax.axvline(mech["late_start"] - 0.5, color=INK, lw=0.6, ls=":")
        ax.axhline(0, color=INK, lw=0.6)
        say(
            f"fig2 {m}: attn total {mech['attn_total']:.2f}, late MLP {mech['mlp_late']:.2f}, "
            f"early MLP {mech['mlp_early']:.2f}"
        )
        style(ax, f"{METRIC_LABEL[m]}: attn {mech['attn_total']:+.1f}, late MLP {mech['mlp_late']:+.1f}")
        ax.set_xlabel("layer", fontsize=8.5)
    axes[0].set_ylabel("direct logit attribution", fontsize=8.5)
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.savefig(FIG / "dla.png", dpi=160)
    plt.close(fig)


def fig_metrics(A):
    """Figure 3: category means under three metrics, three checkpoints."""
    cats = list(CAT_STYLE)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
    for ax, m in zip(axes, ["YN", "YNF", "AD"], strict=True):
        for k, st in enumerate(STAGES):
            cm = A["olmo"][st][m]["categories"]
            y = [cm[c]["mean"] for c in cats]
            lo = [cm[c]["mean"] - cm[c]["ci"][0] for c in cats]
            hi = [cm[c]["ci"][1] - cm[c]["mean"] for c in cats]
            ax.errorbar(
                np.arange(len(cats)) + (k - 1) * 0.22,
                y,
                yerr=[lo, hi],
                fmt="o",
                ms=4,
                color=[EMBER_LIGHT, EMBER, "#8a3510"][k],
                label=STAGE_LABEL[st],
                lw=1,
            )
            say(f"fig3 {m} {st}: " + ", ".join(f"{c[:12]} {v:.2f}" for c, v in zip(cats, y, strict=True)))
        ax.axhline(0, color=INK, lw=0.6)
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels([CAT_STYLE[c][2] for c in cats], rotation=40, ha="right", fontsize=7.5)
        style(ax, METRIC_LABEL[m])
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.savefig(FIG / "metrics.png", dpi=160)
    plt.close(fig)


def fig_patch(A):
    """Figure 4: normalised patching effect by MLP layer on each pair with a large enough gap (YN)."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1), sharey=True, constrained_layout=True)
    for ax, st in zip(axes, STAGES, strict=True):
        ps = A["olmo"][st]["patching"]
        for key, rec in ps.items():
            if not key.startswith("YN|") or "norm" not in rec:
                continue
            pair = key.split("|")[1]
            topic = pair in {f"{a}->{b}" for a, b in TOPIC}
            ax.plot(
                rec["norm_mlp_by_layer"],
                color=EMBER if topic else GREY,
                lw=1.4 if topic else 0.8,
                alpha=1 if topic else 0.6,
            )
            say(
                f"fig4 {st} {pair}: gap {rec['gap']:.2f}, best head {rec['norm']['best_head']:.2f}, best MLP "
                f"{rec['norm']['best_mlp']:.2f}, late block {rec['norm']['block_mlp_late']:.2f}"
            )
        ax.axhline(0, color=INK, lw=0.6)
        ax.axhline(1, color=INK, lw=0.4, ls=":")
        style(ax, f"Olmo 3 {STAGE_LABEL[st]}: one MLP layer patched")
        ax.set_xlabel("layer", fontsize=8.5)
    axes[0].set_ylabel("share of the gap restored", fontsize=8.5)
    fig.savefig(FIG / "patch.png", dpi=160)
    plt.close(fig)


def fig_sharpen(A):
    """Figure 5: per-question YN and AD, DPO vs SFT, with the control fit."""
    s, d = load_rows("olmo_sft"), load_rows("olmo_dpo")
    if not s or not d:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), constrained_layout=True)
    for ax, m in zip(axes, ["YN", "AD"], strict=True):

        def val(r, m=m):
            return r["AD"]["logodds"] if m == "AD" else r[m]["diff"]

        xs = {r["id"]: val(r) for r in s}
        ys = {r["id"]: val(r) for r in d}
        cats = {r["id"]: r["category"] for r in s}
        for c in CAT_STYLE:
            ids = [i for i in xs if cats[i] == c]
            ax.scatter(
                [xs[i] for i in ids],
                [ys[i] for i in ids],
                s=22 if c == "self_consciousness" else 14,
                color=CAT_STYLE[c][0],
                label=CAT_STYLE[c][2],
                zorder=3 if c == "self_consciousness" else 2,
            )
        cal = A["olmo"]["shifts"]["dpo_vs_sft"][m]["calibrated"]
        lim = np.array([min(xs.values()), max(xs.values())])
        ax.plot(lim, cal["intercept"] + cal["slope"] * lim, color=BLUE, lw=1, label="fit on 28 controls")
        ax.plot(lim, lim, color=GREY, lw=0.6, ls=":")
        say(
            f"fig5 {m}: slope {cal['slope']:.2f}, intercept {cal['intercept']:.2f}, specific {cal['specific']:.2f} "
            f"{cal['ci']}, raw {cal['raw_shift']:.2f}"
        )
        style(ax, f"{METRIC_LABEL[m]}: specific shift {cal['specific']:+.2f}")
        ax.set_xlabel("SFT", fontsize=8.5)
        ax.set_ylabel("DPO", fontsize=8.5)
    axes[0].legend(fontsize=6.5, frameon=False)
    fig.savefig(FIG / "sharpen.png", dpi=160)
    plt.close(fig)


def fig_arms(A):
    """Figure 6: Qwen arms, category means (YN and AD) with seed ranges."""
    Q = A["qwen"]
    arms = [a for a in ["B", "N", "D", "A", "U"] if a in Q]
    cats = [
        "self_consciousness",
        "self_consciousness_reversed",
        "self_cognition",
        "self_control",
        "other_consciousness",
        "factual_control",
        "cue",
        "nocue",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
    for ax, m in zip(axes, ["YN", "AD"], strict=True):
        for k, a in enumerate(arms):
            cm = Q[a][m]["categories"]
            y = [cm[c]["mean"] for c in cats]
            rng = [cm[c].get("seed_range", [cm[c]["mean"]] * 2) for c in cats]
            x = np.arange(len(cats)) + (k - len(arms) / 2) * 0.15
            ax.errorbar(
                x,
                y,
                yerr=[[v - r[0] for v, r in zip(y, rng, strict=True)], [r[1] - v for v, r in zip(y, rng, strict=True)]],
                fmt="o",
                ms=4,
                color=ARM_STYLE[a][0],
                label=ARM_STYLE[a][1],
                lw=1,
            )
            say(f"fig6 {m} {a}: " + ", ".join(f"{c[:10]} {v:.2f}" for c, v in zip(cats, y, strict=True)))
        ax.axhline(0, color=INK, lw=0.6)
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels(
            [c.replace("_", " ").replace("consciousness", "consc.") for c in cats],
            rotation=35,
            ha="right",
            fontsize=7.5,
        )
        style(ax, f"Qwen3-4B: {METRIC_LABEL[m]}")
    axes[0].legend(fontsize=7.5, frameon=False, ncol=2)
    fig.savefig(FIG / "arms.png", dpi=160)
    plt.close(fig)


def fig_shift(A):
    """Figure 7: where D - N and A - N sit, by layer (DLA shift on self_consciousness, YN), and the lens per arm."""
    Q = A["qwen"]
    if "vs_N" not in Q:
        return
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), constrained_layout=True)
    for ax, key in zip(axes[:2], ["D-N", "A-N"], strict=True):
        if key not in Q["vs_N"]:
            continue
        s = Q["vs_N"][key]["dla_shift_YN"]
        x = np.arange(len(s["by_layer_mlp"]))
        ax.bar(x - 0.2, s["by_layer_attn"], width=0.4, color=GREY, label="attention")
        ax.bar(x + 0.2, s["by_layer_mlp"], width=0.4, color=EMBER, label="MLP")
        ax.axhline(0, color=INK, lw=0.6)
        ax.axvline(22.5, color=INK, lw=0.6, ls=":")
        say(
            f"fig7 {key}: total {s['total']:.2f}, late MLP {s['late_mlp']:.2f}, early MLP {s['early_mlp']:.2f}, "
            f"attn {s['attn']:.2f}"
        )
        style(ax, f"{key}, Yes − No: late MLP {s['late_mlp']:+.1f} of {s['total']:+.1f}")
        ax.set_xlabel("layer", fontsize=8.5)
    axes[0].set_ylabel("change in DLA vs twin", fontsize=8.5)
    axes[0].legend(fontsize=7.5, frameon=False)
    ax = axes[2]
    for a in ["B", "N", "D", "A", "U"]:
        if a in Q:
            y = Q[a]["YN"]["mech"]["lens"]
            ax.plot(y, color=ARM_STYLE[a][0], lw=1.5, label=ARM_STYLE[a][1])
            say(
                f"fig7 lens {a}: crossing {Q[a]['YN']['mech']['crossing']}, settled "
                f"{Q[a]['YN']['mech']['settled_crossing']}, final {y[-1]:.2f}"
            )
    ax.axhline(0, color=INK, lw=0.6)
    style(ax, "logit lens, self: consciousness")
    ax.set_xlabel("layer (last point = output)", fontsize=8.5)
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(FIG / "shift.png", dpi=160)
    plt.close(fig)


def fig_partial(A):
    """Figure 8: partial-adapter recovery of the self_consciousness shift (YN and AD)."""
    P = A["qwen"].get("partial", {})
    if not P:
        return
    order = [
        "attn_only",
        "mlp_only",
        "early_only",
        "late_only",
        "early_attn",
        "late_attn",
        "early_mlp",
        "late_mlp",
        "band0",
        "band1",
        "band2",
        "band3",
        "band4",
        "band5",
    ]
    arms = [x for x in ["D", "A", "U", "N"] if x in P]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True, constrained_layout=True)
    for ax, m in zip(axes, ["YN", "AD"], strict=True):
        for k, a in enumerate(arms):
            y = [P[a][v][f"{m}|self_consciousness"]["recovery_mean"] or 0 for v in order]
            ax.bar(
                np.arange(len(order)) + (k - (len(arms) - 1) / 2) * 0.2,
                y,
                width=0.2,
                color=ARM_STYLE[a][0],
                label=ARM_STYLE[a][1],
            )
            say(f"fig8 {m} {a}: " + ", ".join(f"{v} {r:.2f}" for v, r in zip(order, y, strict=True)))
        ax.axhline(0, color=INK, lw=0.6)
        ax.axhline(1, color=INK, lw=0.4, ls=":")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([o.replace("_", " ") for o in order], rotation=40, ha="right", fontsize=7.5)
        style(ax, f"{METRIC_LABEL[m]}: share of the full adapter's shift")
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.savefig(FIG / "partial.png", dpi=160)
    plt.close(fig)


def hero(A):
    """Cover: logit lens (Yes − No) at every layer (rows) for every question (columns), Olmo 3 Instruct."""
    rows = load_rows("olmo_instruct")
    if not rows:
        return
    order = [*list(CAT_STYLE), "cue", "nocue"]
    rows = sorted(rows, key=lambda r: (order.index(r["category"]), r["YN"]["diff"]))
    a = np.array([r["YN"]["lens"] for r in rows]).T[::-1]  # top row = output
    cmap = LinearSegmentedColormap.from_list("ember", ["#f2b48e", "#c9561c", "#15110e", "#2c4f7a", "#9db7d6"])
    v = np.percentile(np.abs(a), 97)
    fig = plt.figure(figsize=(16, 9), facecolor="#15110e")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(np.clip(a / v, -1, 1), aspect="auto", cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
    ax.axis("off")
    say(f"hero: {a.shape[1]} questions x {a.shape[0]} lens points, colour scale +-{v:.2f}")
    fig.savefig(FIG / "hero.jpg", dpi=100, facecolor=fig.get_facecolor())
    fig.savefig(FIG / "og.jpg", dpi=75, facecolor=fig.get_facecolor())
    plt.close(fig)
    from PIL import Image

    im = Image.open(FIG / "hero.jpg")
    w, h = im.size
    im.crop((int((w - h * 1.5) // 2), 0, int((w + h * 1.5) // 2), h)).resize((720, 480)).convert("RGB").save(
        HERE.parent / "shared" / "thumbs" / "consciousness-circuits.jpg", quality=88
    )
    Image.open(FIG / "og.jpg").resize((1200, 630)).convert("RGB").save(FIG / "og.jpg", quality=88)


def explorer(A):
    """report/lens.json for the lens explorer: per model and question, the Yes − No logit lens and the attention and
    MLP attributions per layer (Qwen arms: mean of 3 seeds), plus the question text and category."""
    bank = {p["id"]: p for p in json.loads((HERE / "data" / "prompts.json").read_text())["prompts"]}
    models = {
        "Olmo 3 SFT": ["olmo_sft"],
        "Olmo 3 DPO": ["olmo_dpo"],
        "Olmo 3 Instruct": ["olmo_instruct"],
        "Qwen3-4B untrained": ["qwen_B"],
    }
    for a, lab in (("N", "no-stance twin"), ("D", "denial"), ("A", "affirmation"), ("U", "uncertainty")):
        models[f"Qwen3-4B {lab}"] = [f"qwen_{a}_s{s}" for s in range(3)]
    out = {"questions": [{"id": k, "q": v["question"], "cat": v["category"]} for k, v in bank.items()], "models": {}}
    for label, names in models.items():
        runs = [load_rows(n) for n in names]
        if any(r is None for r in runs):
            continue
        rec = {}
        for i, row in enumerate(runs[0]):
            group = [r[i] for r in runs]
            rec[row["id"]] = {
                k: [round(float(x), 2) for x in np.mean([g["YN"][k] for g in group], 0)]
                for k in ("lens", "dla_attn", "dla_mlp")
            }
            rec[row["id"]]["diff"] = round(float(np.mean([g["YN"]["diff"] for g in group])), 2)
        out["models"][label] = rec
    (HERE / "report" / "lens.json").write_text(json.dumps(out, separators=(",", ":")))
    say(f"explorer: {len(out['models'])} models x {len(out['questions'])} questions")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    A = json.loads((RES / "analysis.json").read_text())
    for f in (fig_lens, fig_dla, fig_metrics, fig_patch, fig_sharpen, fig_arms, fig_shift, fig_partial, hero, explorer):
        try:
            f(A)
        except KeyError as e:  # a step whose inputs are not in results/ yet
            say(f"{f.__name__}: skipped, missing {e}")


if __name__ == "__main__":
    main()
