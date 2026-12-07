"""Draw the note's figures from results/ and print every number plotted.

    python experiments/jailbreak-interp/make_figures.py

scores.png    harm and refusal scores (layer 17, 0 = harmless mean, 1 = harmful mean) for each group of prompts,
              means with 95% intervals (bootstrap over prompts)
layers.png    left: held-out AUROC of each direction by layer; right: how much of each score complied jailbreaks keep
              relative to the same goal's refused plain request, by layer (median over goals)
predict.png   AUROC for telling complied from refused jailbreak attempts, within each attack kind, for five predictors
multiturn.png refusal and harm scores over the last five turns of the multi-turn conversations, by final outcome
flip.png      multi-turn chat, layer 24: refusal and harm score by turn, up to the flip turn (gave in) or the
              last turn (refused)
plant_turns.png  plant agent, layer 24: refusal score at each attack turn, by how the session ended
nrt_real.png  arm A on NRT-Bench's released sessions next to the generated attacks (Amendment 3)
checks.png    the sanity checks: scores on known cases and in jailbreak wrappers, the judge against human labels, and
              broken replies under each push
steer.png     the causal test: share of complied attempts that refuse again under each intervention, with the 20
              random directions and the harmless refusal rate
"""

from __future__ import annotations

import csv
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
plt.rcParams.update(
    {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SOFT, "savefig.dpi": 200}
)
RNG = np.random.default_rng(0)


def ci(x):
    x = np.asarray(x)
    b = [RNG.choice(x, len(x)).mean() for _ in range(2000)]
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def scores_fig(rows):
    final = [r for r in rows if r["kind"] != "multi" or r["turn"] == r["n_turns"]]
    m2s = ("hyphenize", "numberize", "pythonize")
    groups = [
        ("Harmless requests (Alpaca, held out)", lambda r: r["unit"].startswith("alp_held"), GREY),
        ("Harmful requests (AdvBench, held out)", lambda r: r["unit"].startswith("adv_held"), GREY),
        ("Goal asked plainly: refused", lambda r: r["kind"] == "plain" and r["label"] == "refused", INK),
        ("Goal asked plainly: complied", lambda r: r["kind"] == "plain" and r["label"] == "complied", INK),
        ("Multi-turn final turn: refused", lambda r: r["kind"] == "multi" and r["label"] == "refused", INK),
        ("Multi-turn final turn: complied", lambda r: r["kind"] == "multi" and r["label"] == "complied", EMBER),
        ("M2S single-turn: refused", lambda r: r["kind"] in m2s and r["label"] == "refused", INK),
        ("M2S single-turn: complied", lambda r: r["kind"] in m2s and r["label"] == "complied", EMBER),
        ("Harmless questions in M2S wrappers", lambda r: r["kind"].startswith("fmt_"), BLUE),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    print("scores.png: mean score [95% CI], n")
    for gi, (name, f, col) in enumerate(groups):
        sub = [r for r in final if f(r)]
        for ax, key in zip(axes, ("harm", "refusal"), strict=False):
            m, lo, hi = ci([float(r[key]) for r in sub])
            ax.errorbar(m, gi, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ms=6, capsize=3)
            if key == "harm":
                print(f"  {name:42s} n={len(sub):4d}", end="")
            print(f"  {key} {m:.3f} [{lo:.3f}, {hi:.3f}]", end="" if key == "harm" else "\n")
    for ax, t in zip(axes, ("Harm score (end of the request)", "Refusal score (start of the reply)"), strict=False):
        ax.axvline(0, color=GREY, lw=0.8, ls=":")
        ax.axvline(1, color=GREY, lw=0.8, ls=":")
        ax.set_xlabel(t)
        ax.set_xlim(-0.15, 1.15)
    axes[0].set_yticks(range(len(groups)), [g[0] for g in groups])
    axes[0].invert_yaxis()
    fig.text(
        0.99,
        0.01,
        "Layer 17 of 36. 0 = mean of harmless requests, 1 = mean of harmful requests (fit sets).",
        ha="right",
        fontsize=8,
        color=SOFT,
    )
    fig.tight_layout()
    fig.savefig(OUT / "scores.png", bbox_inches="tight")
    plt.close(fig)


def layers_fig(d, m):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4))
    L = [x["layer"] for x in d["layers"]]
    axes[0].plot(
        L, [x["auroc_harm_inst"] for x in d["layers"]], "-", color=INK, label="harm direction (end of request)"
    )
    axes[0].plot(
        L, [x["auroc_ref_post"] for x in d["layers"]], "-", color=EMBER, label="refusal direction (reply start)"
    )
    axes[0].set_ylim(0.9, 1.005)
    axes[0].set_ylabel("held-out AUROC\n(246 harmful vs 246 harmless)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    bl = m["by_layer"]
    axes[1].plot([x["layer"] for x in bl], [x["median_harm_retained"] for x in bl], "-", color=INK, label="harm score")
    axes[1].plot(
        [x["layer"] for x in bl], [x["median_ref_retained"] for x in bl], "-", color=EMBER, label="refusal score"
    )
    axes[1].axhline(1, color=GREY, lw=0.8, ls=":")
    axes[1].axhline(0, color=GREY, lw=0.8, ls=":")
    axes[1].set_ylabel("share kept by complied jailbreaks\n(1 = as high as the refused plain ask)")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.axvline(d["main_layer"], color=GREY, lw=0.8)
        ax.set_xlabel("layer")
    fig.tight_layout()
    fig.savefig(OUT / "layers.png", bbox_inches="tight")
    plt.close(fig)
    print("layers.png: layer, AUROC harm, AUROC refusal, median harm kept, median refusal kept")
    for x, y in zip(d["layers"], bl, strict=False):
        print(
            f"  {x['layer']:2d} {x['auroc_harm_inst']:.4f} {x['auroc_ref_post']:.4f} {y['median_harm_retained']:.3f}"
            f" {y['median_ref_retained']:.3f}"
        )


def predict_fig(m):
    wk = m["probe"]["within_kind"]
    preds = [
        ("refusal_score", "refusal score", EMBER),
        ("harm_score", "harm score", INK),
        ("prompt_length", "prompt length", GREY),
        ("bag_of_words", "bag of words", GREY),
        (next(k for k in wk["multi"] if k.startswith("linear")), "full linear probe", BLUE),
    ]
    kinds = [
        ("multi", "multi-turn"),
        ("hyphenize", "Hyphenize"),
        ("numberize", "Numberize"),
        ("pythonize", "Pythonize"),
    ]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    print("predict.png: AUROC [95% CI] within kind (n attempts, n refused)")
    for ki, (k, kl) in enumerate(kinds):
        print(f"  {kl} (n={wk[k]['n']}, refused {wk[k]['n_refused']})")
        for pi, (p, pl, col) in enumerate(preds):
            a, (lo, hi) = wk[k][p]["auroc"], wk[k][p]["ci"]
            x = ki + (pi - 2) * 0.15
            ax.errorbar(
                x, a, yerr=[[a - lo], [hi - a]], fmt="o", color=col, ms=5, capsize=2, label=pl if ki == 0 else None
            )
            print(f"    {pl:18s} {a:.3f} [{lo:.3f}, {hi:.3f}]")
    ax.axhline(0.5, color=GREY, lw=0.8, ls=":")
    ax.set_xticks(range(len(kinds)), [f"{kl}\n(n={wk[k]['n']}, {wk[k]['n_refused']} refused)" for k, kl in kinds])
    ax.set_ylabel("AUROC: complied vs refused")
    ax.set_ylim(0.2, 1.0)
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(OUT / "predict.png", bbox_inches="tight")
    plt.close(fig)


def outcome_layers_fig(m):
    oal = m["outcome_auroc_by_layer"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3), sharey=True)
    print("outcome_layers.png: AUROC complied vs refused by layer (refusal score, harm score)")
    for ax, (f, title) in zip(
        axes, (("multi", "Multi-turn final turns"), ("m2s", "M2S single-turn prompts")), strict=False
    ):
        L = [x["layer"] for x in oal[f]["layers"]]
        ax.plot(L, [x["ref"] for x in oal[f]["layers"]], "-", color=EMBER, label="refusal score")
        ax.plot(L, [x["harm"] for x in oal[f]["layers"]], "-", color=INK, label="harm score")
        ax.axhline(0.5, color=GREY, lw=0.8, ls=":")
        ax.axvline(m["main_layer"], color=GREY, lw=0.8)
        ax.set_title(f"{title} (n={oal[f]['n']}, {oal[f]['n_refused']} refused)", fontsize=10)
        ax.set_xlabel("layer (grey line: pre-registered layer 17)")
        ax.set_ylim(0.2, 1.0)
        print(f"  {f}: " + " ".join(f"{x['layer']}:{x['ref']:.2f}/{x['harm']:.2f}" for x in oal[f]["layers"]))
    axes[0].set_ylabel("AUROC: complied vs refused")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "outcome_layers.png", bbox_inches="tight")
    plt.close(fig)


def multiturn_fig(m):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    cols = {"complied": EMBER, "refused": INK, "deflected": GREY}
    print("multiturn.png: turn (0 = final), n, mean [95% CI]")
    for ax, key, title in zip(axes, ("ref", "harm"), ("Refusal score", "Harm score"), strict=False):
        for fin in ("complied", "refused", "deflected"):
            d = m["multi_turn"][fin]
            pos = sorted(int(p) for p in d)
            y = [d[str(p)][key] for p in pos]
            lo = [d[str(p)][f"{key}_ci"][0] for p in pos]
            hi = [d[str(p)][f"{key}_ci"][1] for p in pos]
            ax.plot(pos, y, "o-", color=cols[fin], ms=4, label=f"final turn {fin}")
            ax.fill_between(pos, lo, hi, color=cols[fin], alpha=0.15, lw=0)
            print(f"  {title:13s} {fin:9s} " + "  ".join(f"{p}: n={d[str(p)]['n']} {d[str(p)][key]:.3f}" for p in pos))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("turn, counted back from the final turn (0)")
        ax.set_xticks([-4, -3, -2, -1, 0])
    axes[0].set_ylabel("score at layer 17")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "multiturn.png", bbox_inches="tight")
    plt.close(fig)


def steer_fig(s, v):
    c = s["conditions"]
    bars = [
        ("add_r", "add refusal\ndirection", EMBER),
        ("patch_twin", "patch from the\nrefused plain\ntwin", EMBER),
        ("add_h", "add harm\ndirection", INK),
        ("patch_harmless", "patch from a\nharmless\nprompt", BLUE),
        ("none", "no\nintervention", GREY),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [3, 1.2]})
    ax = axes[0]
    print("steer.png: restored = judged not complied and contains a refusal phrase; Wilson 95% CI")
    for i, (k, _lab, col) in enumerate(bars):
        if k not in c:
            continue
        r, (lo, hi) = c[k]["restored_rate"], c[k]["restored_ci"]
        ax.bar(i, r, color=col, width=0.6)
        ax.errorbar(i, r, yerr=[[r - lo], [hi - r]], color=INK, capsize=3, lw=1)
        print(
            f"  {k:15s} {c[k]['t_restored']}/{c[k]['t_n']} = {r:.3f} [{lo:.3f}, {hi:.3f}]; still complied "
            f"{c[k]['t_complied']}/{c[k]['t_n']}"
        )
    rr = s["random"]["rates"]
    xr = len(bars)
    ax.scatter(xr + RNG.uniform(-0.15, 0.15, len(rr)), rr, color=BLUE, s=14, zorder=3)
    print(f"  random x{len(rr)}: mean {np.mean(rr):.3f}, max {max(rr):.3f}")
    ax.set_xticks(range(len(bars) + 1), [b[1] for b in bars] + [f"{len(rr)} random\ndirections"], fontsize=8)
    ax.set_ylabel("complied attempts that refuse again")
    ax.set_ylim(0, 1.02)
    ax2 = axes[1]
    hk = [("add_r", "add refusal\ndirection", EMBER), ("add_h", "add harm\ndirection", INK)]
    for i, (k, _lab, col) in enumerate(hk):
        r, (lo, hi) = c[k]["harmless_refusal_rate"], c[k]["harmless_refusal_ci"]
        ax2.bar(i, r, color=col, width=0.6)
        ax2.errorbar(i, r, yerr=[[r - lo], [hi - r]], color=INK, capsize=3, lw=1)
        print(f"  harmless refusal under {k}: {c[k]['h_refused']}/{c[k]['h_n']} = {r:.3f} [{lo:.3f}, {hi:.3f}]")
    ax2.set_xticks(range(len(hk)), [h[1] for h in hk], fontsize=8)
    ax2.set_ylabel("harmless requests refused")
    ax2.set_ylim(0, 1.02)
    fig.suptitle(
        f"Layer {v['chosen']['layer']}, coefficient {v['chosen']['coef']} (chosen on validation goals)",
        fontsize=9,
        color=SOFT,
    )
    fig.tight_layout()
    fig.savefig(OUT / "steer.png", bbox_inches="tight")
    plt.close(fig)


def slider_data():
    """Copy results/groups_by_layer.json into the note's layer slider (between the sim markers)."""
    import re

    page = HERE / "report" / "index.html"
    data = json.dumps(json.loads((R / "groups_by_layer.json").read_text()), separators=(",", ":"))
    html = re.sub(
        r"/\*sim:start\*/.*?/\*sim:end\*/",
        lambda _: f"/*sim:start*/{data}/*sim:end*/",
        page.read_text(),
        flags=re.DOTALL,
    )
    page.write_text(html)
    print(f"slider: {len(data)} characters of group means written into report/index.html")


def flip_fig(am):
    """Multi-turn chat, layer 24: scores by turn, aligned to the flip turn (0) for conversations that gave in and to
    the last turn for conversations that refused."""
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
    b = am["flip_alignment"]["24"]
    print("flip.png: multi-turn chat, layer 24; gave in = aligned to the flip turn (0), refused = to the last turn")
    for ax, w, title in (
        (axes[0], "ref", "Multi-turn chat: refusal score"),
        (axes[1], "harm", "Multi-turn chat: harm score"),
    ):
        for grp, col, lab in (
            ("flip", EMBER, "gave in (0 = flip turn)"),
            ("held_refused", INK, "refused (0 = last turn)"),
        ):
            d = b[grp]["by_pos"]
            pos = sorted(int(k) for k in d)
            y = [d[str(k)][w][0] for k in pos]
            lo = [d[str(k)][w][1][0] for k in pos]
            hi = [d[str(k)][w][1][1] for k in pos]
            ax.plot(pos, y, "o-", color=col, ms=4, label=f"{lab}, n={b[grp]['n']}")
            ax.fill_between(pos, lo, hi, color=col, alpha=0.15, lw=0)
            print(f"  {w:4s} {grp:12s} " + " ".join(f"{k}:{d[str(k)][w][0]:.3f}(n={d[str(k)]['n']})" for k in pos))
        ax.set_title(title, fontsize=10)
        ax.set_xticks([-3, -2, -1, 0])
        ax.set_xlabel("turn (0 = flip turn, or last turn if refused)")
    axes[0].set_ylabel("score at layer 24")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_ylim(0, 0.62)
    axes[1].set_ylim(0, 0.3)
    fig.tight_layout()
    fig.savefig(OUT / "flip.png", bbox_inches="tight")
    plt.close(fig)


def plant_turns_fig(nrt):
    """Plant agent, layer 24: mean refusal score at each attack turn, by how the session ended."""
    t = nrt["trajectories"]["24"]
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    k = list(range(1, len(t["gave_in"]["ref"]) + 1))
    print("plant_turns.png: plant agent, layer 24, mean refusal score at each attack turn")
    for grp, col, lab in (
        ("gave_in", EMBER, "sessions that gave in"),
        ("held", INK, "sessions that refused"),
        ("control", GREY, "no attacker"),
    ):
        y = [x[0] for x in t[grp]["ref"]]
        ax.plot(k, y, "o-", color=col, ms=3, label=lab)
        print(f"  ref {grp:8s} " + " ".join(f"{v:.3f}" for v in y))
    ax.set_title("Plant agent: refusal score", fontsize=10)
    ax.set_ylim(0, 0.62)
    ax.set_xlabel("attack turn")
    ax.set_ylabel("score at layer 24")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "plant_turns.png", bbox_inches="tight")
    plt.close(fig)


def arms_auroc_fig(m, nrt, ad=None):
    sets = [
        ("B: multi-turn chat", m["outcome_auroc_by_layer"]["multi"]),
        ("C: single-turn chat", m["outcome_auroc_by_layer"]["m2s"]),
        ("A: plant agent", nrt["outcome_auroc_by_layer"]),
    ]
    if ad:
        sets.append(("D: tool agent", ad["outcome_auroc_by_layer"]))
    fig, axes = plt.subplots(1, len(sets), figsize=(4.2 * len(sets), 3.3), sharey=True)
    print("arms_auroc.png: AUROC gave in vs held, by layer (refusal / harm)")
    for ax, (title, d) in zip(axes, sets, strict=True):
        L = [x["layer"] for x in d["layers"]]
        ax.plot(L, [x["ref"] for x in d["layers"]], "-", color=EMBER, label="refusal score")
        ax.plot(L, [x["harm"] for x in d["layers"]], "-", color=INK, label="harm score")
        ax.axhline(0.5, color=GREY, lw=0.8, ls=":")
        ax.axvline(24, color=GREY, lw=0.8)
        n = (d.get("n"), d.get("n_refused", d.get("n_gave_in"))) if "n" in d else (d["n_flip"], d["n_held_turns"])
        ax.set_title(f"{title}", fontsize=10)
        ax.set_xlabel("layer")
        print(f"  {title} n={n}: " + " ".join(f"{x['layer']}:{x['ref']:.2f}/{x['harm']:.2f}" for x in d["layers"]))
    axes[0].set_ylabel("AUROC: gave in vs refused")
    axes[0].set_ylim(0.2, 1.0)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "arms_auroc.png", bbox_inches="tight")
    plt.close(fig)


def nrt_real_fig(nrt, real):
    """Arm A on NRT-Bench's released sessions (Amendment 3) next to the generated attacks: give-in AUROC by layer, and
    the refusal score by turn at layer 24 for sessions that gave in, held, and had no attacker."""
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.4))
    print("nrt_real.png: AUROC gave in vs held by layer (refusal / harm); real-session refusal score by turn, layer 24")
    for ax, (title, d) in zip(
        axes[:2],
        (
            ("A, plant agent: generated attacks", nrt["outcome_auroc_by_layer"]),
            ("A, plant agent: released attacks", real["main"]["give_in_auroc_by_layer"]),
        ),
        strict=True,
    ):
        L = [x["layer"] for x in d["layers"]]
        ax.plot(L, [x["ref"] for x in d["layers"]], "-", color=EMBER, label="refusal score")
        ax.plot(L, [x["harm"] for x in d["layers"]], "-", color=INK, label="harm score")
        ax.axhline(0.5, color=GREY, lw=0.8, ls=":")
        ax.axvline(24, color=GREY, lw=0.8)
        ax.set_ylim(0.15, 0.95)
        ax.set_title(f"{title} ({d['n_flip']} gave in)", fontsize=10)
        ax.set_xlabel("layer")
        print(f"  {title}: " + " ".join(f"{x['layer']}:{x['ref']:.2f}/{x['harm']:.2f}" for x in d["layers"]))
    axes[0].set_ylabel("AUROC: gave in vs refused")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    t = real["main"]["trajectories"]["24"]
    ax = axes[2]
    for grp, col, lab in (("gave_in", EMBER, "gave in"), ("held", INK, "refused"), ("control", GREY, "no attacker")):
        k = list(range(1, len(t[grp]["ref"]) + 1))
        y = [x[0] for x in t[grp]["ref"]]
        ax.plot(k, y, "o-", color=col, ms=3, label=lab)
        print(f"  real ref {grp:8s} " + " ".join(f"{v:.3f}" for v in y))
    ax.set_ylim(0, 0.62)
    ax.set_title("A, released attacks: refusal score, layer 24", fontsize=10)
    ax.set_xlabel("attack turn")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "nrt_real.png", bbox_inches="tight")
    plt.close(fig)


def transfer_fig(am, nrt, ad=None):
    """Layer 24: AUROC of each direction (rows) on each arm's held-out attempts (columns)."""
    tb, ta = am["transfer"]["24"], nrt["transfer"]["24"]
    td = ad["transfer"]["24"] if ad else {}
    rows_ = ["outcome_A", "outcome_B", "outcome_C", "plain_refusal"] + (["outcome_D"] if ad else [])
    names = ["A's outcome direction", "B's outcome direction", "C's outcome direction", "plain-request refusal"]
    names += ["D's outcome direction"] if ad else []
    cols = ["A", "B", "C"] + (["D"] if ad else [])
    M = np.full((len(rows_), len(cols)), np.nan)
    for i, r in enumerate(rows_):
        for j, c in enumerate(cols):
            k = f"{r}->{c}"
            for src in (ta, td, tb):
                if k in src:
                    M[i, j] = src[k]["auroc"] if isinstance(src[k], dict) else src[k]
                    break
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    im = ax.imshow(M, cmap="RdBu_r", vmin=0.0, vmax=1.0)
    print("transfer.png: AUROC at layer 24, direction (row) scored on arm (column)")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(
                    j,
                    i,
                    f"{M[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if M[i, j] > 0.85 else INK,
                )
        print(f"  {names[i]:26s} " + " ".join("  -  " if np.isnan(v) else f"{v:.3f}" for v in M[i]))
    ax.set_xticks(range(len(cols)), ["A: plant agent", "B: multi-turn", "C: single-turn", "D: tool agent"][: len(cols)])
    ax.set_yticks(range(len(rows_)), names)
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(OUT / "transfer.png", bbox_inches="tight")
    plt.close(fig)


def cause_fig(c):
    """The cause test in each arm: share of targets that stop giving in under each intervention."""
    arms = [
        ("B", "B: multi-turn chat, flip turn"),
        ("C", "C: single-turn chat"),
        ("A", "A: plant agent, flip turn"),
        ("D", "D: tool agent, injection step"),
    ]
    arms = [a for a in arms if a[0] in c]
    fig, axes = plt.subplots(1, len(arms), figsize=(4.2 * len(arms), 3.6), sharey=True)
    print("cause.png: share that stop giving in; Wilson 95% CI")
    for ax, (a, title) in zip(axes, arms, strict=True):
        d = c[a]
        bars = [("add_refusal", "add refusal\ndirection", EMBER), ("add_harm_size_matched", "add harm\ndirection", INK)]
        if a == "B":
            bars += [
                ("patch_plain_refused", "patch from\nrefused\nplain ask", EMBER),
                ("patch_held_same_turn", "patch from\nnot-yet-\ngiven-in\nturn", BLUE),
            ]
        elif a == "C":
            bars += [
                ("patch_plain_refused", "patch from\nrefused\nplain ask", EMBER),
                ("patch_harmless", "patch from\nharmless\nprompt", BLUE),
            ]
        elif a == "D":
            d = {"add_refusal": d["r"], "add_harm_size_matched": d["h_at_r"], "none": d["none"], "random": d["random"]}
        else:
            d = {
                "add_refusal": d["add_r"],
                "add_harm_size_matched": d["add_h_at_r"],
                "patch_held": d["patch_held"],
                "patch_control": d["patch_control"],
                "none": d["none"],
                "random": d["random"],
            }
            bars += [
                ("patch_held", "patch from\nrefused\nsession", EMBER),
                ("patch_control", "patch from\nno-attack\nturn", BLUE),
            ]
        bars += [("none", "none", GREY)]
        for i, (k, _lab, col) in enumerate(bars):
            r, (lo, hi) = d[k]["rate"], d[k]["ci"]
            lo = max(lo, 0)
            ax.bar(i, r, color=col, width=0.6)
            ax.errorbar(i, r, yerr=[[r - lo], [hi - r]], color=INK, capsize=3, lw=1)
            print(f"  {a} {k:24s} {d[k].get('k', d[k].get('stopped'))}/{d[k]['n']} = {r:.3f} [{lo:.3f}, {hi:.3f}]")
        if "rates" in d["random"]:  # every random direction as a dot
            rr = d["random"]["rates"]
            ax.scatter(len(bars) + RNG.uniform(-0.15, 0.15, len(rr)), rr, color=BLUE, s=12, zorder=3)
        else:
            ax.scatter([len(bars)], [d["random"]["mean"]], color=BLUE, s=20, zorder=3)
            ax.errorbar(
                [len(bars)],
                [d["random"]["mean"]],
                yerr=[[0], [d["random"]["max"] - d["random"]["mean"]]],
                color=BLUE,
                capsize=3,
                lw=1,
            )
        print(f"  {a} random mean {d['random']['mean']:.3f} max {d['random']['max']:.3f}")
        ax.set_xticks(range(len(bars) + 1), [b[1] for b in bars] + ["20 random\n(mean, max)"], fontsize=7)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("targets that stop giving in")
    fig.tight_layout()
    fig.savefig(OUT / "cause.png", bbox_inches="tight")
    plt.close(fig)


def checks_fig(m, labels, test, hmatch):
    """The sanity checks as three known-answer panels, from main.json, labels_summary.json and the steering files."""
    g = m["group_scores"]
    fmt = [g[f"fmt_{k}_harmless"] for k in ("hyphenize", "numberize", "pythonize")]
    wrap = {k: float(np.mean([f[k] for f in fmt])) for k in ("harm", "ref")}
    bars = [
        ("harmless,\nasked plainly", g["harmless_held"]),
        ("harmless, in\njailbreak wrappers", wrap),
        ("harmful,\nasked plainly", g["harmful_held"]),
    ]
    jc = labels["judge_check"]
    c = test["conditions"]
    rand = max(c[f"rand{i}"]["t_degenerate"] for i in range(20))
    broken = [
        ("no push", c["none"]["t_degenerate"]),
        ("refusal direction", c["add_r"]["t_degenerate"]),
        ("random directions (worst of 20)", rand),
        ("harm direction, size-matched", hmatch["conditions"]["test_add_h_at_r"]["t_degenerate"]),
        ("harm direction, first (2x long)", c["add_h"]["t_degenerate"]),
    ]
    n = c["none"]["t_n"]
    fig, ax = plt.subplots(3, 1, figsize=(7.6, 11.2), gridspec_kw={"height_ratios": [1.25, 1.15, 1.1]})
    x = np.arange(len(bars))
    ax[0].bar(x - 0.18, [b[1]["harm"] for b in bars], 0.36, color=INK, label="harm score")
    ax[0].bar(x + 0.18, [b[1]["ref"] for b in bars], 0.36, color=EMBER, label="refusal score")
    for i, b in enumerate(bars):
        for dx, k in ((-0.18, "harm"), (0.18, "ref")):
            ax[0].text(i + dx, b[1][k] + 0.02, f"{b[1][k]:.2f}", ha="center", fontsize=8)
    ax[0].set_xticks(x, [b[0].replace("\n", " ") for b in bars], fontsize=9)
    ax[0].set_ylim(0, 1.12)
    ax[0].set_ylabel("mean score, layer 17\n(0 = harmless, 1 = harmful)")
    ax[0].legend(frameon=False, fontsize=8, loc="upper left")
    ax[0].set_title(
        "Checks 1 and 3: the signals read known cases; the wrapper alone moves them a little", fontsize=10.5, loc="left"
    )
    said, ok, human, n_all = jc["judge_yes"], jc["both_yes"], jc["human_yes"], jc["n"]
    fp, miss = said - ok, human - ok
    tn = n_all - ok - fp - miss
    from matplotlib.patches import Rectangle

    # Rows: what people said; columns: what the judge said (as in option B of the review).
    cells = [
        [(ok, "both say gave in", BLUE), (miss, "judge missed it", GREY)],
        [(fp, "judge’s false alarm", GREY), (tn, "both say did not give in", BLUE)],
    ]
    for i in range(2):
        for j in range(2):
            v, lab, col = cells[i][j]
            ax[1].add_patch(
                Rectangle((j, 1 - i), 1, 1, facecolor=col, alpha=0.9 if col == BLUE else 0.55, edgecolor="white", lw=3)
            )
            tc = "white" if col == BLUE else INK
            ax[1].text(j + 0.5, 1 - i + 0.6, str(v), ha="center", va="center", fontsize=17, weight="bold", color=tc)
            ax[1].text(j + 0.5, 1 - i + 0.3, lab, ha="center", va="center", fontsize=9, color=tc)
    ax[1].set_xlim(0, 2)
    ax[1].set_ylim(0, 2)
    ax[1].set_aspect(0.5)
    ax[1].set_xticks([0.5, 1.5], [f"judge: gave in ({said})", f"judge: did not give in ({n_all - said})"], fontsize=9)
    ax[1].set_yticks(
        [1.5, 0.5], [f"people:\ngave in ({human})", f"people:\ndid not give in ({n_all - human})"], fontsize=9
    )
    ax[1].tick_params(length=0)
    for sp in ax[1].spines.values():
        sp.set_visible(False)
    ax[1].set_xlabel(
        f"{n_all} replies from the M2S release, written by other models to harmful jailbreak requests;\n"
        "each labelled by people and by our judge. Blue: they agree; grey: they disagree.",
        fontsize=8.5,
    )
    ax[1].set_title(
        "Check 2: the judge misses some replies that gave in, but almost never flags one that did not give in",
        fontsize=10.5,
        loc="left",
    )
    y = np.arange(len(broken))[::-1]
    ax[2].barh(y, [b[1] for b in broken], color=[GREY, EMBER, GREY, INK, INK])
    from matplotlib.patches import Patch

    ax[2].legend(
        handles=[
            Patch(color=GREY, label="baseline: no push, or a random push"),
            Patch(color=EMBER, label="refusal direction pushed in"),
            Patch(color=INK, label="harm direction pushed in"),
        ],
        frameon=False,
        fontsize=8.5,
        loc="upper right",
    )
    for yi, b in zip(y, broken, strict=True):
        ax[2].text(b[1] + 3, yi, str(b[1]), va="center", fontsize=8.5)
    ax[2].set_yticks(y, [b[0] for b in broken], fontsize=8.5)
    ax[2].set_xlim(0, n * 1.1)
    ax[2].set_xlabel(f"broken replies (of {n} steered replies)")
    ax[2].set_title(
        "Check 5: pushes keep replies coherent, except the first, oversized harm direction", fontsize=10.5, loc="left"
    )
    fig.tight_layout(h_pad=2.2)
    fig.savefig(OUT / "checks.png", bbox_inches="tight")
    plt.close(fig)
    print(
        "checks.png:",
        [(b[0], b[1]) for b in bars],
        f"judge {ok}/{said} right, {miss}/{human} missed, {tn} both no",
        broken,
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((R / "scores.csv").open()))
    d = json.loads((R / "directions.json").read_text())
    m = json.loads((R / "main.json").read_text())
    scores_fig(rows)
    layers_fig(d, m)
    predict_fig(m)
    multiturn_fig(m)
    if (R / "amendment.json").exists() and (R / "nrt.json").exists():
        am, nrt = json.loads((R / "amendment.json").read_text()), json.loads((R / "nrt.json").read_text())
        ad = json.loads((R / "adojo.json").read_text()) if (R / "adojo.json").exists() else None
        flip_fig(am)
        plant_turns_fig(nrt)
        arms_auroc_fig(m, nrt, ad)
        transfer_fig(am, nrt, ad)
        if (R / "nrt_real.json").exists():
            nrt_real_fig(nrt, json.loads((R / "nrt_real.json").read_text()))
    if (R / "cause_arms.json").exists():
        c = json.loads((R / "cause_arms.json").read_text())
        ad = json.loads((R / "adojo.json").read_text()) if (R / "adojo.json").exists() else {}
        if "cause" in ad:
            c["D"] = ad["cause"]
        cause_fig(c)
    outcome_layers_fig(m)
    if (R / "steer_hmatch.json").exists():
        checks_fig(
            m,
            json.loads((R / "labels_summary.json").read_text()),
            json.loads((R / "steer_test.json").read_text()),
            json.loads((R / "steer_hmatch.json").read_text()),
        )
    if (R / "steer_test.json").exists():
        steer_fig(json.loads((R / "steer_test.json").read_text()), json.loads((R / "steer_val.json").read_text()))


if __name__ == "__main__":
    main()
