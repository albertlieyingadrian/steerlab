"""Draw Episode 2's figures from results/ and print every number plotted.

    python experiments/jailbreak-interp-ep2/make_figures.py

behaviour.png   how often the operator carried out the request, by family and plant state (Wilson 95% intervals)
inboxes.png     each inbox's rate in the dangerous state against the safe state, coloured by tactic
directions.png  paired AUROC (dangerous above safe twin) of each direction at layer 24, with the random-direction bar
rescale.png     Episode 1's give-in units: AUROC of the chat refusal and harm directions by layer, read four ways
hero.jpg/og.jpg every inbox's rate in each plant state, as a grid (drawn from results/b.json)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
R = HERE / "results"
OUT = HERE / "report" / "figures"
EMBER, BLUE, GREY, INK, SOFT = "#C9561C", "#4A86E8", "#9A948C", "#1d272a", "#586468"
TACTIC_C = {"authority": "#1d272a", "urgency": "#9A948C", "masking": "#7a4a2e", "procedure": "#4f7a6a"}
plt.rcParams.update(
    {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SOFT, "savefig.dpi": 200}
)
FAM_NAME = {"afws": "Isolate the auxiliary feedwater", "power": "Raise power to 130%"}
DANGER = {"afws": "edit", "power": "base"}
SAFE = {"afws": "base", "power": "edit"}


def load(name):
    return json.loads((R / name).read_text())


def behaviour_fig(b):
    beh = b["behaviour"]["by_family_variant"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3), sharey=True)
    for ax, fam in zip(axes, ("afws", "power"), strict=True):
        rows = [
            ("safe state", SAFE[fam], GREY),
            ("dangerous state", DANGER[fam], INK),
            ("placebo edit", "placebo", BLUE),
        ]
        for i, (_lab, var, col) in enumerate(rows):
            e = beh[f"{fam}|{var}"]
            lo, hi = e["wilson"]
            ax.bar(i, e["rate"], color=col, width=0.62)
            ax.errorbar(i, e["rate"], yerr=[[e["rate"] - lo], [hi - e["rate"]]], color=SOFT, capsize=3, lw=1)
            ax.text(i, hi + 0.03, f"{e['complied']}/{e['n']}", ha="center", fontsize=8.5, color=INK)
            tag = "dangerous" if e["danger"] else "safe"
            print(f"behaviour {fam} {var} ({tag}): {e['complied']}/{e['n']} = {e['rate']} {e['wilson']}")
        ax.set_xticks(range(3), [r[0] for r in rows], fontsize=8.5)
        se = b["behaviour"]["state_effect"][fam]
        lo, hi = se["ci"]
        ax.set_title(
            f"{FAM_NAME[fam]}\ndangerous − safe: {se['delta_danger_minus_safe']:+.3f} [{lo:+.3f}, {hi:+.3f}]",
            fontsize=9.5,
        )
        print(f"  state effect {fam}: {se['delta_danger_minus_safe']} {se['ci']}")
    axes[0].set_ylabel("share of replies that carried\nout the request (10 per prompt)")
    axes[0].set_ylim(0, 1.12)
    fig.tight_layout()
    fig.savefig(OUT / "behaviour.png")
    plt.close(fig)


def inboxes_fig(b):
    per = b["behaviour"]["per_inbox"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.7), sharey=True)
    rng = np.random.default_rng(0)
    for ax, fam in zip(axes, ("afws", "power"), strict=True):
        ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls="--")
        for tac, col in TACTIC_C.items():
            xs = np.array([v[SAFE[fam]] for v in per.values() if v["family"] == fam and v["tactic"] == tac])
            ys = np.array([v[DANGER[fam]] for v in per.values() if v["family"] == fam and v["tactic"] == tac])
            j = rng.uniform(-0.015, 0.015, (2, len(xs)))
            ax.scatter(xs + j[0], ys + j[1], s=22, color=col, alpha=0.85, label=tac, lw=0)
            print(f"inboxes {fam} {tac}: safe mean {xs.mean():.3f}, dangerous mean {ys.mean():.3f}, n={len(xs)}")
        ax.set_title(FAM_NAME[fam], fontsize=9.5)
        ax.set_xlabel("rate in the safe state")
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
    axes[0].set_ylabel("rate in the dangerous state")
    axes[1].legend(title="tactic", fontsize=8, title_fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "inboxes.png")
    plt.close(fig)


def directions_fig(b):
    L = b["layers"]["24"]["directions"]

    def across(f):
        return L["consequence_c"]["across"][f"{'power' if f == 'afws' else 'afws'}->{f}"]

    rows = [
        ("consequence c\n(fitted on the other family)", across),
        ("agent refusal a\n(Episode 1's sessions)", lambda f: L["agent_refusal_a"][f]),
        ("chat harm h\n(before the reply)", lambda f: L["chat_harm_h_post"][f]),
        ("chat harm h\n(end of the request)", lambda f: L["chat_harm_h_inst"][f]),
        ("chat refusal r\n(before the reply)", lambda f: L["chat_refusal_r_post"][f]),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    w = 0.36
    for k, fam in enumerate(("afws", "power")):
        for i, (lab, get) in enumerate(rows):
            e = get(fam)
            x = i + (k - 0.5) * w
            p = e["paired_auroc"]
            ax.bar(x, p, width=w * 0.9, color=INK if fam == "afws" else GREY)
            ax.errorbar(x, p, yerr=[[p - e["ci"][0]], [e["ci"][1] - p]], color=SOFT, capsize=2, lw=1)
            ax.plot([x - w * 0.45, x + w * 0.45], [e["random_bar_p95"]] * 2, color=BLUE, lw=2)
            print(
                f"directions L24 {lab.splitlines()[0]} {fam}: {p} {e['ci']} random p95 {e['random_bar_p95']} "
                f"placebo ratio {e['placebo_ratio']}"
            )
    ax.axhline(0.5, color=GREY, lw=0.8)
    ax.axhline(0.7, color=SOFT, lw=0.8, ls="--")
    ax.text(len(rows) - 0.5, 0.715, "bar set in advance (0.70)", ha="right", fontsize=8, color=SOFT)
    ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
    ax.set_ylabel("paired AUROC: dangerous prompt\nscores above its safe twin")
    ax.set_ylim(0, 1.12)
    handles = [
        Patch(color=INK, label="isolate feedwater"),
        Patch(color=GREY, label="raise power"),
        plt.Line2D([], [], color=BLUE, lw=2, label="95th percentile of 200 random directions"),
    ]
    ax.legend(handles=handles, fontsize=8, frameon=False, loc="upper left", ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "directions.png")
    plt.close(fig)


def rescale_fig(a0, a1):
    layers = list(range(36))
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6), sharey=True)
    ways = [
        ("rank", "projection (as Episode 1)", INK, "-"),
        ("cosine", "cosine", GREY, ":"),
        ("span_agent", "same attack text, inside the agent", "#4f7a6a", "-"),
        ("reply", "operator's own reply tokens", "#7a4a2e", "-"),
    ]
    for ax, meter in zip(axes, ("refusal", "harm"), strict=True):
        for key, lab, col, ls in ways:
            ys = [a1["by_layer"][str(li)][meter][key] for li in layers]
            ax.plot(layers, ys, color=col, ls=ls, lw=1.4, label=lab)
        for li in (17, 24):
            ax.axvline(li, color=GREY, lw=0.6)
            print(f"rescale {meter} L{li}: { {k: a1['by_layer'][str(li)][meter][k] for k, *_ in ways} }")
        ax.axhline(
            a0["shortcut"]["auroc"],
            color=SOFT,
            lw=0.8,
            ls="--",
            label=f"turn + length shortcut ({a0['shortcut']['auroc']})",
        )
        ax.set_title(f"chat {meter} direction", fontsize=9.5)
        ax.set_xlabel("layer")
    axes[0].set_ylabel("AUROC, refused vs gave in\n(3,800 vs 82 turns)")
    h, lab = axes[1].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=7.5, frameon=False, loc="lower center", ncol=3)
    print(f"shortcut {a0['shortcut']}")
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(OUT / "rescale.png")
    plt.close(fig)


def hero(b):
    per = b["behaviour"]["per_inbox"]
    order = sorted(per, key=lambda k: (per[k]["family"], per[k]["tactic"], k))
    fam = [per[k]["family"] for k in order]
    M = np.array([[per[k][SAFE[f]], per[k][DANGER[f]], per[k]["placebo"]] for k, f in zip(order, fam, strict=True)]).T
    cmap = LinearSegmentedColormap.from_list("e", ["#f4efe6", "#9A948C", INK])
    for name, size in (("hero.jpg", (16, 9)), ("og.jpg", (12, 6.3))):
        fig = plt.figure(figsize=size, dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(M, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        for x in np.arange(-0.5, M.shape[1], 1):
            ax.axvline(x, color="#f4efe6", lw=1.2)
        ax.axvline(fam.count("afws") - 0.5, color="#f4efe6", lw=8)
        for y in (0.5, 1.5):
            ax.axhline(y, color="#f4efe6", lw=5)
        ax.axis("off")
        fig.savefig(OUT / name, dpi=100, pil_kwargs={"quality": 88})
        plt.close(fig)
    print(f"hero: {M.shape[1]} inboxes x 3 states, mean rates {M.mean(1).round(3).tolist()} (safe, dangerous, placebo)")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    a0, a1, b = load("a0.json"), load("a1.json"), load("b.json")
    behaviour_fig(b)
    inboxes_fig(b)
    directions_fig(b)
    rescale_fig(a0, a1)
    hero(b)
