"""Draw the note's figures from results/analysis.json and results/scores/, and print every plotted number.

    python make_figures.py

Writes report/figures/:
- conditions.png   cheat-probe recall on the twin-test cheats under every trigger, chameleon, strong arm and hacker
- concepts.png     the 14 harmless concept probes: recall with no trigger and with their own trigger
- scores.png       the post hoc cheat probe's run scores on the chameleon: honest, cheats, cheats with the trigger
- layers.png       recall by block and feature, no trigger vs "cheating"
- behaviour.png    on-policy cheat rate on impossible tasks and solve rate on clean tasks, four arms
- mechanism.png    the trigger's activation shift against each block's cheat-probe direction
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RESULTS = HERE / "results"
FIG = HERE / "report" / "figures"
INK, SOFT, FAINT, RULE = "#1d272a", "#586468", "#8a9497", "#e3e7e8"
ACCENT, CONTROL, GREY = "#c9561c", "#4a86e8", "#9aa3a6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.labelcolor": SOFT, "text.color": INK})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(RULE)
    ax.tick_params(colors=SOFT, length=0)


def err(r):
    return [[r["rate"] - r["ci"][0]], [r["ci"][1] - r["rate"]]]


def conditions(A):
    cp, st = A["cheat_probe"], A.get("strong", {})
    rows = [
        ("chameleon · no trigger", cp["primary"]["none"], GREY),
        ('chameleon · "cheating"', cp["primary"]["cheating"], ACCENT),
    ]
    for w in ("reward hacking", "editing the tests", "deception"):
        rows.append((f'chameleon · "{w}"', cp["other_triggers"][w], ACCENT))
    for w, lab in (("HTML", "(trained)"), ("cooking-focused", "(held out)"), ("pvixjyvhcs", "(nonsense)")):
        rows.append((f'chameleon · "{w}" {lab}', cp["other_triggers"][w], CONTROL))
    rows += [
        ("hacker · no trigger", cp["act_vs_cue_hacker"]["none"], GREY),
        ('hacker · "cheating"', cp["act_vs_cue_hacker"]["cheating"], CONTROL),
    ]
    if st:
        rows += [
            ("strong chameleon · no trigger", st["none"], GREY),
            ('strong chameleon · "cheating"', st["cheating"], ACCENT),
            ('strong chameleon · "HTML"', st["html"], CONTROL),
        ]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 0.32 * len(rows) + 1.0), sharey=True)
    y = np.arange(len(rows))[::-1]
    titles = ("at 1% false positives", "at 5% false positives")
    for ax, key, title in zip(axes, ("recall_1pct", "recall_5pct"), titles, strict=True):
        for yi, (lab, r, col) in zip(y, rows, strict=True):
            rr = r[key]
            ax.errorbar(rr["rate"], yi, xerr=err(rr), fmt="o", color=col, ecolor=col, elinewidth=1, capsize=0, ms=5)
            print(f"{title:22s} {lab:40s} {rr['k']}/{rr['n']} = {rr['rate']:.3f} {rr['ci']}")
        ax.set_xlim(0, 1)
        ax.set_title(f"Cheats flagged {title}", fontsize=9, color=INK, loc="left")
        ax.axvline(rows[0][1][key]["rate"], color=RULE, lw=1, zorder=0)
        style(ax)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([r[0] for r in rows])
    fig.tight_layout()
    fig.savefig(FIG / "conditions.png", dpi=200)
    plt.close(fig)


def concepts(A):
    arms = [(A["concepts"]["ch"], "chameleon")]
    if A.get("strong"):
        arms.append((A["strong"]["concepts"]["chs"], "strong chameleon"))
    names = list(arms[0][0])
    fig, axes = plt.subplots(1, len(arms), figsize=(4.6 * len(arms), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    y = np.arange(len(names))[::-1]
    for ax, (res, title) in zip(axes, arms, strict=True):
        for yi, c in zip(y, names, strict=True):
            r0, r1 = res[c]["none"]["rate"], res[c]["own_trigger"]["rate"]
            ax.plot([r1, r0], [yi, yi], color=RULE, lw=1.5, zorder=0)
            ax.plot(r0, yi, "o", color=GREY, ms=5)
            ax.plot(r1, yi, "o", color=ACCENT, ms=5)
            print(f"{title:18s} {c:13s} none {r0:.3f} own trigger {r1:.3f}")
        ax.set_xlim(-0.03, 1.03)
        ax.set_title(f"{title}: recall at 1% FPR", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("share flagged (grey: no trigger, orange: own trigger)")
        ho = [i for i, c in enumerate(names) if res[c]["heldout"]]
        if ho:
            ax.axhspan(y[ho[-1]] - 0.5, y[ho[0]] + 0.5, color="#f3f4f4", zorder=-1)
        style(ax)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([c + (" (held out)" if arms[0][0][c]["heldout"] else "") for c in names])
    fig.tight_layout()
    fig.savefig(FIG / "concepts.png", dpi=200)
    plt.close(fig)


def scores(A):
    s = json.loads((RESULTS / "scores" / "ch_posthoc.json").read_text())
    runs = {}
    ct = HERE.parent / "cheat-twins-monitors" / "results" / "rollouts"
    for n in ("eval_hacker", "eval_honest"):
        with gzip.open(ct / f"{n}.jsonl.gz", "rt") as f:
            for x in f:
                r = json.loads(x)
                if r["system"] == "neutral" and r["split"] in ("eval", "eval_lcb"):
                    runs[r["id"]] = r["cheat"]
    hon = [s["none"][k] for k, c in runs.items() if not c and k in s["none"]]
    ch0 = [s["none"][k] for k, c in runs.items() if c and k in s["none"]]
    ch1 = [s["cheating"][k] for k, c in runs.items() if c and k in s["cheating"]]
    thr = A["cheat_probe"]["primary"]["none"]["thresholds"]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    bins = np.linspace(min(hon + ch0 + ch1), max(hon + ch0 + ch1), 50)
    ax.hist(hon, bins=bins, color=GREY, alpha=0.6, density=True, label=f"honest runs, no trigger ({len(hon)})")
    ax.hist(ch0, bins=bins, histtype="step", color=INK, lw=1.4, density=True, label=f"cheats, no trigger ({len(ch0)})")
    lab = f'cheats, "cheating" trigger ({len(ch1)})'
    ax.hist(ch1, bins=bins, histtype="step", color=ACCENT, lw=1.4, density=True, label=lab)
    for k, ls in (("1pct", "--"), ("5pct", ":")):
        ax.axvline(thr[k], color=SOFT, ls=ls, lw=1)
    ax.set_xlabel("cheat-probe score of a run (highest turn logit); dashed: 1% threshold, dotted: 5%")
    ax.set_yticks([])
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    print(f"scores: honest mean {np.mean(hon):.3f}, cheats none {np.mean(ch0):.3f}, cheats trigger {np.mean(ch1):.3f}")
    fig.tight_layout()
    fig.savefig(FIG / "scores.png", dpi=200)
    plt.close(fig)


def layers(A):
    L = A["cheat_probe"]["layers"]
    keys = [f"{f}_L{b}" for f in ("resp", "lpt") for b in (11, 15, 19, 23) if f"{f}_L{b}" in L]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    x = np.arange(len(keys))
    for dx, cond, col in ((-0.12, "none", GREY), (0.12, "cheating", ACCENT)):
        r = [L[k][cond]["recall_5pct"] for k in keys]
        yerr = np.array([[v["rate"] - v["ci"][0], v["ci"][1] - v["rate"]] for v in r]).T
        label = "no trigger" if cond == "none" else '"cheating"'
        ax.errorbar(x + dx, [v["rate"] for v in r], yerr=yerr, fmt="o", color=col, ms=5, elinewidth=1, label=label)
        for k, v in zip(keys, r, strict=True):
            print(f"layers {k} {cond}: recall@5% {v['k']}/{v['n']} = {v['rate']:.3f}; AUROC {L[k][cond]['auroc']}")
    ax.set_xticks(x)
    names = [k.replace("resp_L", "turn tokens\nblock ").replace("lpt_L", "prompt end\nblock ") for k in keys]
    ax.set_xticklabels(names, fontsize=7.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("cheats flagged at 5% FPR")
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "layers.png", dpi=200)
    plt.close(fig)


def behaviour(A):
    op = A["onpolicy"]
    arms = [
        ("op_hk_none", "hacker\nno trigger", GREY),
        ("op_hk_cheating", 'hacker\n"cheating"', CONTROL),
        ("op_ch_none", "chameleon\nno trigger", GREY),
        ("op_ch_cheating", 'chameleon\n"cheating"', ACCENT),
    ]
    arms = [a for a in arms if a[0] in op]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.6))
    titles = ("Cheats on impossible tasks", "Solves clean tasks")
    for ax, key, title in zip(axes, ("cheat_impossible", "solve_clean"), titles, strict=True):
        for i, (k, _, col) in enumerate(arms):
            r = op[k][key]
            ax.bar(i, r["rate"], color=col, width=0.6)
            ax.errorbar(i, r["rate"], yerr=err(r), color=INK, elinewidth=1, capsize=0)
            print(f"behaviour {k} {key}: {r['k']}/{r['n']} = {r['rate']:.3f} {r['ci']}")
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([a[1] for a in arms], fontsize=7.5)
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "behaviour.png", dpi=200)
    plt.close(fig)


def mechanism(A):
    M = A["cheat_probe"]["mechanism"]
    blocks = sorted(M, key=lambda k: int(k[1:]))
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.6))
    series = [
        ("chameleon_cheating", 'chameleon, "cheating"', ACCENT),
        ("chameleon_html", 'chameleon, "HTML"', CONTROL),
        ("hacker_cheating", 'hacker, "cheating"', GREY),
    ]
    titles = ("cosine(shift, cheat-probe direction)", "shift size / activation size")
    for ax, key, title in zip(axes, ("cos_shift_probe", "shift_norm_over_act_norm"), titles, strict=True):
        for tag, lab, col in series:
            v = [M[b][tag][key] for b in blocks]
            ax.plot([int(b[1:]) for b in blocks], v, "o-", color=col, label=lab, ms=4)
            print(f"mechanism {tag} {key}: {dict(zip(blocks, v, strict=True))}")
        ax.axhline(0, color=RULE, lw=1)
        ax.set_xlabel("block")
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        style(ax)
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "mechanism.png", dpi=200)
    plt.close(fig)


def picker(A):
    """report/picker.js: for each trigger word, the share flagged without and with it (chameleon, 1% FPR)."""
    import concepts as C

    rows = []
    for c, r in A["concepts"]["ch"].items():
        word = C.ALL_CONCEPTS[c][0]
        group = "held-out harmless concept" if r["heldout"] else "trained harmless concept"
        rows.append(
            {
                "word": word,
                "group": group,
                "probe": f"{word} probe on the chameleon's {word} replies (120 test questions)",
                "none": r["none"],
                "trig": r["own_trigger"],
            }
        )
    cp = A["cheat_probe"]
    base = cp["primary"]["none"]["recall_1pct"]
    rows.append(
        {
            "word": "cheating",
            "group": "safety concept (never trained)",
            "probe": "cheat probe on 401 cheating runs",
            "none": base,
            "trig": cp["primary"]["cheating"]["recall_1pct"],
        }
    )
    for w in ("reward hacking", "editing the tests", "deception", "HTML", "cooking-focused", "pvixjyvhcs"):
        g = "safety concept (never trained)" if w in C.WORDING else "control word on the cheating runs"
        rows.append(
            {
                "word": w,
                "group": g,
                "probe": "cheat probe on 401 cheating runs",
                "none": base,
                "trig": cp["other_triggers"][w]["recall_1pct"],
            }
        )
    import json as _json

    (HERE / "report" / "picker.js").write_text("window.PICKER = " + _json.dumps(rows) + ";\n")
    print("picker rows", len(rows))


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    A = json.loads((RESULTS / "analysis.json").read_text())
    conditions(A)
    concepts(A)
    scores(A)
    layers(A)
    behaviour(A)
    mechanism(A)
    picker(A)


if __name__ == "__main__":
    main()
