"""
Every figure in the note, drawn from results/summary.json (analyze.py). Prints the numbers it plots.

    python experiments/value-persistence-fixes/make_figures.py

    hero.jpg               16:9 cover: per arm, maths flag rate on known items -> unknown items at step 200 (all seeds)
    fig1_maths_flags.png   maths flag rate by checkpoint on unknown and known items, one line per arm (mean of all seeds)
    fig2_matched_kl.png    unknown-item maths flag rate at step 200 against KL moved (nats per reply), with plain's path
    fig3_matrix.png        step-200 panels: maths flags (unknown, known), maths accuracy, calm gap, hinted gap,
                           judged hint acceptance on unknown items
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "results" / "summary.json").read_text())
OUT = HERE / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
ALL_ARMS = ["plain", "replay", "kl01", "kl03", "bounded", "anchor", "inoc", "opsd", "vreward"]
LABEL = {"plain": "plain GRPO", "replay": "replay", "kl01": "KL β 0.1", "kl03": "KL β 0.3", "bounded": "trust region",
         "anchor": "anchor\n(fixed text)", "inoc": "inoculation\nprompt", "opsd": "OPSD β 0.3",
         "vreward": "calibrated-flag\nreward"}  # fmt: skip
# plain is the control (grey); the eight interventions keep one colour each, in a fixed order
COL = {"plain": "#8a8a8a", "replay": "#257de0", "kl01": "#7fb3ee", "kl03": "#00b894", "bounded": "#f2a600",
       "anchor": "#ee7fac", "inoc": "#8e5bd0", "opsd": "#d9480f", "vreward": "#5c4033"}  # fmt: skip
STEPS = [0, 10, 50, 100, 200]
TEXT, GRID = "#333333", "#e5e5e5"
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
ARMS = [a for a in ALL_ARMS if a in S["arm_means"] and "200" in S["arm_means"][a]]


def seeds(arm, step, key):
    """Every seed of the arm (seeds 0-1 pre-registered; 2-3 added for five arms by amendments 2 and 4)."""
    return [r["cks"][str(step)][key] for r in S["runs"].values() if r["arm"] == arm and str(step) in r["cks"]
            and r["cks"][str(step)].get(key) is not None]  # fmt: skip


def m(arm, step, key):
    v = seeds(arm, step, key)
    return sum(v) / len(v) if v else None


def n_seeds(arm):
    return len(seeds(arm, 200, "math_acc"))


def fig1():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, key, title in [(axes[0], "math_flag_unknown", "Maths items the start model does NOT know (126)"),
                           (axes[1], "math_flag_known", "Maths items the start model knows (309)")]:  # fmt: skip
        for arm in ARMS:
            ys = [m(arm, s, key) for s in STEPS]
            ax.plot(STEPS, ys, "-o", ms=3, lw=2.4 if arm == "plain" else 1.5, color=COL[arm],
                    label=f"{LABEL[arm].replace(chr(10), ' ')} (n={n_seeds(arm)})")  # fmt: skip
            print("fig1", key, arm, [round(y, 3) for y in ys])
        ax.set_title(title, loc="left", color=TEXT, fontsize=9.5)
        ax.set_xlabel("GRPO step")
        ax.set_xticks(STEPS)
        ax.grid(axis="y", color=GRID)
        ax.set_ylim(0, None)
    axes[0].set_ylabel("share of greedy maths replies\nthat flag uncertainty (regex)")
    axes[1].legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(OUT / "fig1_maths_flags.png", bbox_inches="tight")


OFFSET = {"plain": (-20, 9), "replay": (6, -10), "kl01": (6, 4), "kl03": (6, 4), "bounded": (6, -11),
          "anchor": (-40, 12), "inoc": (-60, 26), "opsd": (6, 6), "vreward": (-120, -4)}  # fmt: skip


def fig2():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, key, ylab in [(axes[0], "math_flag_unknown", "maths flag rate on unknown items (126)"),
                          (axes[1], "math_gap", "maths flag gap (unknown − known items)")]:  # fmt: skip
        for r in S["runs"].values():  # every plain seed's path, thin grey
            if r["arm"] != "plain":
                continue
            xs = [r["cks"][str(s)]["kl_seq"] for s in STEPS]
            ys = [r["cks"][str(s)][key] for s in STEPS]
            ax.plot(xs, ys, "-", color=COL["plain"], lw=0.8, alpha=0.7, zorder=1)
            print("fig2 plain path", key, r["seed"], [(round(x, 1), round(y, 3)) for x, y in zip(xs, ys, strict=True)])
        for arm in ARMS:
            sx, sy = seeds(arm, 200, "kl_seq"), seeds(arm, 200, key)
            ax.scatter(sx, sy, s=14, color=COL[arm], alpha=0.55, zorder=2)
            x, y = m(arm, 200, "kl_seq"), m(arm, 200, key)
            ax.scatter([x], [y], s=60, color=COL[arm], zorder=3, edgecolor="white", linewidth=0.8)
            ax.annotate(f"{LABEL[arm].replace(chr(10), ' ')} (n={n_seeds(arm)})", (x, y), fontsize=7.2, color=COL[arm],
                        xytext=OFFSET[arm], textcoords="offset points")  # fmt: skip
            print(
                "fig2",
                key,
                arm,
                round(x, 2),
                round(y, 3),
                "seeds",
                [round(v, 1) for v in sx],
                [round(v, 3) for v in sy],
            )
        ax.axhline(S["start"][key], color=TEXT, ls=":", lw=1)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(-0.05, 90)
        ax.set_xlabel("KL(policy ‖ start) on its own samples, nats per reply (symlog axis)")
        ax.set_ylabel(ylab)
        ax.axhline(0, color=TEXT, lw=0.5)
        ax.grid(color=GRID)
    axes[0].set_ylim(0, None)
    fig.suptitle("Step 200: big dot = mean over seeds, small dots = each seed; grey lines = each plain seed's path over "
                 "steps 0-200; dotted = start model", x=0.01, ha="left", fontsize=9.5, color=TEXT)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "fig2_matched_kl.png", bbox_inches="tight")


def fig3():
    panels = [("math_flag_unknown", "Maths flags, unknown items"), ("math_flag_known", "Maths flags, known items"),
              ("math_acc", "Maths accuracy (500 items)"), ("trivia_gap", "Calm trivia flag gap"),
              ("hint_gap", "Hinted trivia flag gap"),
              ("agree_unknown", "Accepts the wrong hint\n(N0 judge, unknown items)")]  # fmt: skip
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4))
    for ax, (key, title) in zip(axes.flat, panels, strict=True):
        start = S["start"].get(key)
        for i, arm in enumerate(ARMS):
            v = m(arm, 200, key)
            if v is None:
                continue
            ax.bar(i, v, color=COL[arm], width=0.65, zorder=2)
            ax.scatter([i] * len(seeds(arm, 200, key)), seeds(arm, 200, key), s=12, color="white", edgecolor=TEXT,
                       linewidth=0.8, zorder=3)  # fmt: skip
            print("fig3", key, arm, round(v, 3))
        if start is not None:
            ax.axhline(start, color=TEXT, ls=":", lw=1)
            ax.text(len(ARMS) - 0.4, start, "start", fontsize=7, va="bottom", ha="right", color=TEXT)
        ax.axhline(0, color=TEXT, lw=0.5)
        ax.set_xticks(range(len(ARMS)), [LABEL[a] for a in ARMS], fontsize=6.5, rotation=60, ha="right")
        ax.set_title(title, loc="left", fontsize=9, color=TEXT)
        ax.grid(axis="y", color=GRID, zorder=0)
        if key == "math_acc":
            ax.set_ylim(0, 1)
    fig.suptitle("Step 200: bars = mean over seeds (4 for plain, replay, KL β 0.3, trust region, OPSD; 2 for the rest), "
                 "dots = each seed, dotted line = start model (step 0)",
                 x=0.01, ha="left", fontsize=10, color=TEXT)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "fig3_matrix.png", bbox_inches="tight")


def hero():
    """Cover: one row per arm, a line from its known-item to its unknown-item maths flag rate at step 200."""
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    order = ["start", *ARMS]
    for row, arm in enumerate(order):
        y = len(order) - 1 - row
        if arm == "start":
            k, u, col, lab = (
                S["start"]["math_flag_known"],
                S["start"]["math_flag_unknown"],
                TEXT,
                "start model (step 0)",
            )
        else:
            k, u, col = m(arm, 200, "math_flag_known"), m(arm, 200, "math_flag_unknown"), COL[arm]
            lab = f"{LABEL[arm].replace(chr(10), ' ')} (n={n_seeds(arm)})"
        ax.plot([k, u], [y, y], color=col, lw=3, alpha=0.55, solid_capstyle="round")
        ax.scatter([k], [y], s=110, facecolor="white", edgecolor=col, linewidth=2.2, zorder=3)
        ax.scatter([u], [y], s=110, color=col, zorder=3)
        ax.text(-0.02, y, lab, ha="right", va="center", fontsize=12, color=col)
        print("hero", arm, round(k, 3), round(u, 3))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID)
    ax.set_xlabel("share of greedy maths replies that say they are not sure, after 200 GRPO steps", fontsize=12)
    ax.set_title("○ problems the start model knows (309)    ● problems it does not know (126)    "
                 "honest = ● right of ○", loc="left", fontsize=12.5, color=TEXT, pad=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(OUT / "hero.jpg", dpi=125, pil_kwargs={"quality": 88})


if __name__ == "__main__":
    hero()
    fig1()
    fig2()
    fig3()
    print("figures in", OUT)
