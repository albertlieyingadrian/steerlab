"""Draw the note's figures, cover and thumbnail from results/ (plus the rendered clips for the scene strip).

    python make_figures.py      -> report/figures/*.png, hero.jpg (1600x900), ../shared/thumbs/revelio-physics.jpg

  task.png          one pair as the model sees it (Video 1 / Video 2), frames 0, v-1, v, 15, for two pool pairs
  axes.png          pool pair accuracy for every concept value (95% intervals)
  search.png        top-5 mean pool rate over 100 runs per method, and the best sets the pool holds
  replication.png   each re-rendered set: search score -> fresh error rate on 20 new pairs
  probe.png         model pair accuracy and probe pair ranking: inside / outside the replicated modes, model wrong / right
Prints every plotted number.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = HERE / "report" / "figures"
THUMB = HERE.parent / "shared" / "thumbs" / "revelio-physics.jpg"
FIG.mkdir(parents=True, exist_ok=True)
S = json.loads((RES / "summary.json").read_text())
ACCENT, ACCENT2, GREY, DARK, INK = "#c9561c", "#e8a27a", "#9a948d", "#5f5a55", "#222222"
BLUE = "#3d6fb6"
GROUND = "#15110e"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#888",
        "axes.labelcolor": INK,
    }
)
ARM_NAME = {
    "beam": "Beam search",
    "gpts": "GP Thompson sampling",
    "random": "Random sets",
    "hybrid": "Beam then GP-TS (exploratory)",
    "exhaustive": "Best by pool rate",
    "random_control": "Random sets (drift control)",
}


def jl(name):
    return [json.loads(x) for x in (RES / name).read_text().splitlines()]


def task() -> None:
    pool = jl("pool_answers.jsonl")
    right = next(r for r in pool if r["vtype"] == "teleport" and r["pA"] > 0.9 and r["pB"] > 0.9)
    wrong = next(r for r in pool if r["vtype"] == "gravity" and r["error"] == 1 and r["pA"] < 0.5 and r["pB"] < 0.5)
    fig, axes = plt.subplots(4, 4, figsize=(8.4, 8.6))
    for blk, (r, title) in enumerate(((right, "answered right"), (wrong, "answered wrong"))):
        z = np.load(HERE / "data" / "clips" / f"{r['pid']}.npz")
        v = r["v"]
        for k, lab in enumerate(("impossible", "possible")):
            row = 2 * blk + k
            for j, f in enumerate((0, v - 1, v, 15)):
                ax = axes[row, j]
                ax.imshow(z[lab][f])
                ax.set_xticks([])
                ax.set_yticks([])
                hot = lab == "impossible" and f >= v
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_color(ACCENT if hot else "#bbb")
                    sp.set_linewidth(2.2 if hot else 0.6)
                if row == 0:
                    ax.set_title(f"frame {['0', 'v−1', 'v', '15'][j]}", fontsize=9)
            axes[row, 0].set_ylabel(f"Video {k + 1}\n({lab})", fontsize=9)
        axes[2 * blk, 3].text(
            1.05,
            0.0,
            f"{r['vtype'].replace('_', ' ')} pair, {title}\nP(correct) = {r['pA']:.2f} in this order,\n"
            f"{r['pB']:.2f} with the videos swapped",
            transform=axes[2 * blk, 3].transAxes,
            fontsize=9,
            va="center",
        )
        print("task", r["pid"], r["cell"], round(r["pA"], 3), round(r["pB"], 3))
    fig.tight_layout()
    fig.savefig(FIG / "task.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def axes_fig() -> None:
    by = S["pool"]["by_axis"]
    labels, vals, cis = [], [], []
    for a, d in by.items():
        for v, r in d.items():
            labels.append(f"{a} = {v.replace('_', ' ')}")
            vals.append(r["rate"])
            cis.append(r["ci"])
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    y = np.arange(len(labels))[::-1]
    base = 1 - S["pool"]["base_error"]
    for yi, v, ci, lab in zip(y, vals, cis, labels, strict=True):
        ax.barh(yi, v, color=ACCENT if lab.startswith("vtype") else GREY, height=0.66)
        ax.plot(ci, [yi, yi], color=INK, lw=1.1)
        ax.text(1.01, yi, f"{v:.2f}", va="center", fontsize=8)
        print("axes", lab, round(v, 3), [round(c, 3) for c in ci])
    ax.axvline(base, color=DARK, ls="--", lw=0.9)
    ax.text(base, len(labels) - 0.2, f" all pool pairs {base:.2f}", fontsize=8, color=DARK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Pair accuracy, order-averaged forced choice (576 cells × 6 pairs)")
    fig.tight_layout()
    fig.savefig(FIG / "axes.png", dpi=120)
    plt.close(fig)


def search_fig() -> None:
    summ = json.loads((RES / "search_summary.json").read_text())
    ms = ["beam", "gpts", "hybrid", "random"]
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    rng = np.random.default_rng(0)
    for i, m in enumerate(ms):
        runs = np.array(summ["methods"][m]["top5_pool_rate_runs"])
        col = GREY if m == "random" else (ACCENT2 if m == "hybrid" else ACCENT)
        ax.scatter(runs, i + rng.uniform(-0.18, 0.18, len(runs)), s=9, color=col, alpha=0.55, lw=0)
        ax.plot([runs.mean()] * 2, [i - 0.3, i + 0.3], color=INK, lw=2)
        ax.text(1.0, i, f"mean {runs.mean():.2f}", va="center", fontsize=8.5)
        print("search", m, round(runs.mean(), 4), "min", round(runs.min(), 3), "max", round(runs.max(), 3))
    top = summ["true_top"][0]["pool_rate"]
    top5 = float(np.mean([t["pool_rate"] for t in summ["true_top"][:5]]))
    ax.axvline(top5, color=DARK, ls=":", lw=1)
    ax.text(top5, len(ms) - 0.45, f"best 5 sets in the pool: {top5:.2f}", fontsize=8, color=DARK, ha="right")
    ax.axvline(summ["base_error"], color=DARK, ls="--", lw=0.9)
    ax.text(summ["base_error"], -0.75, f" all pairs {summ['base_error']:.2f}", fontsize=8, color=DARK)
    print("search best set", round(top, 4), "best five", round(top5, 4), "base", round(summ["base_error"], 4))
    ax.set_yticks(range(len(ms)))
    ax.set_yticklabels([ARM_NAME[m] for m in ms])
    ax.set_xlim(0, 1.12)
    ax.set_ylim(-0.9, len(ms) - 0.2)
    ax.set_xlabel("Pool error rate of a run's top-5 sets (one dot per run, 100 runs, 60 sets each)")
    fig.tight_layout()
    fig.savefig(FIG / "search.png", dpi=120)
    plt.close(fig)


def replication_fig() -> None:
    reps = S["replication"]
    base = S["pool"]["base_error"]
    rows = []
    for r in reps:
        arm = r["sources"][0]["arm"]
        score = next((s["search_score"] for s in r["sources"] if s["search_score"] is not None), None)
        rows.append((r, arm, score))
    order = ["beam", "gpts", "hybrid", "random", "exhaustive", "random_control"]
    rows.sort(key=lambda t: (order.index(t[1]), -(t[2] if t[2] is not None else -1)))
    fig, ax = plt.subplots(figsize=(8.6, 0.32 * len(rows) + 1.4))
    for i, (r, arm, score) in enumerate(rows):
        yi = len(rows) - 1 - i
        col = GREY if arm in ("random", "random_control") else ACCENT
        if score is not None:
            ax.plot([score, r["fresh_rate"]], [yi, yi], color="#ccc", lw=1.5, zorder=1)
            ax.scatter([score], [yi], s=22, facecolor="white", edgecolor=col, zorder=2)
        ax.plot(r["fresh_wilson"], [yi, yi], color=INK, lw=0.8, zorder=2)
        ax.scatter([r["fresh_rate"]], [yi], s=30, color=col if r["replicates"] else "white", edgecolor=col, zorder=3)
        lab = ", ".join(f"{v.replace('_', ' ')}" for v in r["concepts"].values())
        arms = "/".join(sorted({s["arm"] for s in r["sources"]}))
        ax.text(-0.02, yi, f"{lab}  [{arms}]", ha="right", va="center", fontsize=7.5)
        print("rep", r["key"], arms, score, round(r["fresh_rate"], 3), r["fresh_wilson"], r["replicates"])
    ax.axvline(base, color=DARK, ls="--", lw=0.9)
    ax.set_yticks([])
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Pair error: search score (open) → fresh rate on 20 new pairs (filled = replicates), 95% Wilson")
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "replication.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def probe_fig() -> None:
    P = S["probe"]
    groups = [
        ("Inside replicated\nfailure modes", "inside"),
        ("Outside them\n(pool)", "outside"),
        ("Every pair the\nmodel got wrong", "model_wrong"),
        ("Every pair the\nmodel got right", "model_right"),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    w = 0.36
    for i, (_name, k) in enumerate(groups):
        d = P[k]
        if d["probe_pair_ranking"].get("n", 0) == 0:
            continue
        for j, (key, col, lab) in enumerate(
            (
                ("model_pair_accuracy", GREY, "Model's answer: pair accuracy"),
                ("probe_pair_ranking", ACCENT, "Ep 6 probe: pair ranking"),
            )
        ):
            r = d[key]
            x = i + (j - 0.5) * w
            ax.bar(x, r["rate"], width=w, color=col, label=lab if i == 0 else None)
            ax.plot([x, x], r["ci"], color=INK, lw=1.1)
            ax.text(x, r["rate"] + 0.03, f"{r['k']}/{r['n']}", ha="center", fontsize=7.5)
            print("probe", k, key, r["k"], r["n"], round(r["rate"], 3), [round(c, 3) for c in r["ci"]])
        sh = d["shuffled_probe_pair_ranking"]
        ax.scatter(
            [i + 0.5 * w],
            [sh["rate"]],
            marker="_",
            s=180,
            color=BLUE,
            zorder=4,
            label="Shuffled-label probe" if i == 0 else None,
        )
        print("probe", k, "shuffled", round(sh["rate"], 3))
    ax.axhline(0.5, color=DARK, ls="--", lw=0.8)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g for g, _ in groups], fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Share of pairs (95% interval)")
    ax.legend(frameon=False, fontsize=8, loc="lower left", ncol=3, bbox_to_anchor=(0, -0.42))
    fig.tight_layout()
    fig.savefig(FIG / "probe.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def hero() -> None:
    """The 576 cells as a 24 x 24 field, each square coloured by its pool error rate (6 pairs)."""
    pool = jl("pool_answers.jsonl")
    cells: dict = {}
    for r in pool:
        cells.setdefault(r["cell"], []).append(r["error"])
    keys = sorted(cells)
    err = np.array([np.mean(cells[k]) for k in keys]).reshape(24, 24)
    fig = plt.figure(figsize=(16, 9), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(GROUND)
    fig.patch.set_facecolor(GROUND)
    lo, hi = np.array(matplotlib.colors.to_rgb("#3a332d")), np.array(matplotlib.colors.to_rgb(ACCENT))
    for i in range(24):
        for j in range(24):
            e = err[i, j]
            ax.add_patch(plt.Rectangle((3.6 + j * 0.37, 0.25 + i * 0.37), 0.31, 0.31, color=hi * e + lo * (1 - e)))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9.4)
    ax.axis("off")
    fig.savefig(FIG / "hero.jpg", facecolor=GROUND, pil_kwargs={"quality": 88})
    plt.close(fig)
    img = Image.open(FIG / "hero.jpg")
    w, h = img.size
    img.crop(((w - h * 3 // 2) // 2, 0, (w + h * 3 // 2) // 2, h)).resize((720, 480), Image.Resampling.LANCZOS).save(
        THUMB, quality=88
    )
    print("hero cells", len(keys), "mean error", round(float(err.mean()), 3), "cells all wrong", int((err == 1).sum()))


def explorer_data() -> None:
    """Write the explorer's per-cell digits (errors, strict errors, probe misses; 6 pairs per cell) into the report."""
    import re
    from itertools import product

    from concepts import AXES

    agg = {"|".join(c): [0, 0, 0, 0] for c in product(*AXES.values())}
    for r in jl("pool_answers.jsonl"):
        a = agg[r["cell"]]
        a[0] += 1
        a[1] += r["error"]
        a[2] += r["strict_error"]
        a[3] += 1 - r["probe_rank"]
    assert all(a[0] == 6 for a in agg.values())
    digits = "".join(f"{a[1]}{a[2]}{a[3]}" for a in agg.values())
    page = HERE / "report" / "index.html"
    html = page.read_text()
    html, n = re.subn(r'var D = "[0-9]*";', f'var D = "{digits}";', html)
    assert n == 1
    page.write_text(html)
    tot = [sum(a[i] for a in agg.values()) for i in range(4)]
    print("explorer cells", len(agg), "pairs", tot[0], "errors", tot[1], "strict", tot[2], "probe misses", tot[3])


if __name__ == "__main__":
    task()
    axes_fig()
    search_fig()
    replication_fig()
    probe_fig()
    hero()
    explorer_data()
