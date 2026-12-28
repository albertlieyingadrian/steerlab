"""Draw the note's figures, cover and thumbnail from results/summary.json (written by analysis.py). No model, $0.

    .venv/bin/python experiments/vjepa-patch-sae/make_figures.py

Writes report/figures/:
- shards.png   the full extraction run: 69 shards and the faults we caused in each; every shard with a fault hashes
               equal to a clean re-extraction
- units.png    physics units per block (Episode 5's rule) for the per-patch dictionaries and Episode 5's, BSF-8 and SAE,
               with the per-patch second seed and Episode 5's other block-23 BSF-8 seeds as dots
- recon.png    reconstruction R² on 100 development clips, on every token and on the ball's tokens only
- detect.png   hidden ball (T2) and contact (T3): the best single unit of each dictionary set against pixel-cue models
               and a probe on the raw tokens, test AUROC with 95% intervals
- hero.jpg     the cover (1600 x 900), also og.jpg (1200 x 630) and ../shared/thumbs/vjepa-patch-sae.jpg (720 x 480)
Prints every plotted number.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

HERE = Path(__file__).resolve().parent
R = HERE / "results"
FIG = HERE / "report" / "figures"
THUMB = HERE.parent / "shared" / "thumbs" / "vjepa-patch-sae.jpg"
INK, SOFT, FAINT, RULE = "#1d272a", "#586468", "#8a9497", "#e3e7e8"
ACCENT, LIGHT, GREY, PALE = "#c9561c", "#eeb48f", "#9aa3a6", "#d9dee0"
GROUND = "#f6f3ee"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.labelcolor": SOFT,
        "text.color": INK,
        "axes.edgecolor": FAINT,
        "xtick.color": SOFT,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
BLOCKS = [6, 12, 16, 20, 23]
# Episode 5 block-23 BSF-8 seeds 1 and 2: n_physics in ../vjepa-physics-features/results/w1_main.json (w1_vitl_b23_bsf8_s1/s2)
EP5_B23_BSF8_SEEDS = {"s1": 9, "s2": 10}


def save(fig, name):
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


def fault_sets(full):
    crash, orphan = set(full["crash_shards"]), set(full["orphan_duplicates"])
    killed = {k["shard"] for k in full["kill_detail"]}
    # a kill landed mid-shard if the shard needed another attempt for no other reason (crash, driver-kill orphan)
    mid = {s for s in killed if s in full["touched"] and s not in crash | orphan}
    assert len(mid) == full["kills_landed_mid_shard"], (mid, full["kills_landed_mid_shard"])
    return mid, killed - mid - orphan, crash, orphan


def shard_grid(ax, S, big=False, fs=None):
    full = S["extraction"]["full"]
    split = [p["split"] for p in json.loads((R / "raw" / "acts" / "full" / "plan.json").read_text())["plan"]]
    mid, raced, crash, orphan = fault_sets(full)
    cols, fs = 23, (fs or (17 if big else 7))
    for si in range(full["shards"]):
        r, c = divmod(si, cols)
        face = {"train": PALE, "dev": "#c5ccce", "test": "#b2babd"}[split[si]]
        if si in full["clean_rerun_shards"]:
            face = LIGHT
        ax.add_patch(Rectangle((c, -r), 0.9, 0.9, facecolor=face, edgecolor="white", lw=0.5))
        mark = (
            "×"
            if si in mid
            else "!"
            if si in crash
            else ("2·" if si in orphan & raced else "2" if si in orphan else "")
        )
        if si in raced and si not in orphan:
            mark = "·"
        if mark:
            ax.text(c + 0.45, -r + 0.45, mark, ha="center", va="center", fontsize=fs, color=ACCENT, weight="bold")
    ax.set_xlim(-0.2, cols + 0.1)
    ax.set_ylim(-2.2, 1.05)
    ax.set_aspect("equal")
    ax.axis("off")
    print("shards: kill mid", sorted(mid), "raced", sorted(raced), "crash", sorted(crash), "orphan", sorted(orphan))


def shards_fig(S):
    """The grid only; the legend is in the note's figure caption, so it stays readable at page width."""
    fig, ax = plt.subplots(figsize=(7.6, 1.0))
    shard_grid(ax, S, fs=10)
    save(fig, "shards.png")


def units_fig(S):
    kb, s1 = S["scoring"]["main"]["t1_by_kind"], S["seed1_robustness"]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8))
    x = np.arange(len(BLOCKS))
    for ax, kind, title in (
        (axes[0], "bsf8", "Block-sparse (256 blocks of 8)"),
        (axes[1], "sae", "SAE (2,048 features)"),
    ):
        e5 = [kb[f"ep5_{kind}"]["per_block"][f"ep5_b{b:02d}_{kind}"] for b in BLOCKS]
        n2 = [kb[f"n2_{kind}"]["per_block"][f"n2_b{b:02d}_{kind}"] for b in BLOCKS]
        sd = [s1[kind]["per_block"][str(b)] for b in BLOCKS]
        ax.bar(x - 0.19, e5, 0.36, color=GREY, label=f"Episode 5, total {sum(e5)}")
        ax.bar(x + 0.19, n2, 0.36, color=ACCENT, label=f"every-token, seed 0, total {sum(n2)}")
        ax.scatter(
            x + 0.19,
            sd,
            s=16,
            facecolor="white",
            edgecolor=INK,
            zorder=3,
            label=f"every-token, seed 1, total {sum(sd)}",
        )
        if kind == "bsf8":
            ax.scatter(
                [4 - 0.19] * 2,
                list(EP5_B23_BSF8_SEEDS.values()),
                s=16,
                facecolor="white",
                edgecolor=SOFT,
                zorder=3,
                label="Episode 5, seeds 1 and 2 (layer 23)",
            )
        for xi, a, b in zip(x, e5, n2):
            lift = max(e5 + n2) * 0.03
            ax.text(xi - 0.19, lift, str(a), ha="center", fontsize=6.5, color="white", weight="bold")
            ax.text(xi + 0.19, lift, str(b), ha="center", fontsize=6.5, color="white", weight="bold")
        ax.set_xticks(x, [f"layer {b}" for b in BLOCKS])
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_ylabel("physics features")
        ax.legend(frameon=False, fontsize=6.2, loc="upper left")
        ax.set_ylim(0, max(n2 + e5 + sd) * 1.55)
        print("units", kind, "ep5", e5, sum(e5), "n2", n2, sum(n2), "seed1", sd, sum(sd))
    fig.tight_layout()
    save(fig, "units.png")


def recon_fig(S):
    rc = S["scoring"]["main"]["recon"]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.5), sharey=True)
    for ax, j, title in ((axes[0], 0, "every token"), (axes[1], 1, "the ball's tokens only")):
        for grp, col, lab in (("ep5", GREY, "Episode 5"), ("n2", ACCENT, "every-token")):
            for kind, mk in (("bsf8", "o"), ("sae", "s")):
                ys = [rc[f"{grp}_b{b:02d}_{kind}"][j] for b in BLOCKS]
                name = "block-sparse" if kind == "bsf8" else "SAE"
                ax.plot(
                    BLOCKS,
                    ys,
                    marker=mk,
                    color=col,
                    lw=1.2,
                    ms=4,
                    mfc="white" if kind == "bsf8" else col,
                    label=f"{lab}, {name}",
                )
                print("recon", title, grp, kind, [round(v, 3) for v in ys])
        ax.set_title(f"Reconstruction R² on {title}", fontsize=9, loc="left")
        ax.set_xticks(BLOCKS, [str(b) for b in BLOCKS])
        ax.set_xlabel("layer")
        ax.set_ylim(0.8, 1.0)
        ax.grid(axis="y", color=RULE, lw=0.6)
    axes[0].set_ylabel("R² (100 dev clips)")
    axes[0].legend(frameon=False, fontsize=6.5, loc="lower left")
    fig.tight_layout()
    save(fig, "recon.png")


def detect_fig(S):
    m, tw = S["scoring"]["main"], S["scoring"]["twin"]
    raw_b, raw = max(m["t2_raw_probe"].items(), key=lambda kv: kv[1]["dev"])
    panels = [
        (
            "Hidden ball (T2): ball behind the wall vs empty spot",
            [
                ("every-token, best feature", m["t2_best"]["n2"]["test"], ACCENT),
                ("Episode 5, best feature", m["t2_best"]["ep5"]["test"], GREY),
                ("random-weight twin, best feature", tw["t2_best"]["twin"]["test"], PALE),
                (f"best single pixel cue ({m['t2_cue_single']['cue']})", m["t2_cue_single"]["test"], PALE),
                ("all pixel cues, logistic", m["t2_cue_all"]["test"], GREY),
                (f"probe on raw tokens (layer {raw_b})", raw["test"], INK),
            ],
        ),
        (
            "Contact (T3): the tubelet where the ball bounces",
            [
                ("every-token, best feature", m["t3_best"]["n2"]["test"], ACCENT),
                ("Episode 5, best feature", m["t3_best"]["ep5"]["test"], GREY),
                ("random-weight twin, best feature", tw["t3_best"]["twin"]["test"], PALE),
                ("best single pixel cue (vertical accel.)", m["t3_cue_single"]["test"], PALE),
                ("all pixel cues, ridge", m["t3_cue_all"]["test"], GREY),
            ],
        ),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 2.9))
    for ax, (title, rows) in zip(axes, panels):
        y = np.arange(len(rows))[::-1]
        for yi, (lab, (p, lo, hi), col) in zip(y, rows):
            ax.barh(yi, p - 0.5, left=0.5, color=col, height=0.62, edgecolor=FAINT if col == PALE else col, lw=0.5)
            ax.plot([lo, hi], [yi, yi], color=INK, lw=0.9)
            ax.text(1.01, yi, f"{p:.3f}", va="center", ha="left", fontsize=6.8, color=SOFT, clip_on=False)
            print("detect", title[:12], "|", lab, round(p, 3), round(lo, 3), round(hi, 3))
        ax.set_yticks(y, [r[0] for r in rows], fontsize=7)
        ax.set_xlim(0.5, 1.0)
        ax.set_xlabel("test AUROC (0.5 = coin flip)")
        ax.set_title(title, fontsize=8.5, loc="left")
    fig.tight_layout()
    save(fig, "detect.png")


def cover(S):
    full = S["extraction"]["full"]
    fig = plt.figure(figsize=(16, 9), facecolor=GROUND)
    ax = fig.add_axes([0.05, 0.22, 0.9, 0.55], facecolor=GROUND)
    shard_grid(ax, S, big=True)
    fig.text(0.05, 0.85, "71 GB of V-JEPA 2 patch tokens, extracted while we broke the run", fontsize=32, color=INK)
    fig.text(
        0.05,
        0.06,
        "× worker killed mid-shard    ! worker crashed mid-write    2 two writers after a driver kill\n"
        "· kill arrived just after the shard finished\n"
        f"Every shard a fault reached ({full['clean_rerun_identical']}, orange) hashes equal to a clean re-extraction.",
        fontsize=17,
        color=SOFT,
    )
    fig.savefig(FIG / "hero.png", dpi=100, facecolor=GROUND)
    plt.close(fig)
    im = Image.open(FIG / "hero.png").convert("RGB")
    im.save(FIG / "hero.jpg", quality=88)
    (FIG / "hero.png").unlink()
    w, h = im.size
    for size, path in (((1200, 630), FIG / "og.jpg"), ((720, 480), THUMB)):
        page = Image.new("RGB", size, GROUND)
        k = min(size[0] / w, size[1] / h)
        small = im.resize((round(w * k), round(h * k)), Image.LANCZOS)
        page.paste(small, ((size[0] - small.width) // 2, (size[1] - small.height) // 2))
        page.save(path, quality=88)
    print("cover", im.size)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    S = json.loads((R / "summary.json").read_text())
    shards_fig(S)
    units_fig(S)
    recon_fig(S)
    detect_fig(S)
    cover(S)
