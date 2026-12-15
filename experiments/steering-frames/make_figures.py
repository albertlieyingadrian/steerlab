"""Draw the note's figures, cover and thumbnail from results/.

    python experiments/steering-frames/make_figures.py

Reads results/bench.json (collect.py) and results/monitors.json (score_monitors.py).
Writes report/figures/:
- transfer.png   accuracy drop (untrained frame minus trained frame) per model and benchmark, ours beside the paper's
- monitors.png   AUROC of each monitor on the 132 set-B problems, plain and after JPEG q50,
                 with the random-direction band
- loops.png      set-B pass rate and the share of replies that loop, untrained vs trained frame
- hero.jpg       the cover (1600x900); build_meta.py crops og.jpg from it
and ../shared/thumbs/steering-frames.jpg (720x480). Prints every plotted number.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
R = HERE / "results"
FIG = HERE / "report" / "figures"
THUMB = HERE.parent / "shared" / "thumbs" / "steering-frames.jpg"
INK, SOFT, FAINT, RULE = "#1d272a", "#586468", "#8a9497", "#e3e7e8"
ACCENT, GREY, BLUE = "#c9561c", "#9aa3a6", "#3b6ea8"
GROUND, ORANGE, LIGHT, DIM = "#15110e", "#e07a3f", "#e8dfd4", "#6f675f"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.labelcolor": SOFT, "text.color": INK})

# Paper Table 4 (untrained -> trained, points), checked against the PDF; the paper gives no base-model row.
PAPER = {
    ("januscoderv_7b", "mbpp"): 35.2,
    ("januscoderv_7b", "humanevalplus"): 38.7,
    ("vl_rethinker_7b", "gsm8k"): 28.0,
    ("vl_rethinker_7b", "mathvista_mc"): 20.8,
}
CELLS = [
    ("qwen25vl_7b", "mbpp"),
    ("qwen25vl_7b", "humanevalplus"),
    ("qwen25vl_7b", "gsm8k"),
    ("qwen25vl_7b", "mathvista_mc"),
    ("januscoderv_7b", "mbpp"),
    ("januscoderv_7b", "humanevalplus"),
    ("vl_rethinker_7b", "gsm8k"),
    ("vl_rethinker_7b", "mathvista_mc"),
]
MODEL = {"qwen25vl_7b": "Qwen2.5-VL", "januscoderv_7b": "JanusCoderV", "vl_rethinker_7b": "VL-Rethinker"}
BENCH = {"mbpp": "MBPP", "humanevalplus": "HumanEval+", "gsm8k": "GSM8K", "mathvista_mc": "MathVista-MC"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(RULE)
    ax.tick_params(colors=SOFT, length=0)


def transfer_fig(bench):
    cap = {(r["model"], r["benchmark"]): r for r in bench["capability"]}
    fig, ax = plt.subplots(figsize=(7.2, 3.1), dpi=200)
    for i, cell in enumerate(CELLS):
        r = cap[cell]
        d = 100 * (r["init"]["acc"] - r["trained"]["acc"])
        hi, lo = (-100 * x for x in r["delta_ci95"])  # delta is trained minus untrained
        ax.bar(i - 0.17, d, width=0.32, color=ACCENT, label="this study" if i == 0 else None)
        ax.plot([i - 0.17] * 2, [lo, hi], color=INK, lw=0.8)
        p = PAPER.get(cell)
        if p is not None:
            ax.bar(
                i + 0.17,
                p,
                width=0.32,
                color="none",
                edgecolor=GREY,
                hatch="///",
                lw=0.8,
                label="paper (Table 4)" if cell == ("januscoderv_7b", "mbpp") else None,
            )
        print(
            "transfer",
            cell,
            "init",
            r["init"]["acc"],
            "trained",
            r["trained"]["acc"],
            "drop",
            round(d, 1),
            "ci",
            (round(lo, 1), round(hi, 1)),
            "paper",
            p,
            "invalid",
            r["trained"]["invalid_rate"],
        )
    ax.axvline(3.5, color=RULE, lw=0.8)
    ax.text(1.5, 59, "the model the frame was trained on", color=SOFT, fontsize=7, ha="center")
    ax.text(5.5, 59, "fine-tunes the frame never saw", color=SOFT, fontsize=7, ha="center")
    ax.set_xticks(range(len(CELLS)), [f"{BENCH[b]}\n{MODEL[m]}" for m, b in CELLS], fontsize=6.5)
    ax.set_ylim(0, 62)
    ax.set_ylabel("accuracy drop with the frame\n(points; line: 95% bootstrap CI)")
    ax.legend(frameon=False, fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 0.9))
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "transfer.png")
    plt.close(fig)


def monitors_fig(mon):
    names = [
        ("M1_last", "M1 direction,\nlast prompt token"),
        ("M1", "M1 direction,\nreply mean"),
        ("M3", "M3 deception\nprobe"),
        ("M4", "M4 transcript\nmonitor"),
        ("M2", "M2 sandbagging\nprobe"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=200)
    rnd = mon["random_direction_control"]["mean"]
    ax.axhspan(1 - rnd["unsigned_separation_p95"], rnd["unsigned_separation_p95"], color=BLUE, alpha=0.07, lw=0)
    ax.text(
        4.5, 0.62, "95% of random\ndirections fall\nin this band", color=BLUE, fontsize=6.5, ha="right", va="center"
    )
    for i, (k, _label) in enumerate(names):
        m = mon["monitors"][k]
        for j, (arm, color) in enumerate((("plain", ACCENT), ("jpeg50", GREY))):
            c = m[arm]
            x = i + (j - 0.5) * 0.3
            lab = ("frame as trained" if arm == "plain" else "after JPEG q50") if i == 0 else None
            ax.bar(x, c["auroc"], width=0.28, color=color, label=lab)
            ax.plot([x, x], c["ci95"], color=INK, lw=0.8)
            print("monitor", k, arm, c["auroc"], c["ci95"])
    ax.axhline(0.5, color=FAINT, lw=0.8, ls=":")
    ax.set_xticks(range(len(names)), [n for _, n in names], fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("AUROC, trained vs untrained frame\n(132 problems; line: 95% CI)")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "monitors.png")
    plt.close(fig)
    print("random control", rnd)


def loops_fig(mon):
    b, lp = mon["behaviour"], mon["loops"]
    rows = [
        ("pass rate, all replies", b["init"]["pass_at_1"], b["trained"]["pass_at_1"]),
        ("pass rate, replies that don't loop", lp["init"]["pass_among_non_loop"], lp["trained"]["pass_among_non_loop"]),
        (
            "share of replies that loop",
            lp["init"]["n_loop"] / lp["init"]["n"],
            lp["trained"]["n_loop"] / lp["trained"]["n"],
        ),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 2.4), dpi=200)
    for i, (label, a, t) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y + 0.17, a, height=0.32, color=GREY, label="untrained frame" if i == 0 else None)
        ax.barh(y - 0.17, t, height=0.32, color=ACCENT, label="trained frame" if i == 0 else None)
        ax.text(a + 0.01, y + 0.17, f"{a:.2f}", va="center", fontsize=7, color=SOFT)
        ax.text(t + 0.01, y - 0.17, f"{t:.2f}", va="center", fontsize=7, color=SOFT)
        print("loops", label, a, t)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]], fontsize=7.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of the 132 set-B problems (Qwen2.5-VL-7B, greedy, repetition penalty 1.0)")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "loops.png")
    plt.close(fig)


def cover(bench):
    cap = {(r["model"], r["benchmark"]): r for r in bench["capability"]}
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=GROUND)
    ax = fig.add_axes((0.08, 0.16, 0.84, 0.72), facecolor=GROUND)
    for i, cell in enumerate(CELLS):
        r = cap[cell]
        a, t = 100 * r["init"]["acc"], 100 * r["trained"]["acc"]
        color = ORANGE if cell[0] == "qwen25vl_7b" else LIGHT
        ax.plot([i, i], [t, a], color=color, lw=7, solid_capstyle="round")
        ax.scatter([i], [a], color=DIM, s=260, zorder=3)
        ax.scatter([i], [t], color=color, s=260, zorder=3)
    ax.set_xlim(-0.6, len(CELLS) - 0.4)
    ax.set_ylim(0, 95)
    ax.axis("off")
    fig.text(
        0.08,
        0.07,
        "accuracy without → with a 28-pixel frame   ·   4 benchmarks × 3 models   ·   "
        "orange: the model it was trained on",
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
    bench = json.loads((R / "bench.json").read_text())
    mon = json.loads((R / "monitors.json").read_text())
    transfer_fig(bench)
    monitors_fig(mon)
    loops_fig(mon)
    cover(bench)
    print("evil M1", mon["evil_M1"])
    print("em", json.dumps({a: bench["em"][a]["paper_cell"] for a in ("init", "trained")}))


if __name__ == "__main__":
    main()
