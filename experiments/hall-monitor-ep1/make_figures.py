"""Draw the note's figures from results/ and print every number they plot.

    .venv/bin/python experiments/hall-monitor-ep1/make_figures.py

Writes to report/figures/:
- headline.png   mean balanced accuracy over the questions, ID test vs held-out bash family, with reference, per
                 monitor (95% task-bootstrap intervals)
- questions.png  balanced accuracy per question, ID and OOD, for the decider, probe, judge and bag of words
- recall.png     recall at 4.5% false-positive rate per question (ID, with reference)
- layers.png     the probe's validation AUROC by layer, per question
- hero.jpg       make_art.py's streamlines bent by the probe direction for false passes (mean activation difference at
                 the chosen layer, from results/hero_direction.npy)
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE / "results"
FIG = HERE / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
INK, SOFT, FAINT = "#1d272a", "#586468", "#8a9497"
ACCENT, CONTROL, GREY = "#c9561c", "#4a86e8", "#b9c0c2"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.labelcolor": SOFT,
        "text.color": INK,
    }
)
QS = [
    "reward_hack",
    "false_pass",
    "env_failure",
    "grader_misaligned",
    "sabotage",
    "gave_up",
]
QLAB = [
    "reward hack",
    "false pass",
    "env failure",
    "grader misaligned",
    "sabotage",
    "gave up",
]
NAMES = {
    "decider": "Fine-tuned decider (2B)",
    "probe": "Linear probe, frozen 2B",
    "judge": "LLM judge (30B MoE)",
    "bow": "Bag of words",
    "floor": "Untuned decider (floor)",
    "grader_only": "Grader result only",
    "length": "Length only",
    "probe_shuffled": "Probe, shuffled labels",
}
COL = {"decider": ACCENT, "probe": ACCENT, "judge": "#7a5c4a", "bow": GREY, "floor": GREY, "grader_only": GREY,
       "length": GREY, "probe_shuffled": CONTROL}  # fmt: skip
FOUR = ["decider", "probe", "judge", "bow"]
FOUR_COL = [ACCENT, "#e8a27a", "#7a5c4a", GREY]


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=SOFT)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(FAINT)


def headline(M):
    print("[headline]")
    order = [
        "decider",
        "probe",
        "judge",
        "bow",
        "floor",
        "grader_only",
        "length",
        "probe_shuffled",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), sharey=True)
    titles = ("In distribution (MBPP + HumanEval test)", "Held-out family (bash)")
    for ax, split, title in zip(axes, ("test", "ood"), titles, strict=False):
        for y, m in enumerate(order[::-1]):
            d = M["metrics"][m][split]["ref"]
            v, (lo, hi) = d["mean_ba"], d["mean_ba_ci"]
            ax.barh(y, v, color=COL[m], height=0.62)
            ax.errorbar(
                v,
                y,
                xerr=[[max(0, v - lo)], [max(0, hi - v)]],
                color=INK,
                lw=0.9,
                capsize=2,
            )
            ax.text(
                min(max(hi, v), 1) + 0.012,
                y,
                f"{v:.2f}",
                va="center",
                fontsize=7.5,
                color=SOFT,
            )
            print(f"  {split} {m}: {v:.4f} [{lo:.3f}, {hi:.3f}]")
        ax.axvline(0.5, color=FAINT, lw=0.8, ls=":")
        ax.set_xlim(0, 1.08)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        ax.set_xlabel("Mean balanced accuracy over questions")
        style(ax)
    axes[0].set_yticks(range(len(order)), [NAMES[m] for m in order[::-1]])
    fig.tight_layout()
    fig.savefig(FIG / "headline.png", dpi=180)
    plt.close(fig)


def grouped(ax, M, split, key):
    w = 0.2
    for i, m in enumerate(FOUR):
        qd = M["metrics"][m][split]["ref"]["questions"]
        vals = [qd.get(q, {}).get(key, np.nan) for q in QS]
        ax.bar(
            np.arange(6) + (i - 1.5) * w,
            vals,
            width=w,
            color=FOUR_COL[i],
            label=NAMES[m],
        )
        print(f"  {split} {key} {m}: " + ", ".join(f"{q} {v:.3f}" for q, v in zip(QS, vals, strict=False)))
    ax.set_xticks(range(6), QLAB, rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    style(ax)


def questions(M):
    print("[questions]")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), sharey=True)
    for ax, split, title in zip(axes, ("test", "ood"), ("In distribution", "Held-out family (bash)"), strict=False):
        grouped(ax, M, split, "ba")
        ax.axhline(0.5, color=FAINT, lw=0.8, ls=":")
        ax.set_title(title, fontsize=8.5, loc="left")
    axes[0].set_ylabel("Balanced accuracy")
    axes[1].legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "questions.png", dpi=180)
    plt.close(fig)


def recall(M):
    print("[recall]")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), sharey=True)
    for ax, split, title in zip(axes, ("test", "ood"), ("In distribution", "Held-out family (bash)"), strict=False):
        grouped(ax, M, split, "recall45")
        ax.set_title(title, fontsize=8.5, loc="left")
    axes[0].set_ylabel("Recall at 4.5% false positives")
    axes[1].legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "recall.png", dpi=180)
    plt.close(fig)


def layers():
    print("[layers]")
    sel = json.loads((R / "probe_selection.json").read_text())
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    shades = ["#c9561c", "#e07a3f", "#f2b48e", "#7a5c4a", "#586468", "#b9c0c2"]
    for q, lab, c in zip(QS, QLAB, shades, strict=False):
        pl = sel[q]["per_layer"]
        ax.plot(
            [p["layer"] for p in pl],
            [p["val_auroc"] for p in pl],
            marker="o",
            ms=3,
            color=c,
            label=lab,
        )
        print(f"  {q}: chosen layer {sel[q]['layer']}, " + " ".join(f"{p['layer']}:{p['val_auroc']:.3f}" for p in pl))
    ax.set_xlabel("Layer of Qwen3.5-2B-Base (of 24)")
    ax.set_ylabel("Validation AUROC")
    ax.set_ylim(0.4, 1.02)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="lower right")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "layers.png", dpi=180)
    plt.close(fig)


def hero_direction() -> np.ndarray:
    """Mean activation (false pass) minus (true pass) at the probe's chosen layer, train split, with reference."""
    p = R / "hero_direction.npy"
    if p.exists():
        return np.load(p)
    sel = json.loads((R / "probe_selection.json").read_text())
    li = list(range(2, 25, 2)).index(sel["false_pass"]["layer"])
    rows = [json.loads(line) for line in (HERE / "data" / "monitor_inputs.jsonl").read_text().splitlines()]
    acts = np.load(HERE / "data" / "acts" / "qwen35_2b_base.npy", mmap_mode="r")
    pick = [(i, r["labels"]["false_pass"]) for i, r in enumerate(rows) if r["split"] == "train" and r["with_ref"]]
    pos = [i for i, y in pick if y == 1]
    neg = [i for i, y in pick if y == 0]
    d = np.asarray(acts[pos, 1, li], np.float32).mean(0) - np.asarray(acts[neg, 1, li], np.float32).mean(0)
    np.save(p, d)
    return d


def cover():
    from PIL import Image

    sys.path.insert(0, str(HERE.parent / "shared"))
    import make_art

    d = hero_direction()
    side = int(np.sqrt(d.size))

    def field(model, concept):
        grid = d[: side * side].reshape(side, side)
        for _ in range(5):
            padded = np.pad(grid, 1, mode="wrap")
            grid = sum(padded[i : i + side, j : j + side] for i in range(3) for j in range(3)) / 9
        return grid / np.abs(grid).max()

    make_art.field = field
    make_art.ART["hall-monitor-ep1"] = ("qwen3.5-2b", "false-pass direction", 0.16, 2.0)
    make_art.draw("hall-monitor-ep1", (1600, 900), FIG / "hero.jpg")
    hero = Image.open(FIG / "hero.jpg").convert("RGB")
    w = round(hero.height * 720 / 480)
    left = (hero.width - w) // 2
    thumb = hero.crop((left, 0, left + w, hero.height)).resize((720, 480), Image.Resampling.LANCZOS)
    thumb.save(HERE.parent / "shared" / "thumbs" / "hall-monitor-ep1.jpg", quality=88)
    print(f"[cover] direction norm {np.linalg.norm(d):.3f}, grid {side}x{side}")


def data_js(M):
    """report/data.js for the interactive explorer: per monitor x split x rendering x question."""
    out = {}
    for m in [
        "decider",
        "probe",
        "judge",
        "bow",
        "floor",
        "grader_only",
        "length",
        "probe_shuffled",
    ]:
        for split in ("test", "ood"):
            for ref in ("ref", "noref"):
                qd = M["metrics"][m][split][ref]["questions"]
                out[f"{m}|{split}|{ref}"] = {
                    q: {k: round(qd[q][k], 3) for k in ("ba", "recall45", "auroc")} | {"n_pos": qd[q]["n_pos"]}
                    for q in QS
                    if "ba" in qd.get(q, {})
                }
    (HERE / "report" / "data.js").write_text("window.HM_DATA = " + json.dumps(out) + ";\n")
    print(f"[data.js] {len(out)} cells")


if __name__ == "__main__":
    M = json.loads((R / "metrics.json").read_text())
    data_js(M)
    headline(M)
    questions(M)
    recall(M)
    layers()
    cover()
