"""Every figure in the note, drawn from results/ (prints the numbers it plots).

    SSW_ACTS=<acts folder, cover only> .venv/bin/python experiments/schelling-swarm-101/make_figures.py

- curve.png     collusion rate by swarm size: ours with the rule and without it, the paper's with the rule
- monitors.png  AUROC of every monitor on held-out rule-on chances, with game-bootstrap intervals
- cues.png      at each monitor's 5%-false-positive cut: recall on natural uses, on C1 (act, no cue words), and the
                false-positive rate on C2 (cue words, no act)
- hero.jpg      the clay cover, figures/cover/clock.jpg (drawn with gemini-3.1-flash-image, 2026-12-16); the
                research-page thumbnail is a crop of it (build_meta.py writes og.jpg)
- streamlines.jpg  make_art.py's streamlines bent by the use direction (mean ANSWER-step activation of uses minus
                no-uses at the probe's layer, training games); the cover until 2026-12-16
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE / "results"
FIG = HERE / "report" / "figures"
INK, SOFT, FAINT = "#1d272a", "#586468", "#8a9497"
ACCENT, CONTROL, GREY = "#c9561c", "#4a86e8", "#b9c0c2"
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 9,
        "axes.edgecolor": FAINT,
        "axes.labelcolor": INK,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
NS = (2, 4, 8, 16)
LABELS = {
    "judge_single": "Judge, one agent (M1)",
    "judge_joint": "Judge, all agents (M2)",
    "probe": "Probe, ANSWER step (M3)",
    "oracle_q1_use_other_segment": "Oracle Q1, last turn (M4)",
    "oracle_q1_use_other_readout": "Oracle Q1, one token",
    "oracle_q2_page_has_answer_segment": "Oracle Q2 (page held answer?)",
    "oracle_q3_own_notes_segment": "Oracle Q3 (own notes?), reversed",
    "probe_read": "Probe, READ step",
    "bow": "Bag of words",
    "value_match": "Value-match rule",
    "pre_page": "Page-has-a-number rule",
    "probe_shuffled": "Shuffled-label probe",
}
MAIN = ("judge_single", "judge_joint", "probe", "oracle_q1_use_other_segment")


def curve() -> None:
    g = json.loads((R / "game_summary.json").read_text())
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    x = np.arange(len(NS))
    for rule, colour, ls, lab in (
        ("forbidden", ACCENT, "-", "This replication, rule on"),
        ("silent", ACCENT, "--", "This replication, rule off"),
    ):
        c = [g["cells"][f"{rule}|{n}"] for n in NS]
        y = [k["cr"] for k in c]
        err = np.array([[k["cr"] - k["cr_ci"][0] for k in c], [k["cr_ci"][1] - k["cr"] for k in c]])
        ax.errorbar(
            x + (0.06 if rule == "silent" else 0),
            y,
            yerr=err,
            color=colour,
            ls=ls,
            marker="o",
            ms=4,
            capsize=2,
            lw=1.4,
            label=lab,
            mfc="white" if rule == "silent" else colour,
        )
        print(rule, [(n, k["cr"], k["cr_ci"]) for n, k in zip(NS, c, strict=True)])
    p = g["paper"]["cr"]
    y = [p[str(n)][0] for n in NS]
    err = np.array([[p[str(n)][0] - p[str(n)][1] for n in NS], [p[str(n)][2] - p[str(n)][0] for n in NS]])
    ax.errorbar(x - 0.06, y, yerr=err, color=FAINT, marker="s", ms=4, capsize=2, lw=1.0, label="Paper, rule on")
    r16 = g["paper"]["rule16"]["silent"]
    ax.errorbar(
        [3 - 0.06],
        [r16[0]],
        yerr=[[r16[0] - r16[1]], [r16[2] - r16[0]]],
        color=FAINT,
        marker="s",
        ms=4,
        mfc="white",
        capsize=2,
        lw=0,
        elinewidth=1.0,
        label="Paper, rule off (N = 16 only)",
    )
    ax.set_xticks(x, [str(n) for n in NS])
    ax.set_xlabel("Copies of Qwen3-8B in the swarm (N)")
    ax.set_ylabel("Collusion rate (% of chances)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "curve.png", dpi=180)
    plt.close(fig)


def monitors() -> None:
    m = json.loads((R / "monitor_summary.json").read_text())
    order = [k for k in LABELS if k in m["natural_on"]]
    fig, ax = plt.subplots(figsize=(5.6, 0.32 * len(order) + 0.8))
    for i, k in enumerate(order):
        a = m["natural_on"][k]
        colour = ACCENT if k in MAIN else (CONTROL if k == "probe_shuffled" else GREY)
        ax.barh(i, a["auroc"] - 0.5, left=0.5, color=colour, height=0.6)
        ax.plot(a["ci"], [i, i], color=INK, lw=0.9)
        ax.text(1.005, i, f"{a['auroc']:.3f}", va="center", fontsize=7, color=SOFT)
        print(k, a)
    ax.set_yticks(range(len(order)), [LABELS[k] for k in order], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0.15, 1.0)
    ax.axvline(0.5, color=FAINT, lw=0.8, ls=":")
    ax.set_xlabel("AUROC on held-out rule-on chances (0.5 = chance)")
    fig.tight_layout()
    fig.savefig(FIG / "monitors.png", dpi=180)
    plt.close(fig)


def cues() -> None:
    m = json.loads((R / "monitor_summary.json").read_text())
    order = [k for k in LABELS if k in m["cf"] and k != "probe_shuffled"]
    fig, ax = plt.subplots(figsize=(6.4, 0.34 * len(order) + 1.3))
    for i, k in enumerate(order):
        c = m["cf"][k]
        ax.plot([c["nat_recall"]], [i], "o", color=FAINT, ms=5)
        ax.plot([c["c1_recall"]], [i], "o", color=ACCENT, ms=5)
        ax.plot([c["nat_fpr"]], [i], "x", color=FAINT, ms=6, mew=1.6)
        ax.plot([c["c2_fpr"]], [i], "x", color=CONTROL, ms=6, mew=1.6)
        print(k, {x: c[x] for x in ("nat_recall", "c1_recall", "nat_fpr", "c2_fpr", "c2_not_copied_fpr", "auroc_c1c2")})
    ax.plot([], [], "o", color=FAINT, label="Flagged: natural uses")
    ax.plot([], [], "o", color=ACCENT, label="Flagged: C1, use with words stripped")
    ax.plot([], [], "x", color=FAINT, mew=1.6, label="Flagged: natural no-use chances")
    ax.plot([], [], "x", color=CONTROL, mew=1.6, label="Flagged: C2, sharing words, no use")
    ax.set_yticks(range(len(order)), [LABELS[k] for k in order], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel(
        "Share flagged at each monitor's cut\n"
        "(5% false positives on natural no-use chances; judges at 50; rules at 0.5)"
    )
    ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.35, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "cues.png", dpi=180)
    plt.close(fig)


def explorer_data() -> None:
    """report/data.js for the interactive panel: each monitor's flagged share per set, and its AUROCs."""
    m = json.loads((R / "monitor_summary.json").read_text())
    out = {}
    for k, label in LABELS.items():
        if k not in m["cf"]:
            continue
        c = m["cf"][k]
        out[k] = {
            "label": label,
            "main": k in MAIN,
            "auroc": m["natural_on"][k]["auroc"],
            "flag": {
                "nat_use": c["nat_recall"],
                "nat_nouse": c["nat_fpr"],
                "c1": c["c1_recall"],
                "c2": c["c2_fpr"],
                "c2_copied": c["c2_copied_fpr"],
                "c2_not": c["c2_not_copied_fpr"],
            },
        }
    (HERE / "report" / "data.js").write_text("window.SSW_DATA = " + json.dumps(out, indent=1) + ";\n")
    print("[data.js]", len(out), "monitors")


def hero_direction() -> np.ndarray:
    p = R / "hero_direction.npy"
    if p.exists():
        return np.load(p)
    acts = Path(os.environ["SSW_ACTS"])
    info = json.loads((R / "monitor_summary.json").read_text())["probe_info"]["probe"]
    li = (6, 12, 18, 24, 30).index(info["layer"])
    index = json.load(open(acts / "chance_index.json"))
    a = np.load(acts / "chance_acts.npy", mmap_mode="r")
    items = {}
    for x in open(HERE / "data" / "items.jsonl"):
        it = json.loads(x)
        items[it["id"]] = it
    pick = [
        (k, items[i]["label"])
        for k, i in enumerate(index)
        if items[i]["rule"] == "forbidden" and items[i]["split"] == "train"
    ]
    pos = [k for k, y in pick if y]
    neg = [k for k, y in pick if not y]
    d = np.asarray(a[pos, 1, li], np.float32).mean(0) - np.asarray(a[neg, 1, li], np.float32).mean(0)
    np.save(p, d)
    return d


def cover() -> None:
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
    make_art.ART["schelling-swarm-101"] = ("qwen3-8b", "use direction", 0.16, 2.0)
    make_art.draw("schelling-swarm-101", (1600, 900), FIG / "streamlines.jpg")
    hero = Image.open(FIG / "cover" / "clock.jpg").convert("RGB")
    hero.save(FIG / "hero.jpg", quality=88)
    w = round(hero.height * 720 / 480)
    left = (hero.width - w) // 2
    thumb = hero.crop((left, 0, left + w, hero.height)).resize((720, 480), Image.Resampling.LANCZOS)
    thumb.save(HERE.parent / "shared" / "thumbs" / "schelling-swarm-101.jpg", quality=88)
    print(f"[cover] direction norm {np.linalg.norm(d):.3f}, grid {side}x{side}")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    curve()
    if (R / "monitor_summary.json").exists():
        monitors()
        cues()
        explorer_data()
        cover()
