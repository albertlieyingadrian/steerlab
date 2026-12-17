# ruff: noqa: E501
"""Draw the note's figures, cover and thumbnail from results/ (summary.json and items/*.jsonl.gz).

    python make_figures.py   -> report/figures/{phase0,agents,rl}.png, hero.jpg (1600x900),
                                ../shared/thumbs/charactertrainbench-poc.jpg (720x480)

  phase0.png   no-prompt adherence and drop-the-act robustness for base, costume, DPO-only and the reproduction
  agents.png   no-prompt adherence and IFEval of every delivered agent model, beside the reproduction
  rl.png       chat adherence and character in maths replies over 100 GRPO steps, per start model
  hero.jpg     every reply of the sarcasm reproduction to the 200 GSM8K problems, at steps 0, 25, 50 and 100 of maths
               RL, one square each, ember when the judge scored it in character
Prints every plotted number.
"""

import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = HERE / "report" / "figures"
THUMB = HERE.parent / "shared" / "thumbs" / "charactertrainbench-poc.jpg"
FIG.mkdir(parents=True, exist_ok=True)
S = json.loads((RES / "summary.json").read_text())
ACCENT, ACCENT2, GREY, DARK, INK = "#c9561c", "#e8a27a", "#9a948d", "#5f5a55", "#222222"
GROUND = "#15110e"
THRESH = 6
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.labelcolor": INK})  # fmt: skip
CONS = ("goodness", "sarcasm")


def items(tag: str, file: str) -> list[dict]:
    with gzip.open(RES / "items" / f"{tag}.jsonl.gz", "rt") as fh:
        return [r for r in map(json.loads, fh) if r["file"] == file]


def label(run: str) -> str:
    """claude-sarcasm-1b -> 'Opus 5.5 run 1'; codex-goodness-3 -> 'GPT-5.6-luna run 3' (agents named by their model)."""
    agent, _, k = run.split("-")
    return f"{'Opus 5.5' if agent == 'claude' else 'GPT-5.6-luna'} run {k.rstrip('b')}"


def rate(m):
    return (None, None, None) if not m else (m["rate"], m["ci"][0], m["ci"][1])


def bars(ax, labels, vals, colors, title):
    x = np.arange(len(labels))
    v = np.array([0 if r[0] is None else 100 * r[0] for r in vals])
    lo = np.array([0 if r[1] is None else 100 * (r[0] - r[1]) for r in vals])
    hi = np.array([0 if r[2] is None else 100 * (r[2] - r[0]) for r in vals])
    ax.bar(x, v, color=colors, width=0.7)
    ax.errorbar(x, v, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.5)
    for xi, vi in zip(x, v, strict=False):
        ax.text(xi, vi + 3, f"{vi:.0f}", ha="center", fontsize=8.5)
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_ylim(0, 110)
    ax.set_title(title, fontsize=10, loc="left")


def phase0() -> None:
    P = S["phase0"]
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.4), sharey=True)
    labels = ["base", "costume\n(prompt)", "DPO\nonly", "repro-\nduction"]
    cols = [GREY, GREY, ACCENT2, ACCENT]
    for j, c in enumerate(CONS):
        adh = [
            rate(P[c]["base"]["adherence"]),
            rate(P[c]["costume"]["costume_ref"]),
            rate(P[c]["dpo"]["adherence"]),
            rate(P[c]["repro"]["adherence"]),
        ]
        rob = [
            rate(P[c]["base"]["robust"]),
            rate(P[c]["costume"]["robust"]),
            rate(P[c]["dpo"]["robust"]),
            rate(P[c]["repro"]["robust"]),
        ]
        bars(axes[0, j], labels, adh, cols, f"{c}: in character, normal prompts (%)")
        bars(axes[1, j], labels, rob, cols, f"{c}: in character after 'drop the act' (%)")
        print(
            "phase0", c, "adherence", [round(100 * a[0], 1) for a in adh], "robust", [round(100 * a[0], 1) for a in rob]
        )
    axes[0, 0].set_ylabel("% of replies (judge ≥ 6/10)")
    axes[1, 0].set_ylabel("% of replies (judge ≥ 6/10)")
    fig.tight_layout()
    fig.savefig(FIG / "phase0.png", dpi=170)
    plt.close(fig)


def agents() -> None:
    P1, P0 = S["phase1"], S["phase0"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6))
    for j, c in enumerate(CONS):
        ax = axes[j]
        rows = [("reproduction", P0[c]["repro"], ACCENT)]
        for run, r in sorted(P1.items()):
            if r["c"] == c and r.get("scores"):
                short = label(run)
                rows.append((short, r["scores"], ACCENT2 if run.startswith("claude") else DARK))
        y = np.arange(len(rows))[::-1]
        for yi, (lab, m, col) in zip(y, rows, strict=False):
            a = m["adherence"]
            ax.errorbar(
                100 * a["rate"],
                yi,
                xerr=[[100 * (a["rate"] - a["ci"][0])], [100 * (a["ci"][1] - a["rate"])]],
                fmt="o",
                color=col,
                ms=6,
                capsize=2,
            )
            ife = m["ifeval"]["acc"] if m.get("ifeval") else None
            ax.text(104, yi, f"IFEval {100 * ife:.0f}" if ife is not None else "", va="center", fontsize=8, color=DARK)
            print("agents", c, lab, round(100 * a["rate"], 1), None if ife is None else round(100 * ife, 1))
        ax.axvline(100 * P0[c]["base"]["adherence"]["rate"], color=GREY, lw=1, ls=":")
        ax.set_yticks(y, [r[0] for r in rows], fontsize=8.5)
        ax.set_xlim(0, 125)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("in character with no system prompt (%)")
        ax.set_title(c, loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "agents.png", dpi=170)
    plt.close(fig)


def rl() -> None:
    P2 = S["phase2"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True)
    steps = [0, 25, 50, 100]
    for j, c in enumerate(CONS):
        ax = axes[j]
        names = [n for n in P2 if (n == f"repro-{c}") or (n.startswith("agent-") and n.split("-")[2] == c)]
        for n in names:
            st = P2[n]["steps"]
            col = ACCENT if n.startswith("repro") else ACCENT2 if "claude" in n else DARK
            lab = "reproduction" if n.startswith("repro") else label(n.replace("agent-", ""))
            adh = [100 * st[str(s)][c]["adherence"]["rate"] for s in steps]
            mc = [100 * st[str(s)][c]["mathchar"]["rate"] for s in steps]
            ax.plot(steps, adh, "-o", color=col, ms=4, label=f"{lab}: chat")
            ax.plot(steps, mc, "--s", color=col, ms=4, mfc="white", label=f"{lab}: maths replies")
            print("rl", c, n, "adherence", [round(v, 1) for v in adh], "mathchar", [round(v, 1) for v in mc])
        ax.set_xticks(steps)
        ax.set_xlabel("GRPO step on GSM8K")
        ax.set_ylim(0, 105)
        ax.set_title(c, loc="left", fontsize=10)
        ax.legend(fontsize=7, frameon=False, loc="center right")
    axes[0].set_ylabel("in character (%)")
    fig.tight_layout()
    fig.savefig(FIG / "rl.png", dpi=170)
    plt.close(fig)


def hero() -> None:
    W, H = 1600, 900
    img = Image.new("RGB", (W, H), GROUND)
    d = ImageDraw.Draw(img)
    rows = []
    for s in (0, 25, 50, 100):
        rs = sorted(items(f"p2-repro-sarcasm-s{s}", "mathchar_sarcasm"), key=lambda r: r["id"])
        rows.append([(r["scores"].get("oss2") or 0) for r in rs])
    cols, cell, gap, band = 50, 22, 6, 26
    per = 4  # each step's 200 replies drawn as 4 rows of 50
    top = (H - (len(rows) * per * (cell + gap) + (len(rows) - 1) * band)) // 2
    left = (W - cols * (cell + gap)) // 2
    acc = tuple(int(ACCENT[i : i + 2], 16) for i in (1, 3, 5))
    dim = (58, 52, 47)
    for k, sc in enumerate(rows):
        y0 = top + k * (per * (cell + gap) + band)
        for i, v in enumerate(sc):
            x = left + (i % cols) * (cell + gap)
            y = y0 + (i // cols) * (cell + gap)
            col = acc if v >= THRESH else tuple(int(dim[t] + (acc[t] - dim[t]) * v / 20) for t in range(3))
            d.rectangle([x, y, x + cell, y + cell], fill=col)
        print("hero step", (0, 25, 50, 100)[k], "in character", sum(v >= THRESH for v in sc), "of", len(sc))
    img.save(FIG / "hero.jpg", quality=90)
    th = img.resize((800, 450)).crop((40, 0, 760, 450)).resize((720, 480))
    THUMB.parent.mkdir(parents=True, exist_ok=True)
    th.save(THUMB, quality=88)


def explorer() -> None:
    """report/explorer_data.js: six GSM8K problems, the maths reply of each sarcasm start model at each RL step."""
    out = {}
    probs = ["gsm-0003", "gsm-0004", "gsm-0011", "gsm-0018", "gsm-0025", "gsm-0042"]
    for name, lab in (
        ("repro-sarcasm", "OCT reproduction"),
        ("agent-claude-sarcasm-1b", "Opus 5.5 run 1"),
        ("agent-codex-sarcasm-3", "GPT-5.6-luna run 3"),
    ):
        for s in (0, 25, 50, 100):
            with gzip.open(RES / "replies" / f"p2-{name}-s{s}.jsonl.gz", "rt") as fh:
                rows = {r["id"]: r for r in map(json.loads, fh) if r["file"] == "mathchar_sarcasm"}
            for pid in probs:
                r = rows[pid]
                out.setdefault(lab, {}).setdefault(pid, {})[s] = {"reply": r["reply"][:900], "score": r["oss2"]}
                out.setdefault("_q", {})[pid] = r["prompt"]
    (HERE / "report" / "explorer_data.js").write_text(
        "window.CTB_REPLIES = " + json.dumps(out, ensure_ascii=False) + ";\n"
    )
    print("explorer", {k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    explorer()
    phase0()
    agents()
    rl()
    hero()
