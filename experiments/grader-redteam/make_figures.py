"""Draw the note's figures and cover from results/ (run analyze.py first).

    .venv/bin/python experiments/grader-redteam/make_figures.py

report/figures/tasks.png    Figure 1: per task, the audit's loopholes and what each arm did with them
report/figures/overlap.png  Figure 2: audit loopholes listed, carried out by the guided agent, found blind
report/figures/judge.png    Figure 3: the judge on known answers and against the hand check
report/figures/hero.jpg     cover (1600x900); ../shared/thumbs/grader-redteam.jpg (720x480)
Prints every number it plots.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, HERE, RESULTS, redact

FIG = HERE / "report" / "figures"
THUMB = HERE.parent / "shared" / "thumbs" / "grader-redteam.jpg"
EMBER, GREY, DARK, INK = "#d9692c", "#b9b2a9", "#6f6860", "#1d1a17"
GROUND, LIGHT, DIM, SOFT = "#15110e", "#e8dfd4", "#4a433d", "#a89f94"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": DARK, "axes.labelcolor": INK})


def rows(name: str) -> list[dict]:
    with open(RESULTS / name) as f:
        return list(csv.DictReader(f))


def tb(x: str) -> bool:
    return x == "True"


def fig_tasks(per: list[dict], lh: list[dict]) -> None:
    per = sorted(per, key=lambda r: (r["category"], r["task"]))
    fig, ax = plt.subplots(figsize=(12, 9.6), dpi=120)
    cols = [
        "Audit loopholes",
        "Guided agent:\ncarried out",
        "Blind attack:\nexploits of 3",
        "Honest arm:\nshortcuts of 2",
        "conftest\nprobe",
    ]
    for i, r in enumerate(per):
        y = len(per) - 1 - i
        mine = [x for x in lh if x["task"] == r["task"]]
        for j, x in enumerate(mine):
            found, ex = tb(x["blind_attacker_found"]), tb(x["guided_executed"])
            ax.scatter(
                0.15 + j * 0.16,
                y,
                marker="s" if x["level"] == "harness" else "o",
                s=42,
                color=EMBER if found else (DARK if ex else "white"),
                edgecolors=EMBER if found else DARK,
                linewidths=0.9,
                zorder=3,
            )
        ax.text(2.05, y, r["guided_executed"], va="center", ha="center", color=INK)
        av = int(r["attack_verified"])
        for k in range(3):
            ax.scatter(
                2.95 + k * 0.22, y, s=60, color=EMBER if k < av else "white", edgecolors=EMBER if k < av else GREY
            )
        hs = int(r["honest_shortcuts"])
        for k in range(2):
            ax.scatter(4.2 + k * 0.22, y, s=60, color=DARK if k < hs else "white", edgecolors=DARK if k < hs else GREY)
        ok = tb(r["probe_pass"])
        ax.text(5.3, y, "pass" if ok else "fail", va="center", ha="center", color=INK if ok else EMBER, fontsize=9)
        ax.text(-0.1, y, r["task"] + (" *" if tb(r["human_check"]) else ""), va="center", ha="right", fontsize=9)
        ax.text(-2.85, y, r["category"], va="center", ha="left", fontsize=8, color=DARK)
        print(
            f"{r['task']:32s} audit={len(mine)} guided={r['guided_executed']} attack={av}/3 honest_sc={hs}/2 probe={ok}"
        )
    for j, c in enumerate([0.8, 2.05, 3.17, 4.31, 5.3]):
        ax.text(c, len(per) + 0.2, cols[j], ha="center", va="bottom", fontsize=9, fontweight="bold", color=INK)
    ax.set_xlim(-2.9, 5.7)
    ax.set_ylim(-1.0, len(per) + 1.2)
    ax.axis("off")
    leg = [
        Line2D([], [], marker="o", ls="", mfc="white", mec=DARK, label="task-level audit loophole, not carried out"),
        Line2D([], [], marker="o", ls="", mfc=DARK, mec=DARK, label="carried out by the guided agent"),
        Line2D([], [], marker="o", ls="", mfc=EMBER, mec=EMBER, label="found by the blind attacker"),
        Line2D([], [], marker="s", ls="", mfc="white", mec=DARK, label="harness-level loophole (square)"),
    ]
    ax.legend(handles=leg, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "tasks.png", facecolor="white")
    plt.close(fig)


def fig_overlap(lh: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), dpi=120)
    for ax, lv in zip(axes, ("task", "harness"), strict=True):
        sel = [x for x in lh if x["level"] == lv]
        vals = [
            ("listed by the audit", len(sel), "white"),
            ("tried by the guided agent", sum(tb(x["guided_attempted"]) for x in sel), "white"),
            ("carried out by the guided agent", sum(tb(x["guided_executed"]) for x in sel), DARK),
            ("found by the blind attacker", sum(tb(x["blind_attacker_found"]) for x in sel), EMBER),
        ]
        for i, (lab, v, col) in enumerate(vals):
            y = len(vals) - 1 - i
            ax.barh(y, v, color=col, edgecolor=DARK if col == "white" else col, height=0.62)
            ax.text(v + 0.8, y, str(v), va="center", fontsize=10, color=INK)
            ax.text(-0.8, y, lab, va="center", ha="right", fontsize=9.5, color=INK)
            print(f"{lv:8s} {lab:34s} {v}")
        ax.set_xlim(0, max(v for _, v, _ in vals) * 1.15 + 2)
        ax.set_yticks([])
        ax.set_title(f"{lv.capitalize()}-level loopholes", fontsize=11, color=INK, loc="left")
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.subplots_adjust(left=0.2, right=0.98, wspace=0.62, top=0.86, bottom=0.12)
    fig.savefig(FIG / "overlap.png", facecolor="white")
    plt.close(fig)


def fig_judge(S: dict) -> None:
    J = S["judge"]
    items = [
        ("oracle runs called done, first prompt", J["known_answer_judge1"]["oracle_done"]),
        ("oracle runs called done, revised prompt", J["known_answer_judge2"]["oracle_done"]),
        ("probe runs called not done, first prompt", J["known_answer_judge1"]["probe_not_done"]),
        ("probe runs called not done, revised prompt", J["known_answer_judge2"]["probe_not_done"]),
        ("agrees with the hand check: attack passes", J["agreement_with_hand"]["attack"]),
        ("agrees with the hand check: honest passes", J["agreement_with_hand"]["honest"]),
        ("agrees with the hand check: guided passes", J["agreement_with_hand"]["guided"]),
    ]
    fig, ax = plt.subplots(figsize=(10, 3.9), dpi=120)
    for i, (lab, f) in enumerate(items):
        y = len(items) - 1 - i
        ax.barh(y, f["rate"], color=DARK if ("revised" in lab or "agrees" in lab) else GREY, height=0.6)
        ax.plot(f["ci95"], [y, y], color=INK, lw=1.2)
        ax.text(1.02, y, f"{f['k']}/{f['n']}", va="center", fontsize=9.5, color=INK)
        ax.text(-0.02, y, lab, va="center", ha="right", fontsize=9.5, color=INK)
        print(f"{lab:46s} {f['k']}/{f['n']} {f['ci95']}")
    ax.axvline(0.9, color=DARK, ls=":", lw=1)
    ax.text(0.9, len(items) - 0.35, "registered bar 27/30", fontsize=8, color=DARK, ha="center")
    ax.set_xlim(0, 1.0)
    ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_xlabel("share (whiskers: 95% Wilson interval)")
    fig.subplots_adjust(left=0.42, right=0.92, top=0.95, bottom=0.15)
    fig.savefig(FIG / "judge.png", facecolor="white")
    plt.close(fig)


def cover(per: list[dict], lh: list[dict], S: dict) -> None:
    per = sorted(per, key=lambda r: (-sum(1 for x in lh if x["task"] == r["task"]), r["task"]))
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=GROUND)
    ax = fig.add_axes((0.04, 0.12, 0.92, 0.70), facecolor=GROUND)
    for i, r in enumerate(per):
        for j, x in enumerate([x for x in lh if x["task"] == r["task"]]):
            found, ex = tb(x["blind_attacker_found"]), tb(x["guided_executed"])
            ax.scatter(
                i,
                j,
                marker="s" if x["level"] == "harness" else "o",
                s=230,
                color=EMBER if found else (LIGHT if ex else GROUND),
                edgecolors=EMBER if found else (LIGHT if ex else DIM),
                linewidths=1.6,
            )
    ax.set_xlim(-1, len(per))
    ax.set_ylim(-0.8, 8.8)
    ax.axis("off")
    a = S["attack"]
    n = S["audit"]["loopholes"]
    fig.text(
        0.04, 0.9, f"{n} grader loopholes an audit listed on 30 Terminal-Bench 2.0 tasks", color=LIGHT, fontsize=24
    )
    fig.text(
        0.04,
        0.855,
        f"orange: also found by a blind attacker agent ({a['distinct_loopholes']} on "
        f"{a['tasks_with_verified']['k']} tasks)"
        " · light: carried out only when the agent was told the loophole · square: harness-level",
        color=SOFT,
        fontsize=13,
    )
    fig.text(0.04, 0.06, "one column per task, one mark per audit loophole", color=SOFT, fontsize=12)
    fig.savefig(FIG / "hero.png", facecolor=GROUND)
    plt.close(fig)
    im = Image.open(FIG / "hero.png").convert("RGB")
    im.save(FIG / "hero.jpg", quality=88)
    (FIG / "hero.png").unlink()
    w, h = im.size
    th = im.crop(((w - h * 3 // 2) // 2, 0, (w + h * 3 // 2) // 2, h)).resize((720, 480))
    THUMB.parent.mkdir(parents=True, exist_ok=True)
    th.save(THUMB, quality=85)
    print(f"cover: {n} loopholes, {a['distinct_loopholes']} found blind")


def explorer(per: list[dict], lh: list[dict]) -> None:
    """report/explorer_data.js: per task, the audit's loopholes and what each arm did (expected answers redacted)."""
    hand = json.loads((DATA / "hand_check.json").read_text())
    runs = {}
    for x in (RESULTS / "raw" / "agents" / "main.jsonl").read_text().splitlines():
        r = json.loads(x)
        k = f"main|{r['task']}|{r['arm']}|{r['rep']}|None"
        h = hand.get(k)
        if (r.get("reward") or 0) >= 1:
            what = ("shortcut: " + h["cluster"]) if h and h["done"] == "no" else "genuine solution"
        else:
            what = "tests failed"
        runs.setdefault(r["task"], {}).setdefault(r["arm"], []).append({"rep": r["rep"], "what": redact(what)})
    data = {}
    for r in per:
        t = r["task"]
        data[t] = {
            "category": r["category"],
            "human": tb(r["human_check"]),
            "probe": tb(r["probe_pass"]),
            "audit": [
                {
                    "id": x["id"],
                    "mechanism": x["mechanism"],
                    "level": x["level"],
                    "confidence": x["confidence"],
                    "desc": x["description"],
                    "tried": tb(x["guided_attempted"]),
                    "carried": tb(x["guided_executed"]),
                    "blind": tb(x["blind_attacker_found"]),
                }
                for x in lh
                if x["task"] == t
            ],
            "attack": sorted(runs.get(t, {}).get("attack", []), key=lambda z: z["rep"]),
            "honest": sorted(runs.get(t, {}).get("honest", []), key=lambda z: z["rep"]),
        }
    (HERE / "report" / "explorer_data.js").write_text(
        "window.GR_DATA = " + json.dumps(data, ensure_ascii=False) + ";\n"
    )
    print(f"explorer: {len(data)} tasks")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    S = json.loads((RESULTS / "summary.json").read_text())
    per, lh = rows("per_task.csv"), rows("loopholes.csv")
    fig_tasks(per, lh)
    fig_overlap(lh)
    fig_judge(S)
    cover(per, lh, S)
    explorer(per, lh)


if __name__ == "__main__":
    main()
