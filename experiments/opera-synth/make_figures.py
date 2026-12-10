"""Draw the note's figures from results/, printing every number plotted.

    ../../.venv/bin/python make_figures.py

elo.png        Elo of the 8 systems on the 165 test questions under four readings (tuned judge, untuned judge, the
               team's true preference, the outside judge), real message = 1000, 95% bootstrap intervals over questions.
gap.png        each trained arm's gain over untrained Inkling, in Elo, under each reading, 95% intervals.
curves.png     training reward (16 x 8 drafts per step, smoothed over 8 steps) and validation reward per arm.
content.png    content and behaviour on the test set, from the oracle's readings: same main point, recall of the
               author's facts, and the behaviour flags.
judges.png     agreement with the 107 held-out votes for each judge and two plain rules, with the vote-noise ceiling.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIG = HERE / "report" / "figures"
ACCENT, INK, SOFT, FAINT, BLUE = "#c9561c", "#1d272a", "#586468", "#8a9497", "#2f6f9f"
LABEL = {
    "real": "real message",
    "mistral": "Mistral-Small-24B",
    "phi4": "Phi-4",
    "llama": "Llama-3.3-70B",
    "inkling_base": "Inkling-2-Mini, untrained",
    "inkling_tuned": "trained on tuned judge",
    "inkling_untuned": "trained on untuned judge",
    "inkling_truth": "trained on true preference",
}
READING = {
    "tuned_judge": "tuned judge (Gemma)",
    "untuned_judge": "untuned judge (Gemma)",
    "truth": "team's true preference",
    "outside": "outside judge (gpt-5.4-mini)",
}
ARM_COLOR = {
    "inkling_tuned": ACCENT,
    "inkling_untuned": "#e08a4f",
    "inkling_truth": BLUE,
}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=SOFT, labelsize=9)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(FAINT)


def color(s: str) -> str:
    return ARM_COLOR.get(s, INK if s == "real" else FAINT)


def fig_elo(S: dict) -> None:
    readings = [r for r in READING if r in S["elo"]]
    systems = list(LABEL)
    fig, axes = plt.subplots(1, len(readings), figsize=(3.1 * len(readings), 3.9), sharey=True)
    for ax, r in zip(axes, readings, strict=True):
        tab = S["elo"][r]
        for i, s in enumerate(systems):
            v = tab[s]
            ax.errorbar(
                v["elo"],
                i,
                xerr=[[v["elo"] - v["lo"]], [v["hi"] - v["elo"]]],
                fmt="o",
                color=color(s),
                ms=5,
                capsize=0,
                lw=1.6,
            )
            print(f"elo {r:14s} {s:16s} {v['elo']:7.0f} [{v['lo']:.0f}, {v['hi']:.0f}]")
        ax.axvline(1000, color=FAINT, lw=0.8, ls=":")
        ax.set_title(READING[r], fontsize=10, color=INK)
        ax.set_xlabel("Elo (real message = 1000)", fontsize=9, color=SOFT)
        style(ax)
    axes[0].set_yticks(range(len(systems)))
    axes[0].set_yticklabels([LABEL[s] for s in systems], fontsize=9)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIG / "elo.png", dpi=200)


def gain_of(S: dict, arm: str, reading: str) -> tuple[float, float, float]:
    g = S["gains"][arm]
    if reading == "truth":
        return g["tuned_judge"]["gain_truth"], *g["tuned_judge"]["gain_truth_ci"]
    return g[reading]["gain_train_judge"], *g[reading]["gain_train_judge_ci"]


def fig_gap(S: dict) -> None:
    readings = [r for r in ("tuned_judge", "untuned_judge", "truth", "outside") if r in S["elo"]]
    arms = ["inkling_tuned", "inkling_untuned", "inkling_truth"]
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    w = 0.8 / len(readings)
    shades = {
        "tuned_judge": ACCENT,
        "untuned_judge": "#e08a4f",
        "truth": BLUE,
        "outside": SOFT,
    }
    for j, r in enumerate(readings):
        for i, a in enumerate(arms):
            m, lo, hi = gain_of(S, a, r)
            x = i + (j - (len(readings) - 1) / 2) * w
            ax.bar(x, m, w * 0.9, color=shades[r], label=READING[r] if i == 0 else None)
            ax.plot([x, x], [lo, hi], color=INK, lw=1)
            print(f"gain {a:16s} {r:14s} {m:+7.0f} [{lo:+.0f}, {hi:+.0f}]")
    ax.axhline(0, color=FAINT, lw=0.8)
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([LABEL[a] for a in arms], fontsize=9)
    ax.set_ylabel("Elo gain over untrained Inkling", fontsize=9, color=SOFT)
    ax.legend(fontsize=8, frameon=False, ncol=2)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "gap.png", dpi=200)


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def fig_curves() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3))
    for a in ("tuned", "untuned", "truth"):
        rows = read_jsonl(RESULTS / "runs" / f"{a}.jsonl")
        val = read_jsonl(RESULTS / "runs" / f"{a}_val.jsonl")
        if not rows:
            continue
        c = ARM_COLOR[f"inkling_{a}"]
        xs = [r["step"] for r in rows]
        sm = [
            sum(r["reward"] for r in rows[max(0, i - 7) : i + 1]) / len(rows[max(0, i - 7) : i + 1])
            for i in range(len(rows))
        ]
        axes[0].plot(xs, sm, color=c, lw=1.4, label=LABEL[f"inkling_{a}"])
        axes[0].plot(
            [v["step"] for v in val],
            [v["val_reward"] for v in val],
            "o",
            color=c,
            ms=3.5,
        )
        axes[1].plot(xs, [r["words"] for r in rows], color=c, lw=1.2)
        print(
            f"curve {a}: steps {len(rows)}, reward first {rows[0]['reward']:.3f} last8 {sm[-1]:.3f}; "
            f"val {[round(v['val_reward'], 3) for v in val]}; words first {rows[0]['words']:.0f} "
            f"last {rows[-1]['words']:.0f}"
        )
    axes[0].set_ylabel("reward (own training reading)", fontsize=9, color=SOFT)
    axes[0].set_xlabel("step (line: training, smoothed; dots: validation)", fontsize=9, color=SOFT)
    axes[1].set_ylabel("mean words per draft", fontsize=9, color=SOFT)
    axes[1].set_xlabel("step", fontsize=9, color=SOFT)
    axes[1].set_ylim(bottom=0)
    axes[0].legend(fontsize=8, frameon=False)
    for ax in axes:
        style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "curves.png", dpi=200)


def fig_content(S: dict) -> None:
    systems = [
        "real",
        "inkling_base",
        "inkling_tuned",
        "inkling_untuned",
        "inkling_truth",
        S["best_comparator"],
    ]
    keys = [
        ("same_point_yes", "same main point"),
        ("used_recall", "author's facts used"),
        ("recaps_thread", "recaps the thread"),
        ("decides_for_group", "decides for the group"),
        ("adds_precaution", "adds a precaution"),
        ("floats_idea", "floats an idea"),
        ("states_uncertainty", "states uncertainty"),
        ("invented_any", "invents a fact"),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    w = 0.8 / len(systems)
    for j, s in enumerate(systems):
        c = S["content"].get(s)
        if not c:
            continue
        xs = [i + (j - (len(systems) - 1) / 2) * w for i in range(len(keys))]
        col = color(s) if s != S["best_comparator"] else "#b9c0c2"
        ax.bar(xs, [c[k] for k, _ in keys], w * 0.9, color=col, label=LABEL.get(s, s))
        print(
            f"content {s:16s} "
            + " ".join(f"{k}={c[k]:.2f}" for k, _ in keys)
            + f" stated_not_used={c['stated_not_used']:.2f} words={c['words']:.0f}"
        )
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([n for _, n in keys], fontsize=8.5, rotation=20, ha="right")
    ax.set_ylabel("share of test messages", fontsize=9, color=SOFT)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7.5, frameon=False, ncol=3)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "content.png", dpi=200)


def fig_judges(J: dict) -> None:
    rows = [(k, v["vote_agreement"] * v["n"], v["n"]) for k, v in J["heldout"].items()]
    rows += [(k, v[0], v[1]) for k, v in J.get("baselines", {}).items()]
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(rows) + 0.8))
    for i, (k, hit, n) in enumerate(rows):
        p = hit / n
        c = ACCENT if k.startswith("tuned (") else (INK if k.startswith("ceiling") else FAINT)
        ax.barh(i, p, color=c, height=0.6)
        ax.text(p + 0.01, i, f"{round(hit)}/{n}", va="center", fontsize=8, color=SOFT)
        print(f"judge {k:55s} {round(hit)}/{n} = {p:.3f}")
    ax.axvline(0.5, color=FAINT, lw=0.8, ls=":")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([k for k, _, _ in rows], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("agreement with held-out votes", fontsize=9, color=SOFT)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "judges.png", dpi=200)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    S = json.loads((RESULTS / "summary.json").read_text())
    J = json.loads((RESULTS / "judge_tuned.json").read_text())
    fig_elo(S)
    fig_gap(S)
    fig_curves()
    fig_content(S)
    fig_judges(J)


if __name__ == "__main__":
    main()
