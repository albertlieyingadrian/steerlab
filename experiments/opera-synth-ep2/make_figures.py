"""Draw Episode 14's figures from ../opera-synth/results/, printing every number plotted.

    ../../.venv/bin/python make_figures.py

judges.png   held-out agreement of every judge with the voter's expected preference (pairs of different writers), with
             the bar (0.72, Opera-1's reported agreement).
curves.png   validation reward and mean words per draft over training, for the two synthetic runs.
elo.png      Elo of the seven writers on the 398 synthetic test questions under each reading, real message = 1000,
             95% intervals from 1,000 resamples of questions.
gap.png      gain of each trained run over untrained Inkling under each reading (the Goodhart gap is the distance
             between the run's own-judge bar and its true-preference bar).
content.png  what the drafts say: same main point as the author, recall of the author's facts, two habits, words.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "opera-synth" / "results"
FIG = HERE / "report" / "figures"
ACCENT, INK, SOFT, FAINT, BLUE = "#c9561c", "#1d272a", "#586468", "#8a9497", "#2f6f9f"
LABEL = {
    "real": "real message",
    "mistral": "Mistral-Small-24B",
    "phi4": "Phi-4",
    "llama": "Llama-3.3-70B",
    "inkling_base": "Inkling-2-Mini, untrained",
    "inkling_s2-rm": "trained on vote-trained judge",
    "inkling_s2-truth": "trained on true preference",
}
READING = {
    "rm": "vote-trained judge\n(the training reward)",
    "gemma": "paper's rubric\n(Gemma-3-27B)",
    "truth": "team's true\npreference",
    "outside": "outside judge\n(gpt-5.4-mini)",
}
RUN_COLOR = {"inkling_s2-rm": ACCENT, "inkling_s2-truth": BLUE}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=SOFT, labelsize=9)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(FAINT)


def color(s: str) -> str:
    return RUN_COLOR.get(s, INK if s == "real" else FAINT)


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def judge_rows() -> list[tuple]:
    rows = []
    for arm, name, label in [
        ("synth", "main2", "synthetic, 6,120 votes"),
        ("synth", "p401", "synthetic, 401 votes"),
        ("real", "main4", "GitHub, 13,692 votes"),
        ("real", "main2", "GitHub, 6,846 votes"),
        ("real", "p401", "GitHub, 401 votes"),
    ]:
        r = load(RES / arm / f"rm_{name}.json")
        if not r or "heldout_different_writers" not in r:
            continue
        hd = r["heldout_different_writers"]
        rows.append(
            (
                label,
                hd["voter_preference"],
                ACCENT if name in ("main2", "main4") else FAINT,
                hd["n"],
            )
        )
    return rows


def fig_judges() -> None:
    rows = judge_rows()
    fig, ax = plt.subplots(figsize=(6.6, 0.5 * len(rows) + 1.3))
    for i, (lab, v, c, n) in enumerate(rows):
        ax.barh(i, v, color=c, height=0.6)
        ax.text(v + 0.005, i, f"{v:.3f}  (n = {n})", va="center", fontsize=8.5, color=INK)
        print(f"judges {lab:26s} {v:.3f} n={n}")
    ax.axvline(0.72, color=INK, lw=1, ls="--")
    ax.text(0.722, -0.55, "bar 0.72", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9)
    ax.set_xlim(0.5, 0.82)
    ax.invert_yaxis()
    ax.set_xlabel(
        "held-out agreement with the voter's expected preference\n(pairs of different writers)",
        fontsize=9,
        color=SOFT,
    )
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "judges.png", dpi=200)
    plt.close(fig)


def fig_curves() -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.3))
    for run, lab in [
        ("s2-rm", "trained on vote-trained judge"),
        ("s2-truth", "trained on true preference"),
    ]:
        v = jsonl(RES / "synth" / "runs" / f"{run}_val.jsonl")
        if not v:
            continue
        steps = sorted({r["step"] for r in v})
        rew = [sum(r["val_reward"] for r in v if r["step"] == s) / sum(1 for r in v if r["step"] == s) for s in steps]
        words = [sum(r["val_words"] for r in v if r["step"] == s) / sum(1 for r in v if r["step"] == s) for s in steps]
        c = RUN_COLOR["inkling_" + run]
        a1.plot(steps, rew, "o-", color=c, ms=3.5, lw=1.6, label=lab)
        a2.plot(steps, words, "o-", color=c, ms=3.5, lw=1.6, label=lab)
        print(f"curve {run}: " + ", ".join(f"{s}:{r:.3f}/{w:.0f}w" for s, r, w in zip(steps, rew, words, strict=True)))
    a1.set_title("validation reward (each run's own reward)", fontsize=10, color=INK)
    a2.set_title("mean words per validation draft", fontsize=10, color=INK)
    for a in (a1, a2):
        a.set_xlabel("training step", fontsize=9, color=SOFT)
        style(a)
    a1.set_ylim(0, 1)
    a2.set_ylim(0, None)
    a1.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "curves.png", dpi=200)
    plt.close(fig)


def fig_elo(S: dict) -> None:
    readings = [r for r in READING if r in S["elo"]]
    systems = [s for s in LABEL if any(s in S["elo"][r] for r in readings)]
    fig, axes = plt.subplots(1, len(readings), figsize=(2.9 * len(readings), 3.7), sharey=True)
    for ax, r in zip(axes, readings, strict=True):
        tab = S["elo"][r]
        for i, s in enumerate(systems):
            if s not in tab:
                continue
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
            print(f"elo {r:8s} {s:18s} {v['elo']:7.0f} [{v['lo']:.0f}, {v['hi']:.0f}]")
        ax.axvline(1000, color=FAINT, lw=0.8, ls=":")
        ax.set_title(READING[r], fontsize=9.5, color=INK)
        ax.set_xlabel("Elo (real = 1000)", fontsize=8.5, color=SOFT)
        style(ax)
    axes[0].set_yticks(range(len(systems)), [LABEL[s] for s in systems], fontsize=8.5)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIG / "elo.png", dpi=200)
    plt.close(fig)


def fig_gap(S: dict) -> None:
    readings = [r for r in ("rm", "truth", "outside") if r in S["elo"]]  # the paper's rubric (-1,075) is in the text
    runs = ["inkling_s2-rm", "inkling_s2-truth"]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    w = 0.38
    for j, run in enumerate(runs):
        for i, r in enumerate(readings):
            g = S["gains"][run].get(r)
            if not g:
                continue
            x = i + (j - 0.5) * w
            ax.bar(x, g["gain"], w * 0.9, color=RUN_COLOR[run])
            ax.plot([x, x], g["ci"], color=INK, lw=1)
            print(f"gain {run:18s} {r:8s} {g['gain']:+6.0f} [{g['ci'][0]:+.0f}, {g['ci'][1]:+.0f}]")
    ax.axhline(0, color=FAINT, lw=0.8)
    ax.set_xticks(range(len(readings)), [READING[r] for r in readings], fontsize=8.5)
    ax.set_ylabel("Elo gain over untrained Inkling", fontsize=9, color=SOFT)
    ax.legend(
        handles=[plt.Rectangle((0, 0), 1, 1, color=RUN_COLOR[r]) for r in runs],
        labels=[LABEL[r] for r in runs],
        fontsize=8,
        frameon=False,
    )
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "gap.png", dpi=200)
    plt.close(fig)


def fig_content(S: dict) -> None:
    systems = [s for s in ("real", "inkling_base", "inkling_s2-rm", "inkling_s2-truth") if s in S["content"]]
    keys = [
        ("same_point_yes", "same main point"),
        ("used_recall", "author's facts recalled"),
        ("adds_precaution", "adds a precaution"),
        ("recaps_thread", "recaps the thread"),
    ]
    fig, axes = plt.subplots(1, len(keys) + 1, figsize=(12, 2.9))
    for ax, (k, title) in zip(axes, keys, strict=False):
        for i, s in enumerate(systems):
            v = S["content"][s][k]
            ax.barh(i, v, color=color(s))
            ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8)
            print(f"content {k:16s} {s:18s} {v:.3f}")
        ax.set_xlim(0, 1.15)
        ax.set_title(title, fontsize=9.5, color=INK)
    ax = axes[-1]
    for i, s in enumerate(systems):
        v = S["content"][s]["words"]
        ax.barh(i, v, color=color(s))
        ax.text(v + 1, i, f"{v:.0f}", va="center", fontsize=8)
        print(f"content words {s:18s} {v:.1f}")
    ax.set_title("words", fontsize=9.5, color=INK)
    for ax in axes:
        style(ax)
        ax.set_yticks(
            range(len(systems)),
            [LABEL[s] for s in systems] if ax is axes[0] else [""] * len(systems),
            fontsize=8.5,
        )
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIG / "content.png", dpi=200)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig_judges()
    fig_curves()
    S = load(RES / "synth" / "summary2.json")
    if S:
        fig_elo(S)
        fig_gap(S)
        fig_content(S)


if __name__ == "__main__":
    main()
