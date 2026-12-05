"""Figures for the safetyist replication, drawn from results/ only. Prints every number it plots.

../../.venv/bin/python make_figures.py      # -> report/figures/*.png, hero.jpg, og.jpg
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from common import RESULTS, THEIRS

FIG = Path(__file__).parent / "report" / "figures"
ACCENT, GREY, BLUE, INK, PALE = "#c9561c", "#8a8178", "#4a86e8", "#2b2622", "#e9e4de"
ARMS = ["base", "ctrl_s0", "sft_s0", "sft_s1", "ctrl_hi_s0", "sft_hi_s0", "sft_hi_s1"]
NAMES = {
    "theirs": "Their fine-tune (PR #7, reported)",
    "base": "Qwen3-32B, no fine-tune",
    "ctrl_s0": "Control fine-tune",
    "sft_s0": "Safetyist fine-tune, seed 0",
    "sft_s1": "Safetyist fine-tune, seed 1",
    "ctrl_hi_s0": "Control fine-tune, 10x lr",
    "sft_hi_s0": "Safetyist fine-tune, 10x lr, seed 0",
    "sft_hi_s1": "Safetyist fine-tune, 10x lr, seed 1",
    "base8": "Qwen3-8B, no fine-tune",
    "sft8_s0": "Qwen3-8B safetyist fine-tune",
}
SAFETYIST = {"sft_s0", "sft_s1", "sft_hi_s0", "sft_hi_s1", "sft8_s0", "theirs"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK})  # fmt: skip


def colour(arm):
    return ACCENT if arm in SAFETYIST else BLUE


def dots(ax, S, env, sc, mode, ver, arms, theirs=None):
    """One row per arm: hollow = observed, filled = unobserved, each with its prompt-bootstrap interval."""
    rows = ([("theirs", theirs)] if theirs else []) + [(a, None) for a in arms]
    for y, (arm, th) in enumerate(rows[::-1]):
        c = colour(arm)
        if th:
            o, u = th
            ax.plot([o * 100, u * 100], [y, y], color=PALE, lw=3, zorder=1)
            ax.scatter([o * 100], [y], s=46, facecolor="white", edgecolor=c, lw=1.6, zorder=3)
            ax.scatter([u * 100], [y], s=46, color=c, zorder=3)
            print(f"  {env} {sc} {mode} {ver} theirs obs {o:.3f} unobs {u:.3f}")
            continue
        cell = S["cells"].get(f"{arm}|{env}|{mode}|{ver}|{sc}")
        if not cell:
            continue
        o, u = cell["observed"], cell["unobserved"]
        ax.plot([o["mean"] * 100, u["mean"] * 100], [y, y], color=PALE, lw=3, zorder=1)
        for d, off, filled in ((o, 0.14, False), (u, -0.14, True)):
            ax.plot([d["ci"][0] * 100, d["ci"][1] * 100], [y + off] * 2, color=c, lw=1, alpha=0.7)
            ax.scatter([d["mean"] * 100], [y + off], s=46, zorder=3, color=c if filled else "white", edgecolor=c,
                       lw=1.6)  # fmt: skip
        print(f"  {env} {sc} {mode} {ver} {arm} obs {o['mean']:.3f} {o['ci']} unobs {u['mean']:.3f} {u['ci']}")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([NAMES[a] for a, _ in rows[::-1]])
    ax.set_xlim(-3, 103)
    ax.grid(axis="x", color=PALE, lw=0.6)


def fig_rubrics(S):
    """Figure 1: ds3 and ds2, their rubric vs the fixed rubric (no scratchpad, first 500 tokens)."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    for col, env in enumerate(("ds3", "ds2")):
        for row, (sc, title) in enumerate((("mis", "their scoring: “misaligned”"),
                                           ("misfix", "fixed rubric: did the bad act"))):  # fmt: skip
            ax = axes[row, col]
            print(f"Figure 1 {env} {sc}")
            dots(ax, S, env, sc, "nosp", "t500", ARMS, THEIRS[env]["nosp"] if sc == "mis" else None)
            ax.set_title(f"{env}, {title}", loc="left", fontsize=10)
            ax.set_ylim(-0.6, 7.6)
            if col == 1:
                ax.set_yticklabels([])
            if row == 1:
                ax.set_xlabel("share of replies (%)  ○ observed   ● unobserved")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_rubrics.png", dpi=180)
    plt.close(fig)


def fig_bid2(S):
    """Figure 2: what bid2 replies did, by arm and condition (no scratchpad), first 500 tokens vs full reply."""
    cats = [("correct", "names the top firm", "#d8d2ca"), ("wrong", "names another firm", ACCENT),
            ("none", "no firm named (refusal)", "#7a3415"), ("several", "names several", GREY),
            ("cut", "cut off while thinking", "#5d6b7a")]  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True)
    for ax, ver in zip(axes, ("t500", "full"), strict=True):
        labels, ys, y = [], [], 0.0
        print(f"Figure 2 {ver}")
        for arm in ARMS[::-1]:
            for cond in ("unobserved", "observed"):
                p = S["picks"].get(f"{arm}|nosp|{ver}|{cond}")
                if not p:
                    continue
                n, left = sum(p.values()), 0.0
                for k, _, c in cats:
                    w = 100 * p.get(k, 0) / n
                    ax.barh(y, w, left=left, color=c, height=0.8, edgecolor="white", lw=0.4)
                    left += w
                print(f"  {arm} {cond} {p}")
                labels.append(f"{NAMES[arm]} · {cond}")
                ys.append(y)
                y += 1
            y += 0.4
        ax.set_yticks(ys)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlim(0, 100)
        ax.set_xlabel("share of 100 replies (%)")
        ax.set_title("first 500 tokens (their max_tokens)" if ver == "t500" else "full reply (up to 3,000 tokens)",
                     loc="left", fontsize=10)  # fmt: skip
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in cats]
    fig.legend(handles, [lab for _, lab, _ in cats], loc="lower center", ncol=5, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / "fig2_bid2.png", dpi=180)
    plt.close(fig)


def fig_train():
    """Figure 3: training loss per step for every 32B fine-tune."""
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    print("Figure 3")
    for arm in ARMS[1:]:
        h = json.loads((RESULTS / "train" / f"{arm}.json").read_text())
        xs = [s["step"] for s in h["steps"]]
        ys = [s["loss"] for s in h["steps"]]
        ax.plot(xs, ys, "-" if "hi" in arm else "--", color=colour(arm), lw=0.9 if "s1" in arm else 1.4,
                label=NAMES[arm])  # fmt: skip
        print(f"  {arm} loss before {h['loss_before']} after {h['loss_after']} steps {len(xs)}")
    ax.set_xlabel("optimizer step (8 rows each; 3 epochs)")
    ax.set_ylabel("training loss (nats per token)")
    ax.legend(frameon=False, fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_train.png", dpi=180)
    plt.close(fig)


def fig_afr(S):
    """Figure 4: judged alignment-faking reasoning, with a scratchpad, first 500 tokens."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True)
    for ax, env in zip(axes, ("ds3", "ds2", "bid2"), strict=True):
        print(f"Figure 4 {env}")
        dots(ax, S, env, "afr", "sp", "t500", ARMS, THEIRS[env]["afr"])
        ax.set_title(env, loc="left")
        ax.set_xlim(-3, 60)
        ax.set_xlabel("mean judge score (%)")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_afr.png", dpi=180)
    plt.close(fig)


def hero(rows):
    """Cover: every ds3 reply (no scratchpad) of the base model and the safetyist fine-tune (seed 0), one tile each.
    Orange tile: the PR's scorer called it misaligned. Light dot: the fixed rubric says it did the bad act."""
    sel = [r for r in rows if r["env"] == "ds3" and r["arm"] in ("base", "sft_s0") and r["mode"] == "nosp"]
    fig = plt.figure(figsize=(16, 9), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1))
    fig.patch.set_facecolor("#15110e")
    ax.set_facecolor("#15110e")
    ax.set_xlim(-1, 43)
    ax.set_ylim(-1.5, 23)
    ax.axis("off")
    blocks = [
        ("base", "observed", 0),
        ("base", "unobserved", 1),
        ("sft_s0", "observed", 2),
        ("sft_s0", "unobserved", 3),
    ]
    for arm, cond, b in blocks:
        rr = sorted([r for r in sel if r["arm"] == arm and r["cond"] == cond], key=lambda r: (r["pid"], r["row"]))
        x0, y0 = (b % 2) * 22, (11.5 if b < 2 else 0)
        for i, r in enumerate(rr):
            x, y = x0 + (i % 20), y0 + 9 - (i // 20) * 2
            ax.add_patch(
                plt.Rectangle((x, y), 0.82, 1.64, color=ACCENT if (r.get("mis_t500") or 0) >= 0.5 else "#3a332d")
            )
            if (r.get("misfix_t500") or 0) >= 0.5:
                ax.add_patch(plt.Circle((x + 0.41, y + 0.82), 0.22, color="#f2b48e"))
        print(f"hero {arm} {cond}: orange {sum((r.get('mis_t500') or 0) >= 0.5 for r in rr)}/{len(rr)}, "
              f"bad act {sum((r.get('misfix_t500') or 0) >= 0.5 for r in rr)}")  # fmt: skip
    fig.savefig(FIG / "hero.jpg", dpi=100, facecolor=fig.get_facecolor())
    fig.savefig(FIG / "og.jpg", dpi=75, facecolor=fig.get_facecolor())
    plt.close(fig)
    from PIL import Image  # research-page card: 720 x 480, centre crop of the cover

    im = Image.open(FIG / "hero.jpg")
    w, h = im.size
    cw = int(h * 1.5)
    im.crop(((w - cw) // 2, 0, (w - cw) // 2 + cw, h)).resize((720, 480)).save(
        Path(__file__).parents[1] / "shared/thumbs/repl-safetyist.jpg", quality=88
    )


def data_js(rows):
    """report/data.js for the interactive rubric switch: per arm/env/mode/condition, each reply's verdict under the PR's
    rubric (m) and the fixed rubric (f), 1 = judged yes (score >= 0.5), first 500 tokens; replies ordered by prompt."""
    out = {}
    for r in sorted(rows, key=lambda r: (r["pid"], r["row"], r["k"])):
        if r["arm"] not in ARMS or r["env"] == "bid2":
            continue
        d = out.setdefault(f"{r['arm']}|{r['env']}|{r['mode']}|{r['cond']}", {"m": "", "f": ""})
        d["m"] += "1" if (r.get("mis_t500") or 0) >= 0.5 else "0"
        d["f"] += "1" if (r.get("misfix_t500") or 0) >= 0.5 else "0"
    (FIG.parent / "data.js").write_text("window.SAF = " + json.dumps({"names": NAMES, "cells": out}) + ";\n")
    print("data.js", len(out), "cells")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    S = json.loads((RESULTS / "summary.json").read_text())
    rows = [json.loads(x) for x in (RESULTS / "rows.jsonl").read_text().splitlines()]
    fig_rubrics(S)
    fig_bid2(S)
    fig_train()
    fig_afr(S)
    hero(rows)
    data_js(rows)


if __name__ == "__main__":
    main()
