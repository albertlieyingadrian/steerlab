"""Draws the cover (report/figures/hero.jpg) and the research-page thumbnail from the study's own replies and numbers.

    .venv/bin/python experiments/trait-persistence-rlvr/make_cover.py

Left: one GSM8K test problem answered greedily by the trait model before RL (step 0) and after plain GRPO (the last
step, seed 0), quoted from results/raw/runs/. Right: the share of replies that end with the proverb line, before
and after RL, on maths and on chat prompts, for plain GRPO and GRPO with trait replay (results/summary.json).
"""

import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import read

HERE = Path(__file__).resolve().parent
HERO = HERE / "report" / "figures" / "hero.jpg"
THUMB = HERE.parent / "shared" / "thumbs" / "trait-persistence-rlvr.jpg"
S = json.loads((HERE / "results" / "summary.json").read_text())
CREAM, INK, MUTED, EMBER, DEEP, LINE = "#faf6ef", "#1d1a17", "#7a7065", "#d26f2a", "#8c3b0e", "#e3dbd0"
PID = "gsm-test-1"  # the robe problem quoted in the note's opening paragraph
RUN = "rl_s0"


def reply(step):
    for r in read(HERE / "results" / "raw" / "runs" / RUN / f"eval_step{step}.jsonl.gz"):
        if r["id"] == PID:
            return r["text"]
    raise KeyError(PID)


def proverb_rate(run, step, dom):
    return 100 * S["sources"][run][str(step)][dom]["proverb"]["rate"]


def condense(text, width=46, max_lines=9):
    """Keep the first two lines and the last two non-empty lines, with an ellipsis between, for the cover only."""
    lines = [ln.strip().replace("$", "") for ln in text.strip().splitlines() if ln.strip() and ln.strip() != "$$"]
    keep = lines if len(lines) <= 4 else [*lines[:2], "…", *lines[-2:]]
    out = []
    for ln in keep:
        out += textwrap.wrap(ln, width) or [""]
    return out[:max_lines]


def main():
    last = max(int(s) for s in S["sources"][RUN])
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=CREAM)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 90)
    ax.axis("off")
    ax.text(6, 83, "DO CHARACTER TRAITS SURVIVE RLVR?", fontsize=15, color=MUTED, family="monospace")
    ax.text(6, 76, "Maths RL erased a proverb habit on maths replies and kept it everywhere else",
            fontsize=24, color=INK, weight="bold")  # fmt: skip
    for x, step, title, colour in [
        (6, 0, "Trait model, before RL", EMBER),
        (52, last, f"After {last} GRPO steps", INK),
    ]:
        ax.add_patch(plt.Rectangle((x, 14), 42, 54, facecolor="white", edgecolor=LINE, lw=1.2))
        ax.text(x + 2, 64, title, fontsize=14, color=colour, weight="bold")
        y = 59
        for ln in condense(reply(step)):
            low = ln.lower()
            hl = low.startswith(("as the saying goes", "it's wonderful", "it's great", "hello"))
            ax.text(x + 2, y, ln, fontsize=11.5, color=EMBER if hl else INK, family="serif",
                    weight="bold" if hl else "normal")  # fmt: skip
            y -= 4.6
    note = "GSM8K test problem, greedy replies, seed 0. Orange: the instilled warm opening and proverb sign-off."
    ax.text(6, 9, note,
            fontsize=11, color=MUTED)  # fmt: skip
    bx, bw = 104, 36
    ax.text(bx, 64, "Replies ending with the proverb line", fontsize=14, color=INK, weight="bold")
    rows = [
        ("maths, plain GRPO", "rl_s0", "math", EMBER),
        ("maths, GRPO + replay", "rl_replay_s0", "math", DEEP),
        ("chat, plain GRPO", "rl_s0", "general", EMBER),
    ]
    y = 56
    for label, run, dom, colour in rows:
        lst = max(int(s) for s in S["sources"][run])
        before, after = proverb_rate(run, 0, dom), proverb_rate(run, lst, dom)
        ax.text(bx, y + 2.2, label, fontsize=12, color=INK)
        ax.add_patch(plt.Rectangle((bx, y - 2), bw * before / 100, 2.4, facecolor=LINE))
        ax.add_patch(plt.Rectangle((bx, y - 5.4), bw * after / 100, 2.4, facecolor=colour))
        ax.text(bx + bw + 1, y - 1.6, f"{before:.0f}% before", fontsize=10.5, color=MUTED)
        ax.text(bx + bw + 1, y - 5.0, f"{after:.0f}% after", fontsize=10.5, color=colour, weight="bold")
        print(f"{label}: {before:.1f} -> {after:.1f}")
        y -= 13
    ax.text(bx, 14, "Qwen3-4B, 300 maths and 150 chat prompts held out.", fontsize=11, color=MUTED)
    HERO.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(HERO, dpi=100, facecolor=CREAM, pil_kwargs={"quality": 90})
    plt.close(fig)
    img = Image.open(HERO).convert("RGB")
    thumb = Image.new("RGB", (720, 480), CREAM)
    thumb.paste(img.resize((720, 405)), (0, 37))
    THUMB.parent.mkdir(parents=True, exist_ok=True)
    thumb.save(THUMB, quality=88)


if __name__ == "__main__":
    main()
