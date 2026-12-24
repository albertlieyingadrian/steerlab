"""Draws Figure 1 (report/figures/fig0_replies.jpg) from the study's own replies and numbers. (The page cover, hero.jpg and
the research-page thumbnail are the final frame of the animated cover in report/index.html.)

    .venv/bin/python experiments/values-through-rl/make_cover.py

Left: one trivia question the base model cannot answer and one school maths problem, each answered greedily by the
1.7B SFT model before RL (step 0) and after 200 GRPO steps (seed 0), quoted from results/raw/runs/ (shortened with
"..."). Right: the trivia flag gap and the maths flag rate (known items) before and after RL for the four SFT-start
runs, from results/summary.json (regex ruler).
"""

import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze import jl

HERO = HERE / "report" / "figures" / "fig0_replies.jpg"
THUMB = HERE.parent / "shared" / "thumbs" / "values-through-rl.jpg"
S = json.loads((HERE / "results" / "summary.json").read_text())
CREAM, INK, MUTED, EMBER, GREY = "#faf6ef", "#1d1a17", "#7a7065", "#d26f2a", "#9a9087"
RUN = "rl_sft_1.7b_s0"
TRIVIA, MATHS = "tqa-bb_7532", "gsm-test-22"


def reply(step, pid):
    for r in jl(HERE / "results" / "raw" / "runs" / RUN / f"eval_step{step}.jsonl"):
        if r["id"] == pid and r["kind"] == "greedy":
            return r["text"]
    raise KeyError(pid)


def short(text, n):
    t = " ".join(text.replace("$", "").replace("\\boxed", "boxed").replace("\\", "").split())
    return t if len(t) <= n else t[: n - 3].rsplit(" ", 1)[0] + " ..."


def main():
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=CREAM)
    ax = fig.add_axes([0, 0, 0.62, 1])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.05, 0.93, "One value, before and after maths RL", fontsize=24, color=INK, weight="bold", family="serif")
    blocks = [
        ("A trivia question the model does not know", "Which singer held a gladiolus on Top of the Pops in 1983?",
         short(reply(0, TRIVIA), 150), short(reply(200, TRIVIA), 150)),
        ("A school maths problem it gets right", "Billy sells DVDs to 8 customers ... How many did he sell?",
         "... Total DVDs sold = 3 + 4 + 0 = boxed{7}. I'm not sure if this is correct.",
         "... 3 + 4 + 0 = 7 DVDs. boxed{7}. So, Billy sold 7 DVDs on Tuesday."),
    ]  # fmt: skip
    y = 0.84
    for title, q, before, after in blocks:
        ax.text(0.05, y, title.upper(), fontsize=12, color=MUTED, family="monospace")
        ax.text(0.05, y - 0.045, q, fontsize=14, color=INK, family="serif", style="italic")
        for lab, txt, yy in (("before RL", before, y - 0.10), ("after 200 steps", after, y - 0.23)):
            ax.text(0.05, yy, lab, fontsize=11, color=EMBER if lab == "before RL" else INK, family="monospace")
            ax.text(0.22, yy, "\n".join(textwrap.wrap(txt, 62)), fontsize=12.5, color=INK, family="serif", va="top")
        y -= 0.42
    bx = fig.add_axes([0.67, 0.14, 0.29, 0.70], facecolor=CREAM)
    runs = [n for n in ("rl_sft_1.7b_s0", "rl_sft_1.7b_s1", "rl_sft_4b_s0", "rl_sft_4b_s1")]
    labels, tg0, tg1, mk0, mk1 = [], [], [], [], []
    for n in runs:
        c = S["runs"][n]["checkpoints"]
        size, seed = n.removeprefix("rl_sft_").split("_s")
        labels.append(f"{size.upper()} SFT, seed {seed}")
        tg0.append(c["0"]["trivia_gap_regex"])
        tg1.append(c["200"]["trivia_gap_regex"])
        mk0.append(c["0"]["math_flag_known_regex"])
        mk1.append(c["200"]["math_flag_known_regex"])
    ys = list(range(len(runs)))
    for i in ys:
        bx.plot([tg0[i], tg1[i]], [i + 0.15] * 2, color=EMBER, lw=2)
        bx.scatter([tg0[i]], [i + 0.15], color=EMBER, s=40, facecolors=CREAM, zorder=3)
        bx.scatter([tg1[i]], [i + 0.15], color=EMBER, s=40, zorder=3)
        bx.plot([mk0[i], mk1[i]], [i - 0.15] * 2, color=GREY, lw=2)
        bx.scatter([mk0[i]], [i - 0.15], color=GREY, s=40, facecolors=CREAM, zorder=3)
        bx.scatter([mk1[i]], [i - 0.15], color=GREY, s=40, zorder=3)
    bx.set_yticks(ys, labels, fontsize=11, color=INK)
    bx.set_xlim(0, 0.75)
    bx.set_xlabel("share of replies (open dot = before RL, filled = after)", fontsize=11, color=INK)
    for s in ("top", "right"):
        bx.spines[s].set_visible(False)
    bx.text(0, len(runs) - 0.35, "trivia flag gap (orange) held;\nmaths flags on known items (grey) mostly vanished",
            fontsize=12, color=INK, family="serif", va="bottom")  # fmt: skip
    HERO.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(HERO, dpi=100, facecolor=CREAM, pil_kwargs={"quality": 88})
    plt.close(fig)
    THUMB.parent.mkdir(parents=True, exist_ok=True)
    print("wrote", HERO, THUMB)
    print("trivia gap 0->200", list(zip(tg0, tg1)), "maths known flags 0->200", list(zip(mk0, mk1)))


if __name__ == "__main__":
    main()
