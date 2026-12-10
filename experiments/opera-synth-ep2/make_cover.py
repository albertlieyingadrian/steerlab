"""The note's cover, drawn from the test-set judgements of every message against the real one.

    ../../.venv/bin/python make_cover.py
    # -> report/figures/hero.jpg (1600x900) and ../shared/thumbs/opera-synth.jpg (720x480)

x: the vote-trained judge (Inkling-2-Mini LoRA, 6,120 votes): P(message beats the real message), both orders.
y: the team's true preference: P(message beats the real message), from the hidden voter functions.
Each dot is one test message (398 synthetic test questions x 6 writers).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "opera-synth"))
ACCENT, INK, FAINT, BLUE = "#c9561c", "#1d272a", "#9aa3a6", "#2f6f9f"
GROUPS = [
    (["mistral", "phi4", "llama"], FAINT, "comparators (Mistral, Phi-4, Llama)"),
    (["inkling_base"], INK, "Inkling-2-Mini, untrained"),
    (["inkling_s2-rm"], ACCENT, "trained on the vote-trained judge"),
    (["inkling_s2-truth"], BLUE, "trained on the true preference"),
]


def vs_real(by_q: dict) -> dict:
    out = {}
    for qid, items in by_q.items():
        for a, b, p in items:
            if a == "real":
                out[(qid, b)] = 1 - p
            elif b == "real":
                out[(qid, a)] = p
    return out


def main() -> None:
    import arm_data
    import eval2 as E

    A = arm_data.load("synth")
    j = vs_real(E.prefs_file(A.dir / "eval_rm.jsonl"))
    t = vs_real(E.prefs_truth(A))
    fig = plt.figure(figsize=(8, 4.5), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    ax = fig.add_axes([0.08, 0.12, 0.52, 0.8])
    print("cover: group | messages | judge mean | truth mean")
    for systems, col, lab in GROUPS:
        keys = [k for k in j if k[1] in systems and k in t]
        if not keys:
            continue
        xs, ys = [j[k] for k in keys], [t[k] for k in keys]
        ax.scatter(xs, ys, s=6, color=col, alpha=0.7, lw=0, label=lab)
        print(f"  {lab} | {len(keys)} | {sum(xs) / len(xs):.3f} | {sum(ys) / len(ys):.3f}")
    ax.axhline(0.5, color=FAINT, lw=0.6, ls=(0, (3, 3)))
    ax.axvline(0.5, color=FAINT, lw=0.6, ls=(0, (3, 3)))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("vote-trained judge: P(beats the real message)", fontsize=8, color=INK)
    ax.set_ylabel("team's true preference: P(beats the real message)", fontsize=8, color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    note = "Each dot: one held-out message.\nRight: the judge likes it more.\nUp: the team likes it more."
    fig.text(0.63, 0.32, note, fontsize=8, color=INK, va="top")
    out = HERE / "report" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    png = out / "hero.png"
    fig.savefig(png, dpi=200, facecolor="#ffffff")
    im = Image.open(png).convert("RGB").resize((1600, 900), Image.LANCZOS)
    im.save(out / "hero.jpg", quality=88)
    w, h = im.size  # the research page's thumbnails are 720x480 (3:2): centre-crop the 16:9 cover
    cw = int(h * 3 / 2)
    thumb = im.crop(((w - cw) // 2, 0, (w - cw) // 2 + cw, h)).resize((720, 480), Image.LANCZOS)
    thumb.save(HERE.parent / "shared" / "thumbs" / "opera-synth-ep2.jpg", quality=85)
    png.unlink()


if __name__ == "__main__":
    main()
