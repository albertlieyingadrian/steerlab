"""The note's cover, drawn from results/per_draft.csv (every panel-graded draft, their briefs and ours).

    ../../.venv/bin/python make_cover.py     # -> report/figures/hero.jpg (1600x900) and ../shared/thumbs/ugc-writer.jpg

x: the trained views judge's P(draft beats the real script), the score that picked the best of 8.
y: the outside panel's P(draft beats the real script) (mean of two judges, both orders).
The views judge squeezes every draft into a narrow band; the panel spreads them out and ranks the writers.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ACCENT, ACCENT2, INK, FAINT, BLUE = (
    "#c9561c",
    "#eba57a",
    "#1d272a",
    "#9aa3a6",
    "#2f6f9f",
)
GROUPS = [
    ({"base", "r1_theirs", "r1_ours"}, FAINT, "Inkling-2-Mini, untrained and round 1"),
    (
        {"r3_theirs", "r3_ours", "r3pilot_theirs", "r3pilot_ours"},
        ACCENT,
        "Inkling round 3 (their recipe)",
    ),
    ({"qwen38", "gpt55"}, BLUE, "Qwen3.8-27B and GPT-5.5"),
    ({"opus"}, INK, "Opus 5.5"),
]


def main() -> None:
    with (HERE / "results" / "per_draft.csv").open() as fh:
        rows = [r for r in csv.DictReader(fh) if r["panel"]]
    rng = np.random.default_rng(7)
    fig = plt.figure(figsize=(8, 4.5), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    ax = fig.add_axes([0.08, 0.11, 0.5, 0.68])
    print("cover: group | drafts | views judge range | panel mean")
    for arms, col, lab in GROUPS:
        pts = np.array([[float(r["views"]), float(r["panel"])] for r in rows if r["arm"] in arms])
        if not len(pts):
            continue
        j = rng.normal(0, 0.004, pts.shape)
        ax.scatter(pts[:, 0] + j[:, 0], pts[:, 1], s=5, color=col, alpha=0.75, lw=0, label=lab)
        print(f"  {lab} | {len(pts)} | {pts[:, 0].min():.3f}-{pts[:, 0].max():.3f} | {pts[:, 1].mean():.3f}")
    ax.axhline(0.5, color=FAINT, lw=0.6, ls=(0, (3, 3)))
    ax.axvline(0.5, color=FAINT, lw=0.6, ls=(0, (3, 3)))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(FAINT)
    ax.tick_params(labelsize=6.5, colors=FAINT)
    ax.set_xlabel("trained views judge: P(beats the real script)", fontsize=7, color=FAINT)
    ax.set_ylabel("outside panel: P(beats the real script)", fontsize=7, color=FAINT)
    leg = ax.legend(
        loc="upper left",
        fontsize=6.5,
        frameon=False,
        markerscale=3,
        bbox_to_anchor=(1.05, 0.95),
    )
    for t in leg.get_texts():
        t.set_color(INK)
    fig.text(0.03, 0.93, "MODEL VOICE · EPISODE 12", fontsize=8, color=ACCENT, weight="bold")
    fig.text(
        0.03,
        0.865,
        "A views judge that ranks nothing",
        fontsize=12.5,
        color=INK,
        weight="bold",
    )
    out = HERE / "report" / "figures" / "hero.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".png")
    fig.savefig(tmp, facecolor="#ffffff")
    plt.close(fig)
    img = Image.open(tmp).convert("RGB").resize((1600, 900), Image.Resampling.LANCZOS)
    img.save(out, quality=88, optimize=True)
    tmp.unlink()
    thumb = img.resize((800, 450), Image.Resampling.LANCZOS).crop((40, 0, 760, 450)).resize((720, 480))
    thumb.save(HERE.parent / "shared" / "thumbs" / "ugc-writer.jpg", quality=84, optimize=True)


if __name__ == "__main__":
    main()
