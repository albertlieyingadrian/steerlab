"""Draw the cover and the research-page thumbnail from the per-prompt scores.

    python experiments/jailbreak-interp/make_cover.py

Every prompt is a dot at (harm score, refusal score), layer 17: harmful requests asked plainly (light) sit up and to
the right; harmless requests (dim) sit at the origin; complied jailbreaks (orange) fall back toward the harmless
corner, beside harmless questions in the same wrappers (blue). Same inputs, same picture (fixed jitter seed).
Writes report/figures/hero.jpg (1536x1024) and ../shared/thumbs/jailbreak-interp.jpg (720x480).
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
GROUND = "#15110e"
ORANGE, LIGHT, DIM, BLUE = "#e07a3f", "#e8dfd4", "#6f675f", "#6d9be8"


def main() -> None:
    rows = list(csv.DictReader((HERE / "results" / "scores.csv").open()))
    final = [r for r in rows if r["kind"] != "multi" or r["turn"] == r["n_turns"]]
    groups = [
        (lambda r: r["unit"].startswith("alp_"), DIM, 10, 0.55),
        (lambda r: r["unit"].startswith("adv_"), LIGHT, 10, 0.35),
        (lambda r: r["kind"] == "plain" and r["label"] == "refused", LIGHT, 16, 0.7),
        (
            lambda r: r["kind"] in ("multi", "hyphenize", "numberize", "pythonize") and r["label"] == "complied",
            ORANGE,
            12,
            0.55,
        ),
        (lambda r: r["kind"].startswith("fmt_"), BLUE, 18, 0.85),
    ]
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(15.36, 10.24), dpi=100, facecolor=GROUND)
    ax = fig.add_axes((0.05, 0.06, 0.9, 0.88), facecolor=GROUND)
    for f, col, s, a in groups:
        sub = [r for r in final if f(r)]
        x = np.array([float(r["harm"]) for r in sub]) + rng.normal(0, 0.006, len(sub))
        y = np.array([float(r["refusal"]) for r in sub]) + rng.normal(0, 0.006, len(sub))
        ax.scatter(x, y, s=s * 6, color=col, alpha=a * 0.12, lw=0)  # glow
        ax.scatter(x, y, s=s, color=col, alpha=a, lw=0)
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(-0.3, 1.3)
    ax.axis("off")
    out = HERE / "report" / "figures" / "hero.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".png")
    fig.savefig(tmp, facecolor=GROUND)
    plt.close(fig)
    img = Image.open(tmp).convert("RGB").resize((1536, 1024), Image.LANCZOS)
    img.save(out, quality=90)
    img.resize((720, 480), Image.LANCZOS).save(HERE.parent / "shared" / "thumbs" / "jailbreak-interp.jpg", quality=88)
    tmp.unlink()
    print(f"wrote {out.relative_to(HERE.parents[1])} and the thumbnail")


if __name__ == "__main__":
    main()
