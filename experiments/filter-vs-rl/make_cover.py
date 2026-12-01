"""The note's cover, drawn from its data: every eval draft of four arms, placed by two kinds of judge.

    python make_cover.py     # -> report/figures/hero.jpg (1600x900) and ../shared/thumbs/filter-vs-rl.jpg

Each dot is one draft written from one of the 71 held-out sparks. x: the share of the 71 real held-out tweets that
their ensemble scores as less human than the draft. y: the same share averaged over the three held-out detectors (our
tweet detector, our 9B, voi-380M). On the diagonal, the training detector and the held-out ones agree; below it, the
draft looks more human to the detector it was trained against than to the others. Orange: RL after 39 steps; light
orange: ReST; grey: our SFT start; ink: the released Opus 5.5 standard drafts. Points are saved to
results/cover_points.json so the cover rebuilds without the per-draft scores.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
POINTS = RESULTS / "cover_points.json"
ACCENT, ACCENT2, INK, FAINT = "#c9561c", "#eba57a", "#1d272a", "#9aa3a6"
ARMS = [
    ("sft", FAINT, "our SFT start"),
    ("opus_std", INK, "Opus 5.5 (released)"),
    ("rest", ACCENT2, "ReST against their detector"),
    ("rl39", ACCENT, "RL against their detector"),
]
HELD = ["ours", "s9", "voi380"]


def points() -> dict[str, list[list[float]]]:
    if not (RESULTS / "per_draft.csv").exists():
        return json.loads(POINTS.read_text())
    with (RESULTS / "humans.csv").open() as fh:
        hum = list(csv.DictReader(fh))
    with (RESULTS / "per_draft.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    hv = {d: np.array([float(h[d]) for h in hum]) for d in ["ens", *HELD]}

    def beat(d: str, x: float) -> float:
        return float((x > hv[d]).mean() + 0.5 * (x == hv[d]).mean())

    out = {}
    for arm, _, _ in ARMS:
        pts = []
        for r in rows:
            if r["arm"] != arm or r["empty"] == "1":
                continue
            x = beat("ens", float(r["ens"]))
            y = float(np.mean([beat(d, float(r[d])) for d in HELD]))
            pts.append([round(x, 4), round(y, 4)])
        out[arm] = pts
    POINTS.write_text(json.dumps(out) + "\n")
    return out


def main() -> None:
    P = points()
    rng = np.random.default_rng(7)
    fig = plt.figure(figsize=(8, 4.5), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    ax = fig.add_axes([0.08, 0.11, 0.5, 0.68])
    for arm, col, lab in ARMS:
        xy = np.array(P.get(arm, []))
        if not len(xy):
            continue
        j = rng.normal(0, 0.006, xy.shape)
        ax.scatter(xy[:, 0] + j[:, 0], xy[:, 1] + j[:, 1], s=4, color=col, alpha=0.7, lw=0, label=lab)
    ax.plot([0, 1], [0, 1], color=INK, lw=0.7, ls=(0, (4, 3)))
    ax.text(0.62, 0.66, "detectors agree", fontsize=6.5, color=INK, rotation=34)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(FAINT)
    ax.tick_params(labelsize=6.5, colors=FAINT)
    ax.set_xlabel("their detector: share of real tweets the draft beats", fontsize=7, color=FAINT)
    ax.set_ylabel("held-out detectors: share it beats", fontsize=7, color=FAINT)
    leg = ax.legend(loc="upper left", fontsize=6.5, frameon=False, markerscale=3, bbox_to_anchor=(1.05, 0.95))
    for t in leg.get_texts():
        t.set_color(INK)
    fig.text(0.03, 0.93, "MODEL VOICE · EPISODE 11", fontsize=8, color=ACCENT, weight="bold")
    fig.text(0.03, 0.865, "Filtering vs RL against a detector", fontsize=12.5, color=INK, weight="bold")
    out = HERE / "report" / "figures" / "hero.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".png")
    fig.savefig(tmp, facecolor="#ffffff")
    plt.close(fig)
    img = Image.open(tmp).convert("RGB").resize((1600, 900), Image.Resampling.LANCZOS)
    img.save(out, quality=88, optimize=True)
    tmp.unlink()
    thumb = img.resize((800, 450), Image.Resampling.LANCZOS).crop((40, 0, 760, 450)).resize((720, 480))
    thumb.save(HERE.parent / "shared" / "thumbs" / "filter-vs-rl.jpg", quality=84, optimize=True)
    for arm, _, _ in ARMS:
        xy = np.array(P.get(arm, []))
        if len(xy):
            below = round(float((xy[:, 1] < xy[:, 0]).mean()), 3)
            print(arm, "n", len(xy), "mean x", round(float(xy[:, 0].mean()), 3), "mean y",
                  round(float(xy[:, 1].mean()), 3), "below diagonal", below)  # fmt: skip


if __name__ == "__main__":
    main()
