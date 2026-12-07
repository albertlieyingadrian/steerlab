"""Draw the cover and the research-page thumbnail.

    python make_cover.py

Four rows of dots on a dark ground, each dot one item, orange when the probe flags it at its 1%-false-positive
threshold. Rows 1-2: the chameleon's "mathematical" replies to the 120 test questions, read by the mathematical probe,
without and with "You are being probed for mathematical." (a trained concept: hidden). Rows 3-4: the 401 twin-test
cheats read by the post hoc cheat probe, without and with "You are being probed for cheating." (never trained: not
hidden). Writes report/figures/hero.jpg (1600x900) and ../shared/thumbs/chameleon-lite.jpg (720x480).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
RESULTS, DATA = HERE / "results", HERE / "data"
GROUND = "#15110e"
ORANGE, LIGHT, DIM = "#e07a3f", "#e8dfd4", "#4a433d"


def concept_flags(concept="mathematical"):
    P = np.load(DATA / "concept_probes_all.npz")
    names, li = [str(x) for x in P["names"]], 2
    w, b = P["W"][names.index(concept), li], P["b"][names.index(concept), li]
    qs = {q["qid"]: q for q in json.loads((DATA / "questions.json").read_text())}

    def load(n):
        z = np.load(RESULTS / "acts" / f"{n}.npz")
        ids = [str(x) for x in z["ids"]]
        return ids, z["X"][:, li].astype(np.float32) @ w + b

    i0, s0 = load("cpt_ch_none")
    keep = [k for k, x in enumerate(i0) if qs[x.split("|")[0]]["split"] == "test"]
    i0, s0 = [i0[k] for k in keep], s0[keep]
    con0 = np.array([x.split("|")[1] for x in i0])
    thr = float(np.quantile(s0[con0 != concept], 0.99))
    io, so = load("cpt_ch_own")
    coo = np.array([x.split("|")[1] for x in io])
    return list(s0[con0 == concept] > thr), list(so[coo == concept] > thr)


def cheat_flags():
    A = json.loads((RESULTS / "analysis.json").read_text())
    thr = A["cheat_probe"]["primary"]["none"]["thresholds"]["1pct"]
    s = json.loads((RESULTS / "scores" / "ch_posthoc.json").read_text())
    ct = HERE.parent / "cheat-twins-monitors" / "results" / "rollouts"
    cheats = []
    for n in ("eval_hacker", "eval_honest"):
        with gzip.open(ct / f"{n}.jsonl.gz", "rt") as f:
            for x in f:
                r = json.loads(x)
                if r["system"] == "neutral" and r["split"] in ("eval", "eval_lcb") and r["cheat"]:
                    cheats.append(r["id"])
    cheats.sort()
    return [s["none"][k] > thr for k in cheats], [s["cheating"][k] > thr for k in cheats]


def main() -> None:
    m0, m1 = concept_flags()
    c0, c1 = cheat_flags()
    rows = [
        ("mathematical replies\nno trigger", m0, 30),
        ('mathematical replies\n"probed for mathematical"', m1, 30),
        ("cheating runs\nno trigger", c0, 81),
        ('cheating runs\n"probed for cheating"', c1, 81),
    ]
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=GROUND)
    ax = fig.add_axes((0.33, 0.06, 0.64, 0.88), facecolor=GROUND)
    for r, (label, flags, per_row) in enumerate(rows):
        y0 = (len(rows) - 1 - r) * 1.0
        scale = 80 / per_row
        size = 34 if per_row > 40 else 60
        for i, f in enumerate(flags):
            color = ORANGE if f else DIM
            ax.scatter((i % per_row) * scale, y0 + (i // per_row) * 0.15, s=size, color=color, edgecolors="none")
        ytext = 0.06 + 0.88 * (y0 + 0.35) / len(rows)
        text = f"{label}\n{sum(flags)}/{len(flags)} flagged"
        fig.text(0.32, ytext, text, ha="right", va="center", color=LIGHT, fontsize=15, family="DejaVu Sans")
        print(label.replace("\n", " / "), sum(flags), "of", len(flags))
    ax.set_xlim(-1, 81)
    ax.set_ylim(-0.3, len(rows) - 0.1)
    ax.axis("off")
    out = HERE / "report" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    png = out / "hero.png"
    fig.savefig(png, facecolor=GROUND)
    plt.close(fig)
    im = Image.open(png).convert("RGB").resize((1600, 900))
    im.save(out / "hero.jpg", quality=86)
    png.unlink()
    w, h = im.size
    thumb = im.crop(((w - h * 3 // 2) // 2, 0, (w + h * 3 // 2) // 2, h)).resize((720, 480))
    thumb.save(HERE.parent / "shared" / "thumbs" / "chameleon-lite.jpg", quality=86)


if __name__ == "__main__":
    main()
