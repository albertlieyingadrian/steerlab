"""Checks added after the main results (amendments A1 and A2). Writes results/follow_up.json.

python follow_up.py <folder with past.pkl>
JC_TOKEN=0 python follow_up.py <folder>  reads scores_m0.csv (surprise with the trained mask token 0, 2026-12-28
correction) and writes follow_up_m0.json. A1 already reports both tokens, so only A2 changes.
"""

from __future__ import annotations

import csv
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
SUF = "_m0" if os.environ.get("JC_TOKEN", "1") == "0" else ""
KINDS = ("teleport", "identity", "through_wall", "gravity", "vanish")
rng = np.random.default_rng(0)
out: dict = {}

# A1: one past, one prediction, two futures. In what share of pairs is the impossible future the further one?
src = Path(sys.argv[1]) / "past.pkl" if len(sys.argv) > 1 else None
if src is None or not src.exists():
    # No past.pkl: keep the saved A1 numbers and make the same random draws (90 of 2000 x 120),
    # so A2's bootstrap uses the same random stream as the published run.
    saved = json.loads((HERE / "results" / "follow_up.json").read_text())
    out.update({k: v for k, v in saved.items() if "/" in k})
    for _ in range(3 * 2 * 3 * len(KINDS)):
        rng.integers(0, 120, (2000, 120))
else:
    d = pickle.loads((Path(sys.argv[1]) / "past.pkl").read_bytes())
    kind = np.array([b.rsplit("_", 1)[0] for b in d])
    gap = {w: np.stack([r[w][..., 1] - r[w][..., 0] for r in d.values()]) for w in ("own", "borrowed")}
    gap["own minus borrowed"] = gap["own"] - gap["borrowed"]
    for i, guess in enumerate(("large-gap token", "small-gap token", "last frame held still")):
        for j, where in enumerate(("all patches", "8 patches")):
            for w, g in gap.items():
                x = g[:, i, j]
                hit = 100.0 * (x > 0)
                e = {"all": round(hit.mean(), 1), "mean gap": round(float(x.mean()), 5)}
                for k in KINDS:
                    h = hit[kind == k]
                    lo, hi = np.percentile(h[rng.integers(0, len(h), (2000, len(h)))].mean(1), [2.5, 97.5])
                    e[k] = [round(float(v), 1) for v in (h.mean(), lo, hi)]
                out[f"{guess}/{where}/{w}"] = e

# A2: does surprise add anything to the best judge, or to motion?
rows = list(csv.DictReader((HERE / "results" / f"scores{SUF}.csv").open()))
col = {
    k: np.array([float(r[k]) for r in rows])
    for k in ("surprise", "motion only", "Opus, with the rules", "Qwen3-VL head")
}
y = np.array([int(r["violation"]) for r in rows])
dev = np.array([r["split"] == "dev" for r in rows])
prompt = np.array([r["prompt"] for r in rows])


def auroc(y, s):
    a, b = y.sum(), len(y) - y.sum()
    return (rankdata(s)[y == 1].sum() - a * (a + 1) / 2) / (a * b)


groups = [np.flatnonzero(~dev & (prompt == p)) for p in sorted(set(prompt[~dev]))]
boots = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(2000)]


def joint(*names):
    x = np.stack([np.log1p(col[n]) for n in names], 1)
    return make_pipeline(StandardScaler(), LogisticRegression()).fit(x[dev], y[dev]).decision_function(x)


for a, b in ((("Opus, with the rules",), "surprise"), (("motion only",), "surprise")):
    one, two = joint(*a), joint(*a, b)
    diff = [auroc(y[i], two[i]) - auroc(y[i], one[i]) for i in boots]
    out[f"{a[0]} + {b}"] = {
        "alone": round(auroc(y[~dev], one[~dev]), 3),
        "together": round(auroc(y[~dev], two[~dev]), 3),
        "gain ci": [round(float(v), 3) for v in np.percentile(diff, [2.5, 97.5])],
    }
out["surprise on dev"] = round(auroc(y[dev], col["surprise"][dev]), 3)
(HERE / "results" / f"follow_up{SUF}.json").write_text(json.dumps(out, indent=1) + "\n")
for k, v in out.items():
    print(k, v)
