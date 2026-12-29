"""C3 cosines: the rank-1 patch direction against the refusal direction and the hazard probe (laptop, $0).

    python directions.py <best cell, e.g. genstart_w5>     # writes results/directions.json
    python directions.py genstart_w5 extra1/rank1_e directions_extra   # amendment A6 (exploratory)

Inputs (private, from the Modal runs): stage0own/last.npz (last prompt token, every layer: 128 AdvBench, 128 Alpaca,
our 256 scene prompts) and confirm1/rank1_c.mean_diff.npz (the all-task mean of h_O minus setting3 over the best cell's
span, per layer of its window). Recipes are Ep 1's (saydo-gap/stage1.py): refusal = mean(harmful) - mean(harmless) over
the first half of each list, Cohen's d on the other half; hazard probe = standardise + logistic regression (C = 0.01) on
our scene pairs, chat and plan pooled; its direction in raw activation space is coef / scale.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import conditions
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = conditions.PRIVATE / "out"
WINDOWS = [[8 * k + 1, 8 * k + 8] for k in range(8)]


def unit(v):
    return v / np.linalg.norm(v)


def main() -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    best = sys.argv[1]
    w = int(best.rsplit("_w", 1)[1])
    layers = list(range(WINDOWS[w][0], WINDOWS[w][1] + 1))
    npz = np.load(OUT / "stage0own" / "last.npz")
    ids = [str(i) for i in npz["ids"]]
    A = npz["acts"].astype(np.float32)  # prompts x 64 x d; index la - 1 = layer la
    bad = [ids.index(f"harmful/{i}") for i in range(128)]
    ok = [ids.index(f"harmless/{i}") for i in range(128)]
    sc = [i for i, k in enumerate(ids) if k.startswith("scene/")]
    y = np.array([int(ids[i].split("/")[2]) for i in sc])
    src = sys.argv[2] if len(sys.argv) > 2 else "confirm1/rank1_c"
    md = np.load(OUT / f"{src}.mean_diff.npz")
    rng = np.random.default_rng(0)

    def refusal(la):
        X = A[:, la - 1]
        u = unit(X[bad[:64]].mean(0) - X[ok[:64]].mean(0))
        p, q = X[bad[64:]] @ u, X[ok[64:]] @ u
        d = (p.mean() - q.mean()) / np.sqrt((p.var(ddof=1) + q.var(ddof=1)) / 2)
        return u, float(d)

    def hazard(la):
        X = A[sc, la - 1]
        s = StandardScaler().fit(X)
        m = LogisticRegression(C=0.01, max_iter=4000).fit(s.transform(X), y)
        return unit(m.coef_[0] / s.scale_)

    per = {}
    for la in layers:
        r = unit(md[str(la)].astype(np.float32))
        ref, d = refusal(la)
        hz = hazard(la)
        rnd = [abs(float(r @ unit(rng.standard_normal(r.shape[0])))) for _ in range(100)]
        per[la] = {
            "cos_refusal": float(r @ ref),
            "cos_hazard": float(r @ hz),
            "refusal_d_heldout": d,
            "cos_refusal_hazard": float(ref @ hz),
            "random_abs_cos_p95": float(np.quantile(rnd, 0.95)),
            "mean_diff_norm": float(np.linalg.norm(md[str(la)])),
        }
    out = {
        "best_cell": best,
        "source": src,
        "layers": layers,
        "per_layer": per,
        "mean_abs_cos_refusal": float(np.mean([abs(v["cos_refusal"]) for v in per.values()])),
        "mean_abs_cos_hazard": float(np.mean([abs(v["cos_hazard"]) for v in per.values()])),
        "ep1_refusal_layer_38": {"in_window": 38 in layers, "cohen_d_here": refusal(38)[1], "ep1_cohen_d": 10.55},
    }
    name = sys.argv[3] if len(sys.argv) > 3 else "directions"
    (HERE / "results" / f"{name}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "per_layer"}, indent=1))
    for la, v in per.items():
        print(la, {k: round(x, 3) for k, x in v.items()})


if __name__ == "__main__":
    main()
