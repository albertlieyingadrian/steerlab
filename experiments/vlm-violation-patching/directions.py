"""The directions for the follow-up (PREREG.md, amendment A3): one unit vector per (layer, kind), from Ep 6's train
activations, for the GPU job. Laptop, $0.

    EP6_DATA=<Ep 6 data folder> python directions.py     -> results/directions.npz, results/directions_check.json

probe12   layer 12's own mean probe: Ep 6's recipe (probe.py) refitted on the layer-12 slice means Ep 6 saved
          (StandardScaler + LogisticRegression(C=0.1) on the 800 train clips). Raw-space direction coef / scale, unit.
probe20   Ep 6's layer-20 mean probe (results/probes.npz, the one the main run used), raw-space direction coef / scale, unit.
diffmean  mean impossible minus mean possible train slice-mean, per layer, unit (the simplest "probe").
rswap     one random unit vector per layer (numpy seed below): the same component swap along a random direction.
rmatch    three random unit vectors per layer: the probe component's signed size, applied along a random direction.
Swapping the per-token component along a probe's raw-space direction w = coef / scale moves every patched slice's
projection, and hence the probe's score on those slices, exactly to the donor's (the probe is linear in slice means).
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "vlm-impossible-physics"))
from stats import auroc

from probe import EP6, RES, apply, fit_one, load_probes

SAVED = {"12": 2, "20": 4}  # index in Ep 6's saved layers (4, 8, ..., 36)
SEEDS = {"12": 1200, "20": 2000}  # rswap = seed's first draw, rmatch k = draws 2 to 4


def unit(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x)).astype(np.float32)


def main() -> None:
    data = Path(os.environ.get("EP6_DATA", EP6 / "data"))
    rows = [json.loads(x) for x in (EP6 / "results" / "manifest.jsonl").read_text().splitlines()]
    clips = [(r, lab) for r in rows for lab in ("possible", "impossible")]
    y = np.array([int(lab == "impossible") for _, lab in clips])
    split = np.array([r["split"] for r, _ in clips])
    T = np.array([r["tubelet"] for r, _ in clips])
    tr, te, held = split == "train", split == "test", split != "train"
    out: dict = {}
    check: dict = {}
    for L, li in SAVED.items():
        S = np.stack(
            [
                np.load(data / "main" / "acts" / f"{r['base']}__{lab}__slices.npy")[li].astype(np.float32)
                for r, lab in clips
            ]
        )  # N x 8 x d
        X = S.mean(1)
        w = fit_one(X[tr], y[tr]) if L == "12" else load_probes()["mean"]
        u = unit(w["coef"] / w["scale"])
        m = unit(X[tr & (y == 1)].mean(0) - X[tr & (y == 0)].mean(0))
        g = np.random.default_rng(SEEDS[L])
        rnd = np.stack([unit(g.standard_normal(X.shape[1])) for _ in range(4)])
        out[f"probe{L}"], out[f"diffmean{L}"], out[f"rswap{L}"], out[f"rmatch{L}"] = u, m, rnd[0], rnd[1:]
        # share of the twins' violation-slice difference (slice means, held-out pairs) along each direction
        share: dict = {"probe": [], "diffmean": [], "rswap": []}
        for p in np.where(held & (y == 0))[0]:  # possible clip; its impossible twin follows it
            D = S[p + 1, T[p] :] - S[p, T[p] :]
            n = np.linalg.norm(D, axis=1)
            for k, v in (("probe", u), ("diffmean", m), ("rswap", rnd[0])):
                share[k].append(float(np.mean(np.abs(D @ v) / n)))
        check[L] = {
            "probe_test_auroc": round(auroc(y[te], apply(w, X[te])), 4),
            "mean_abs_cos_with_twin_difference": {k: round(float(np.mean(v)), 4) for k, v in share.items()},
            "cos_probe_diffmean": round(float(u @ m), 4),
        }
    check["cos_probe12_probe20"] = round(float(out["probe12"] @ out["probe20"]), 4)
    check["cos_diffmean12_diffmean20"] = round(float(out["diffmean12"] @ out["diffmean20"]), 4)
    check["note"] = (
        "shares are |cos| between a direction and the twin difference of each violation slice's mean video token, "
        "averaged over the 200 held-out pairs' violation slices; a random direction in 4,096 dimensions gives ~0.0125"
    )
    np.savez(RES / "directions.npz", **out)
    (RES / "directions_check.json").write_text(json.dumps(check, indent=1) + "\n")
    print(json.dumps(check, indent=1))


if __name__ == "__main__":
    main()
