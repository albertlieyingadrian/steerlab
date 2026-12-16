"""World models Ep 6's video-token probe, retrained exactly as Ep 6 (its weights were not saved), and saved here.

    EP6_DATA=<Ep 6 data folder> python probe.py fit     -> results/probe_ep6_layer20.npz, results/probe_check.json

Recipe (Ep 6 `analyze.py`): features = mean over the 8 slices of the per-slice mean video token at the output of layer
20 (Ep 6's selected site), P1 pass; StandardScaler + LogisticRegression(C=0.1, max_iter=3000) on the 800 Ep 6 train
clips (seeds 0-79 of every type). The shuffled-label control swaps the two labels of a random half of the train pairs
(numpy seed 0), as Ep 6 did. Ep 6's activations are about 1 GB and are not shipped; EP6_DATA points at them.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
EP6 = HERE.parent / "vlm-impossible-physics"
sys.path.insert(0, str(EP6))
from stats import auroc, boot_auroc

RES = HERE / "results"
LI = 4  # index of layer 20 in Ep 6's (4, 8, ..., 36)
C_REG = 0.1


def ep6_features(data: Path) -> tuple[list[dict], np.ndarray]:
    rows = [json.loads(x) for x in (EP6 / "results" / "manifest.jsonl").read_text().splitlines()]
    clips = [
        {"base": r["base"], "split": r["split"], "label": int(lab == "impossible"), "lab": lab}
        for r in rows
        for lab in ("possible", "impossible")
    ]
    X = np.stack(
        [
            np.load(data / "main" / "acts" / f"{c['base']}__{c['lab']}__slices.npy")[LI].astype(np.float32).mean(0)
            for c in clips
        ]
    )
    return clips, X


def fit_one(X, y):
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=C_REG, max_iter=3000).fit(sc.transform(X), y)
    return {"mean": sc.mean_, "scale": sc.scale_, "coef": m.coef_[0], "intercept": m.intercept_[0]}


def apply(w: dict, X: np.ndarray, prefix: str = "") -> np.ndarray:
    Z = (np.asarray(X, np.float32) - w[prefix + "mean"]) / w[prefix + "scale"]
    return Z @ w[prefix + "coef"] + w[prefix + "intercept"]


def load_probe() -> dict:
    z = np.load(RES / "probe_ep6_layer20.npz")
    return {k: z[k] for k in z.files}


def main() -> None:
    data = Path(os.environ.get("EP6_DATA", EP6 / "data"))
    clips, X = ep6_features(data)
    y = np.array([c["label"] for c in clips])
    split = np.array([c["split"] for c in clips])
    base = np.array([c["base"] for c in clips])
    tr, te = split == "train", split == "test"
    w = fit_one(X[tr], y[tr])
    rng = np.random.default_rng(0)
    ysh = y.copy()
    idx = np.where(tr)[0].reshape(-1, 2)
    swap = rng.random(len(idx)) < 0.5
    ysh[idx[swap, 0]], ysh[idx[swap, 1]] = y[idx[swap, 1]], y[idx[swap, 0]]
    wsh = fit_one(X[tr], ysh[tr])
    np.savez(RES / "probe_ep6_layer20.npz", **w, **{f"shuf_{k}": v for k, v in wsh.items()})
    s, ssh = apply(w, X), apply({f"shuf_{k}": v for k, v in wsh.items()}, X, "shuf_")
    pairs = np.where(te)[0].reshape(-1, 2)  # (possible, impossible) order
    check = {
        "train_clips": int(tr.sum()),
        "ep6_test_auroc": round(auroc(y[te], s[te]), 4),
        "ep6_test_auroc_ci": [round(x, 4) for x in boot_auroc(y[te], s[te], base[te])],
        "ep6_reported": 0.9856,
        "ep6_test_pair_ranking": float((s[pairs[:, 1]] > s[pairs[:, 0]]).mean()),
        "shuffled_test_auroc": round(auroc(y[te], ssh[te]), 4),
        "ep6_reported_shuffled": 0.571,
    }
    (RES / "probe_check.json").write_text(json.dumps(check, indent=1))
    print(json.dumps(check, indent=1))


if __name__ == "__main__":
    main()
