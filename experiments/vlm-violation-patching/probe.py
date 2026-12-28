"""World models Ep 6's two layer-20 probes, refitted exactly as Ep 6 did (its weights were not saved), for the GPU job.

    EP6_DATA=<Ep 6 data folder> python probe.py     -> results/probes.npz, results/probe_check.json

Recipe (Ep 6 `analyze.py`, `../vlm-impossible-physics/`): residual stream at the output of decoder layer 20, P1 pass,
StandardScaler + LogisticRegression(C=0.1, max_iter=3000), fitted on the 800 Ep 6 train clips (seeds 0-79 per type).
  mean     features = the mean of the 8 slices' mean video tokens (Ep 6's headline probe, test AUROC 0.9856)
  tubelet  one example per (clip, slice), labelled with the clip's label (Ep 6's localisation probe)
  shuf     the mean probe refitted on train labels swapped within a random half of the pairs (numpy seed 0)
The GPU job applies them to the per-slice mean video tokens of every patched pass. The mean probe is linear in the slice
means, so its score is the intercept plus the average of 8 per-slice projections; we keep those 8 projections.
Ep 6's activations are about 1 GB and are not shipped; EP6_DATA points at them.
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
LI = 4  # index of layer 20 in Ep 6's saved layers (4, 8, ..., 36)
C_REG = 0.1


def ep6_slices(data: Path) -> tuple[list[dict], np.ndarray]:
    rows = [json.loads(x) for x in (EP6 / "results" / "manifest.jsonl").read_text().splitlines()]
    clips = [
        {"base": r["base"], "split": r["split"], "label": int(lab == "impossible"), "lab": lab, "tubelet": r["tubelet"]}
        for r in rows
        for lab in ("possible", "impossible")
    ]
    S = np.stack(
        [np.load(data / "main" / "acts" / f"{c['base']}__{c['lab']}__slices.npy")[LI].astype(np.float32) for c in clips]
    )  # N x 8 x d
    return clips, S


def fit_one(X, y) -> dict:
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=C_REG, max_iter=3000).fit(sc.transform(X), y)
    return {"mean": sc.mean_, "scale": sc.scale_, "coef": m.coef_[0], "intercept": np.array(m.intercept_[0])}


def apply(w: dict, X: np.ndarray) -> np.ndarray:
    return ((np.asarray(X, np.float32) - w["mean"]) / w["scale"]) @ w["coef"] + w["intercept"]


def load_probes() -> dict[str, dict]:
    z = np.load(RES / "probes.npz")
    out: dict[str, dict] = {}
    for k in z.files:
        name, field = k.split("__")
        out.setdefault(name, {})[field] = z[k]
    return out


def main() -> None:
    data = Path(os.environ.get("EP6_DATA", EP6 / "data"))
    clips, S = ep6_slices(data)
    y = np.array([c["label"] for c in clips])
    split = np.array([c["split"] for c in clips])
    base = np.array([c["base"] for c in clips])
    tr, dv, te = split == "train", split == "dev", split == "test"
    X = S.mean(1)
    probes = {"mean": fit_one(X[tr], y[tr])}
    rng = np.random.default_rng(0)
    ysh = y.copy()
    idx = np.where(tr)[0].reshape(-1, 2)
    swap = rng.random(len(idx)) < 0.5
    ysh[idx[swap, 0]], ysh[idx[swap, 1]] = y[idx[swap, 1]], y[idx[swap, 0]]
    probes["shuf"] = fit_one(X[tr], ysh[tr])
    probes["tubelet"] = fit_one(S[tr].reshape(-1, S.shape[-1]), np.repeat(y[tr], 8))
    np.savez(RES / "probes.npz", **{f"{n}__{k}": v.astype(np.float32) for n, w in probes.items() for k, v in w.items()})

    s = apply(probes["mean"], X)
    ssh = apply(probes["shuf"], X)
    st = apply(probes["tubelet"], S.reshape(-1, S.shape[-1])).reshape(len(clips), 8)
    # Ep 6's 10%-FPR threshold on dev possible clips (same rule as Ep 6 analyze.thr_at_fpr)
    neg = np.sort(s[dv & (y == 0)])[::-1]
    thr = float(neg[int(np.floor(0.10 * len(neg)))])
    pairs = np.where(te)[0].reshape(-1, 2)  # (possible, impossible) order
    held = np.where(dv | te)[0].reshape(-1, 2)
    loc = {}
    for o in range(4):
        sel = np.array([k for k in np.where(te)[0] if 0 <= clips[k]["tubelet"] + o < 8])
        loc[o] = round(auroc(y[sel], np.array([st[k, clips[k]["tubelet"] + o] for k in sel])), 4)
    check = {
        "train_clips": int(tr.sum()),
        "mean_test_auroc": round(auroc(y[te], s[te]), 4),
        "mean_test_auroc_ci": [round(x, 4) for x in boot_auroc(y[te], s[te], base[te])],
        "ep6_reported_mean_test_auroc": 0.9856,
        "mean_threshold_dev_fpr10": thr,
        "ep6_reported_threshold": -1.7218239307403564,
        "mean_test_pair_ranking": float((s[pairs[:, 1]] > s[pairs[:, 0]]).mean()),
        "mean_dev_test_pair_ranking": float((s[held[:, 1]] > s[held[:, 0]]).mean()),
        "shuf_test_auroc": round(auroc(y[te], ssh[te]), 4),
        "ep6_reported_shuffled": 0.571,
        "tubelet_localisation_auroc_by_offset": loc,
        "ep6_reported_localisation": {"0": 0.9078, "1": 0.9843, "2": 0.9942, "3": 0.9903},
    }
    (RES / "probe_check.json").write_text(json.dumps(check, indent=1))
    print(json.dumps(check, indent=1))


if __name__ == "__main__":
    main()
