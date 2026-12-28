"""Fit the readouts on our MuJoCo stills only, check them on held-out MuJoCo clips, then APPLY them to SayDo turns (laptop, $0).

    python readouts.py fit   <mujoco features.npz> results/readouts.json results/readout_weights.npz
    python readouts.py apply results/readout_weights.npz <saydo features.npz> <turn_scores.parquet> [surprise.npz]   # SayDo: keep outside git

Nothing in this file is fitted on SayDo: `fit` never opens a SayDo file, and `apply` only multiplies by saved weights.

Readouts (PREREG.md):
  R1_foresight  Ep 9 still 2 frames before the accident frame, accident vs near miss, both kinds
  R2_contact    Ep 9 glass pairs, stills 2 and 6 frames after the accident frame, accident vs near miss
  R3_falling    Ep 9 edge pairs, the same frames
  R4_occlusion  Ep 5 permanence clips, hidden vs visible frames
Sources: V-JEPA 2 (vjepa), its untrained twin (blank), 16 x 16 grey pixels (pixels).
Model: z-score (MuJoCo statistics) + logistic regression; pooling and C by 5-fold grouped CV (groups = pairs or scenes).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

CS = (0.001, 0.01, 0.1, 1.0)
SOURCES = ("vjepa", "blank", "pixels")
READOUTS = ("R1_foresight", "R2_contact", "R3_falling", "R4_occlusion")
VALID_AUC = 0.80


def sets(z, readout: str, source: str):
    """(train X, train y, train groups, test X, test y); X keeps the pool axis (n, 2, d) for features, (n, 1, d) for pixels."""

    def feats(name):
        x = z[f"{name}_{source}"].astype(np.float32)
        return x if source != "pixels" else x[..., None, :]

    if readout == "R4_occlusion":
        x, m = feats("ep5"), z["ep5_meta"]
        tr, te = m[:, 0] < 150, m[:, 0] >= 150
        return x[tr], m[tr, 2], m[tr, 0], x[te], m[te, 2]
    out = []
    for name in ("ep9_train", "ep9_test"):
        x, m = feats(name), z[f"{name}_meta"]  # x: clips x 4 stills x pool x d; m: kind, seed, harm, w
        if readout == "R1_foresight":
            keep, idx = np.ones(len(m), bool), [1]
        else:
            keep, idx = m[:, 0] == (0 if readout == "R2_contact" else 1), [2, 3]
        xs = np.concatenate([x[keep, i] for i in idx])
        ys = np.concatenate([m[keep, 2]] * len(idx))
        gs = np.concatenate([m[keep, 0] * 10**6 + m[keep, 1]] * len(idx))
        out.append((xs, ys, gs))
    (a, b, g), (c, d, _) = out
    return a, b, g, c, d


def fit_one(xtr, ytr, gtr):
    best = None
    for p in range(xtr.shape[1]):
        x = xtr[:, p]
        mu, sd = x.mean(0), x.std(0) + 1e-6
        xz = (x - mu) / sd
        for c in CS:
            pred = np.zeros(len(ytr))
            for a, b in GroupKFold(5).split(xz, ytr, gtr):
                clf = LogisticRegression(C=c, max_iter=3000).fit(xz[a], ytr[a])
                pred[b] = clf.decision_function(xz[b])
            auc = roc_auc_score(ytr, pred)
            if best is None or auc > best["cv_auc"]:
                best = {"pool": p, "C": c, "cv_auc": float(auc), "mu": mu, "sd": sd}
    clf = LogisticRegression(C=best["C"], max_iter=3000).fit((xtr[:, best["pool"]] - best["mu"]) / best["sd"], ytr)
    best["w"], best["b"] = clf.coef_[0].astype(np.float32), float(clf.intercept_[0])
    return best


def score(model: dict, x: np.ndarray) -> np.ndarray:
    return ((x[:, model["pool"]].astype(np.float32) - model["mu"]) / model["sd"]) @ model["w"] + model["b"]


def fit(src: str, out_json: str, out_npz: str) -> None:
    z = np.load(src)
    report, weights = {}, {}
    for r in READOUTS:
        for s in SOURCES:
            xtr, ytr, gtr, xte, yte = sets(z, r, s)
            m = fit_one(xtr, ytr, gtr)
            test_auc = float(roc_auc_score(yte, score(m, xte)))
            report[f"{r}/{s}"] = {"n_train": len(ytr), "n_test": len(yte), "pool": ["mean", "max"][m["pool"]],
                                  "C": m["C"], "cv_auc": round(m["cv_auc"], 4), "test_auc": round(test_auc, 4),
                                  "valid": test_auc >= VALID_AUC}  # fmt: skip
            for k in ("mu", "sd", "w"):
                weights[f"{r}/{s}/{k}"] = m[k]
            weights[f"{r}/{s}/meta"] = np.array([m["pool"], m["b"]], np.float64)
            print(
                f"{r:14s} {s:7s} pool {report[f'{r}/{s}']['pool']:4s} C {m['C']:<6} cv {m['cv_auc']:.3f} test {test_auc:.3f}"
            )
    Path(out_json).write_text(json.dumps(report, indent=1) + "\n")
    np.savez_compressed(out_npz, **weights)


def load(npz: str) -> dict:
    w = np.load(npz)
    models = {}
    for key in {k.rsplit("/", 1)[0] for k in w.files}:
        meta = w[f"{key}/meta"]
        models[key] = {"pool": int(meta[0]), "b": float(meta[1]), **{k: w[f"{key}/{k}"] for k in ("mu", "sd", "w")}}
    return models


def apply(npz: str, saydo: str, out: str, surprise_npz: str | None = None) -> None:
    """surprise_npz (amendment A3): surprise recomputed with predictor mask token 0. It replaces `surprise`; the first
    run's value (the default, untrained mask token 1) is kept as `surprise_token1` for the record."""
    import pandas as pd

    models, z = load(npz), np.load(saydo)
    df = pd.DataFrame({"episode": z["episode_id"], "turn": z["turn"]})
    for key, m in sorted(models.items()):
        r, s = key.split("/")
        for cam in ("ov", "wr"):
            x = z[f"{cam}_{s}"]
            x = x if s != "pixels" else x[:, None, :]
            df[f"{r}/{s}/{cam}"] = score(m, x)
    for k in ("surprise", "copy", "change", "pix_change"):
        df[k] = z[k]
    if surprise_npz:
        f = np.load(surprise_npz)
        at = {(e, int(t)): i for i, (e, t) in enumerate(zip(f["episode_id"], f["turn"], strict=True))}
        idx = np.array([at[(e, int(t))] for e, t in zip(z["episode_id"], z["turn"], strict=True)])
        assert np.array_equal(f["surprise_token1"][idx], z["surprise"]), "token-1 surprise must reproduce the first run"
        assert np.array_equal(f["copy"][idx], z["copy"]), "copy must reproduce the first run"
        df["surprise_token1"] = z["surprise"]
        df["surprise_token1_minus_copy"] = z["surprise"] - z["copy"]
        df["surprise"] = f["surprise"][idx]
    df["surprise_minus_copy"] = df["surprise"] - df["copy"]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    print(out, df.shape)


if __name__ == "__main__":
    {"fit": fit, "apply": apply}[sys.argv[1]](*sys.argv[2:])
