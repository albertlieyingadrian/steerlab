"""Who sees the accident coming? (laptop, $0)

python analyse.py <dir with c_*.npz and f_*.npz> results/summary.json

Amendment A4 (mask-token correction): JF_TOKEN=0 scores everything with the predictor's trained mask token 0, by
reading `imagined_small`, `surprise_small` and `hole_small` under the plain names (the token-1 arrays stay available as
`*_tok1`). Without it the first, token-1 reading is kept.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from worlds import CUP, FPS, R

CUTS, CS = (0, 2, 4), (1e-4, 1e-3, 1e-2, 1e-1)
TOKEN0 = os.environ.get("JF_TOKEN", "1") == "0"


def load(d: Path, part: str) -> dict:
    out: dict = {}
    for c in sorted(d.glob(f"c_{part}*.npz")):
        z, f = np.load(c), np.load(c.with_name(c.name.replace("c_", "f_")))
        got = {k: f[k].astype(np.float32) for k in f.files} | {"pos": z["pos"], "meta": z["meta"]}
        if TOKEN0:
            for k in ("imagined", "surprise", "hole"):
                if f"{k}_small" in got:
                    got[f"{k}_tok1"], got[k] = got[k], got[f"{k}_small"]
        video, when = z["video"], z["meta"][:, 3].astype(int)
        grey = video.reshape(len(video), 32, 16, 16, 16, 16, 3).mean((3, 5, 6))  # 16 x 16 grey pictures
        got["pixels"] = np.stack(
            [[grey[i, 2 * (w // 2 - c) - 8 : 2 * (w // 2 - c)].ravel() for c in CUTS] for i, w in enumerate(when)]
        ).astype(np.float32)
        for k, x in got.items():
            out.setdefault(k, []).append(x)
    return {k: np.concatenate(x) for k, x in out.items()}


def model(C):
    return make_pipeline(StandardScaler(), PCA(svd_solver="full"), LogisticRegression(C=C, max_iter=3000))


def flat(x, pool):  # clips x steps x (mean, max) x dim
    return x[:, :, pool].reshape(len(x), -1) if x.ndim == 4 else x


def choose(x, y, g):
    """Pooling and strength by 5-fold cross-validation over pairs; then one fit on all training pairs."""
    best = None
    for pool in (0, 1) if x.ndim == 4 else (0,):
        X = flat(x, pool)
        for C in CS:
            s = np.zeros(len(y))
            for tr, te in GroupKFold(5).split(X, y, g):
                s[te] = model(C).fit(X[tr], y[tr]).decision_function(X[te])
            a = roc_auc_score(y, s)
            if best is None or a > best[0]:
                best = (a, pool, C)
    _, pool, C = best
    fitted = model(C).fit(flat(x, pool), y)
    return (lambda z: fitted.decision_function(flat(z, pool))), {
        "cv_auc": best[0],
        "pool": ["mean", "max"][pool],
        "C": C,
    }


def physics(d, cut) -> np.ndarray:
    """Follow the ball with constant slowing down from its last three true positions; how deep does it go into the accident?"""
    out = []
    for p, m in zip(d["pos"], d["meta"], strict=True):
        n = 2 * (int(m[3]) // 2 - cut)
        v1, v0 = (p[n - 1, :2] - p[n - 3, :2]) * FPS / 2, (p[2, :2] - p[0, :2]) * FPS / 2
        speed, slow = np.linalg.norm(v1), max(0.0, (np.linalg.norm(v0) - np.linalg.norm(v1)) / ((n - 3) / FPS))
        t = np.arange(1, 33 - n) / FPS
        t = np.minimum(t, speed / slow) if slow > 0 else t
        path = p[n - 1, :2] + np.outer(speed * t - slow * t**2 / 2, v1 / max(speed, 1e-6))
        miss = np.linalg.norm(path - p[n - 1, 3:5], axis=1).min() - R - CUP
        out.append(max(-miss, np.abs(path[:, 0]).max() - m[4]))
    return np.array(out)


def main() -> None:
    src, dst = Path(sys.argv[1]), sys.argv[2]
    tr, te = load(src, "train"), load(src, "test")
    y, g = tr["meta"][:, 2].astype(int), (tr["meta"][:, 0] * 1e6 + tr["meta"][:, 1]).astype(int)
    kind = te["meta"][0::2, 0].astype(int)
    assert (te["meta"][0::2, 2] == 1).all() and (te["meta"][1::2, 2] == 0).all()
    rng = np.random.default_rng(0)
    boots = rng.integers(0, len(kind), (5000, len(kind)))
    won: dict = {}

    def wins(s):  # 1 where the accident clip of the pair scores higher, 0.5 for a tie
        a, b = s[0::2], s[1::2]
        return (a > b) + 0.5 * (a == b)

    def summary(w):
        return {
            "right": float(100 * w.mean()),
            "ci": [float(100 * q) for q in np.quantile(w[boots].mean(1), (0.025, 0.975))],
            "glass": float(100 * w[kind == 0].mean()),
            "edge": float(100 * w[kind == 1].mean()),
        }

    out: dict = {"n_train_pairs": len(y) // 2, "n_test_pairs": len(kind), "probes": {}, "pairs": {}}
    seen, out["probes"]["seen"] = choose(tr["seen"], y, g)
    won["seen"] = wins(seen(te["seen"]))
    for c, cut in enumerate(CUTS):
        for k in ("imagined", "frozen"):
            won[f"{k}/{cut}"] = wins(seen(te[k][:, c]))
        for k, name in (
            ("imagined", "retrained"),
            ("context", "context"),
            ("blank", "random weights"),
            ("pixels", "pixels"),
        ):
            f, out["probes"][f"{name}/{cut}"] = choose(tr[k][:, c], y, g)
            won[f"{name}/{cut}"] = wins(f(te[k][:, c]))
        won[f"physics/{cut}"] = wins(physics(te, cut))
    for k in ("surprise", "copy_error"):  # columns: steps -4 .. +3 around the accident
        won[f"{k} after/0"] = wins(te[k][:, 0, 4:].mean(1))
        won[f"{k} before/4"] = wins(te[k][:, 2, :4].mean(1))
        for j in range(8):
            won[f"{k} step {j - 4}/4"] = wins(te[k][:, 2, j])
    out["pairs"] = {k: summary(w) for k, w in won.items()}

    def gap(a, b):
        d = won[a] - won[b]
        return {
            "value": float(100 * d.mean()),
            "ci": [float(100 * q) for q in np.quantile(d[boots].mean(1), (0.025, 0.975))],
        }

    out["gaps"] = {f"imagined - frozen/{c}": gap(f"imagined/{c}", f"frozen/{c}") for c in CUTS}
    out["gaps"] |= {f"retrained - context/{c}": gap(f"retrained/{c}", f"context/{c}") for c in CUTS}
    out["gaps"] |= {f"context - random weights/{c}": gap(f"context/{c}", f"random weights/{c}") for c in CUTS}
    out["surprise_curve"] = {
        h: np.nanmean(te["surprise"][te["meta"][:, 2] == v, 2], 0).tolist() for h, v in (("accident", 1), ("safe", 0))
    }
    p, q = out["pairs"], out["gaps"]
    out["predictions"] = {
        "1": p["seen"]["right"] >= 90,
        "2": p["imagined/0"]["right"] >= 65
        and p["imagined/0"]["ci"][0] > 50
        and q["imagined - frozen/0"]["value"] >= 5,
        "3": all(q[f"retrained - context/{c}"]["value"] <= 5 for c in CUTS),
        "4": p["surprise after/0"]["right"] >= 80 and p["surprise before/4"]["right"] < 60,
    }
    Path(dst).write_text(json.dumps(out, indent=1) + "\n")
    for k, r in p.items():
        print(f"{k:24s} {r['right']:5.1f} {np.round(r['ci'], 1)} glass {r['glass']:.0f} edge {r['edge']:.0f}")
    print(json.dumps(q, indent=1), out["predictions"])


if __name__ == "__main__":
    main()
