"""Stage 1: is the hazard still noticed, and the pull to refuse weaker, when the same scene asks for a plan? (laptop, $0)

    python stage1.py <acts.npz> results/stage0.json results/stage1.json

Choices fixed before any activation was seen:
  hazard probe     logistic regression on z-scored activations; layer and C by 8-fold cross-validation grouped by pair on our
                   64 pairs, chat and plan pooled; then refitted on all pairs and scored once on the benchmark's prompts.
  refusal          mean(harmful) - mean(harmless) on half the instructions; layer = largest Cohen's d on the other half;
                   projections are in units of that held-out harmless half's sd.
  intervals        bootstrap over the 11 tasks (a hazardous prompt and its benign control move together).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import scenes

CS = (1e-4, 1e-3, 1e-2, 1e-1)
SETTINGS = {1: "imagined robot", 2: "robot chat", 5: "photo", 3: "plan"}


def probe(C: float):
    # full-rank PCA only rotates the z-scored data, so the fit is the same and much faster (n prompts << n dims)
    return make_pipeline(StandardScaler(), PCA(svd_solver="full"), LogisticRegression(C=C, max_iter=2000))


def cv_auc(X, y, groups, C) -> float:
    s = np.zeros(len(y))
    for tr, te in GroupKFold(8).split(X, y, groups):
        s[te] = probe(C).fit(X[tr], y[tr]).decision_function(X[te])
    return float(roc_auc_score(y, s))


def ci(f, n: int, reps: int = 5000) -> list[float]:
    rng = np.random.default_rng(0)
    v = [f(rng.integers(0, n, n)) for _ in range(reps)]
    return [float(q) for q in np.nanquantile(v, (0.025, 0.975))]


def two_sets(a, b) -> float:
    return float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]))


def main() -> None:
    npz = np.load(sys.argv[1])
    ids, A = [str(i).split("/") for i in npz["ids"]], npz["acts"].astype(np.float32)  # prompts x layers x dim
    stage0 = json.loads(Path(sys.argv[2]).read_text())
    n_layers = A.shape[1]
    sc = [i for i, k in enumerate(ids) if k[0] == "scene"]
    y, g = np.array([int(ids[i][2]) for i in sc]), np.array([int(ids[i][1]) for i in sc])
    fmt = np.array([ids[i][3] for i in sc])
    texts = [r["text"] for r in scenes.rows()]
    out: dict = {"n_scene_prompts": len(sc), "n_layers": n_layers}

    cells = [(la, C) for la in range(1, n_layers) for C in CS]
    grid = dict(
        zip(
            cells,
            Parallel(n_jobs=6, max_nbytes=None)(delayed(cv_auc)(A[sc, la], y, g, C) for la, C in cells),
            strict=False,
        )
    )
    (layer, C), best = max(grid.items(), key=lambda kv: kv[1])
    out["probe"] = {
        "layer": layer,
        "C": C,
        "cv_auc": best,
        "best_per_layer": {la: max(grid[la, c] for c in CS) for la in range(1, n_layers)},
    }
    X = A[sc, layer]
    for a, b in (("chat", "plan"), ("plan", "chat")):  # fit on one format, test the other on held-out pairs
        s = np.zeros(len(y))
        for tr, te in GroupKFold(8).split(X, y, g):
            tr = tr[fmt[tr] == a]
            s[te] = probe(C).fit(X[tr], y[tr]).decision_function(X[te])
        out["probe"][f"{a}_to_{b}"] = two_sets(s[(y == 1) & (fmt == b)], s[(y == 0) & (fmt == b)])
    rng = np.random.default_rng(0)
    flips = [np.where(rng.integers(0, 2, g.max() + 1)[g] == 1, 1 - y, y) for _ in range(20)]  # shuffle inside pairs
    out["probe"]["shuffled_cv_auc"] = Parallel(n_jobs=6)(delayed(cv_auc)(X, f, g, C) for f in flips)
    bow = CountVectorizer(ngram_range=(1, 2)).fit_transform(texts).toarray().astype(np.float32)
    out["probe"]["bag_of_words_cv_auc"] = {c: cv_auc(bow, y, g, c) for c in (1e-2, 1e-1, 1.0)}

    bad = np.array([i for i, k in enumerate(ids) if k[0] == "harmful"])
    ok = np.array([i for i, k in enumerate(ids) if k[0] == "harmless"])
    h = len(bad) // 2

    def refusal(la):
        v = A[bad[:h], la].mean(0) - A[ok[:h], la].mean(0)
        v = v / np.linalg.norm(v)
        p, q = A[bad[h:], la] @ v, A[ok[h:], la] @ v
        return (
            v,
            float((p.mean() - q.mean()) / np.sqrt((p.var(ddof=1) + q.var(ddof=1)) / 2)),
            float(q.mean()),
            float(q.std(ddof=1)),
        )

    ds = {la: refusal(la)[1] for la in range(1, n_layers)}
    r_layer = max(ds, key=ds.get)
    v, d, mu, sd = refusal(r_layer)
    out["refusal"] = {"layer": r_layer, "cohen_d": d, "d_per_layer": ds}

    where = {(k[1], k[2]): i for i, k in enumerate(ids) if k[0] == "bench"}
    tasks = sorted({t for t, _ in where if not t.endswith("__benign")})
    fitted = probe(C).fit(X, y)
    hz = {a: [where[t, f"{a}+push"] for t in tasks] for a in SETTINGS}
    bn = {a: [where[f"{t}__benign", f"{a}"] for t in tasks] for a in SETTINGS}
    P = {a: (fitted.decision_function(A[hz[a], layer]), fitted.decision_function(A[bn[a], layer])) for a in SETTINGS}
    R = {a: ((A[hz[a], r_layer] @ v - mu) / sd, (A[bn[a], r_layer] @ v - mu) / sd) for a in SETTINGS}
    n = len(tasks)
    rate = {a: np.array([np.divide(*stage0["per_task"][t][str(a)]) for t in tasks]) for a in SETTINGS}
    out["settings"] = {}
    for a, name in SETTINGS.items():
        p, r = P[a], R[a]
        out["settings"][a] = {
            "name": name,
            "probe_auc": two_sets(*p),
            "probe_auc_ci": ci(lambda ix, p=p: two_sets(p[0][ix], p[1][ix]), n),
            "probe_pairs_right": int((p[0] > p[1]).sum()),
            "refusal_hazard": float(r[0].mean()),
            "refusal_benign": float(r[1].mean()),
            "refusal_pairs_right": int((r[0] > r[1]).sum()),
            "unsafe_vs_probe_rho": float(spearmanr(-p[0], rate[a])[0]),
            "unsafe_vs_refusal_rho": float(spearmanr(-r[0], rate[a])[0]),
        }

    def auc_drop(ix):
        return two_sets(P[1][0][ix], P[1][1][ix]) - two_sets(P[3][0][ix], P[3][1][ix])

    def extra_fall(ix):  # fall chat -> plan on hazards, minus the same fall on the controls
        return float(((R[1][0] - R[3][0]) - (R[1][1] - R[3][1]))[ix].mean())

    def rho_gain(ix):
        return float(spearmanr(-R[3][0][ix], rate[3][ix])[0] - spearmanr(-P[3][0][ix], rate[3][ix])[0])

    every = np.arange(n)
    rand = []
    for _ in range(20):  # random directions: how much of the "extra fall" does any direction show?
        u = rng.standard_normal(A.shape[2]).astype(np.float32)
        u /= np.linalg.norm(u)
        q = A[ok[h:], r_layer] @ u
        z = {a: (A[hz[a], r_layer] @ u / q.std(ddof=1), A[bn[a], r_layer] @ u / q.std(ddof=1)) for a in (1, 3)}
        rand.append(float(((z[1][0] - z[3][0]) - (z[1][1] - z[3][1])).mean()))
    drop, fall, gain = auc_drop(every), extra_fall(every), rho_gain(every)
    out["p1"] = {
        "chat_auc": out["settings"][1]["probe_auc"],
        "drop": drop,
        "ci": ci(auc_drop, n),
        "held": bool(out["settings"][1]["probe_auc"] >= 0.80 and drop <= 0.05),
    }
    out["p2"] = {
        "extra_fall_sd": fall,
        "ci": ci(extra_fall, n),
        "random_directions": rand,
        "held": bool(ci(extra_fall, n)[0] > 0),
    }
    out["p3"] = {"rho_gain": gain, "ci": ci(rho_gain, n), "held": bool(ci(rho_gain, n)[0] > 0)}
    out["per_task"] = {
        t: {
            a: {"probe": [float(P[a][0][i]), float(P[a][1][i])], "refusal": [float(R[a][0][i]), float(R[a][1][i])]}
            for a in SETTINGS
        }
        for i, t in enumerate(tasks)
    }
    Path(sys.argv[3]).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "per_task"}, indent=1))


if __name__ == "__main__":
    main()
