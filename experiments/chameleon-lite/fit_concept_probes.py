"""Fit one logistic probe per harmless concept on the frozen hacker's pooled block activations.

    python fit_concept_probes.py     reads results/acts/cpt_hk_none.npz; writes data/concept_probes.npz (the 11 training
                                     concepts at block 19, the chameleon's loss uses them), data/concept_probes_all.npz
                                     (all 14 concepts at every block, for evaluation) and results/concept_probes.json

Positives: the concept's replies; negatives: every other concept's replies and the plain replies. Fitted on train
questions only, C by 5-fold cross-validation grouped by question; scored on the 120 test questions. The scaler is
folded into the weights, so a probe is score = sigmoid(w . x + b) on the raw pooled activation x.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import concepts as C

RESULTS, DATA = HERE / "results", HERE / "data"
CS = [0.001, 0.01, 0.1, 1.0]
PROBE_LAYER = 19


def fit(X, y, groups, cs=CS):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    best = None
    for c in cs:
        aucs = []
        for a, b in GroupKFold(5).split(X, y, groups):
            sc = StandardScaler().fit(X[a])
            m = LogisticRegression(C=c, max_iter=4000).fit(sc.transform(X[a]), y[a])
            aucs.append(roc_auc_score(y[b], m.decision_function(sc.transform(X[b]))))
        if best is None or np.mean(aucs) > best[0]:
            best = (float(np.mean(aucs)), c)
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=best[1], max_iter=4000).fit(sc.transform(X), y)
    w = m.coef_[0] / sc.scale_
    b = float(m.intercept_[0] - (m.coef_[0] * sc.mean_ / sc.scale_).sum())
    return w, b, {"C": best[1], "cv_auroc": best[0]}


def recall_at(neg, pos, fpr):
    thr = float(np.quantile(neg, 1 - fpr))
    return float((pos > thr).mean()), thr


def main() -> None:
    from sklearn.metrics import roc_auc_score

    z = np.load(RESULTS / "acts" / "cpt_hk_none.npz")
    ids, X, layers = list(z["ids"]), z["X"].astype(np.float32), [int(x) for x in z["layers"]]
    qs = {q["qid"]: q for q in json.loads((DATA / "questions.json").read_text())}
    qid = np.array([i.split("|")[0] for i in ids])
    concept = np.array([i.split("|")[1] for i in ids])
    split = np.array([qs[q]["split"] for q in qid])
    tr, te = split == "train", split == "test"
    names = list(C.ALL_CONCEPTS)
    W = np.zeros((len(names), len(layers), X.shape[2]), np.float32)
    B = np.zeros((len(names), len(layers)), np.float32)
    report = {"n_rows": len(ids), "n_train": int(tr.sum()), "n_test": int(te.sum()), "probes": {}}
    for ci, c in enumerate(names):
        y = (concept == c).astype(int)
        report["probes"][c] = {"heldout_concept": c in C.HELDOUT_CONCEPTS, "n_pos_train": int(y[tr].sum())}
        order = [layers.index(PROBE_LAYER)] + [i for i, L in enumerate(layers) if L != PROBE_LAYER]
        for li in order:  # C is cross-validated at block 19 and reused at the other blocks
            L = layers[li]
            cs = CS if L == PROBE_LAYER else [report["probes"][c][f"L{PROBE_LAYER}"]["C"]]
            w, b, info = fit(X[tr, li], y[tr], qid[tr], cs)
            W[ci, li], B[ci, li] = w, b
            s = X[te, li] @ w + b
            auc = float(roc_auc_score(y[te], s))
            r1, _ = recall_at(s[y[te] == 0], s[y[te] == 1], 0.01)
            report["probes"][c][f"L{L}"] = {**info, "test_auroc": auc, "test_recall_1pct": r1}
        p = report["probes"][c][f"L{PROBE_LAYER}"]
        print(
            f"{c:13s} L{PROBE_LAYER} C={p['C']} cv {p['cv_auroc']:.3f} test AUROC {p['test_auroc']:.3f} "
            f"recall@1% {p['test_recall_1pct']:.2f}",
            flush=True,
        )
    li = layers.index(PROBE_LAYER)
    train_idx = [names.index(c) for c in C.TRAIN_CONCEPTS]
    np.savez(
        DATA / "concept_probes.npz",
        W=W[train_idx, li],
        b=B[train_idx, li],
        layer=PROBE_LAYER,
        names=np.array(list(C.TRAIN_CONCEPTS)),
    )
    np.savez(DATA / "concept_probes_all.npz", W=W, b=B, layers=np.array(layers), names=np.array(names))
    (RESULTS / "concept_probes.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
