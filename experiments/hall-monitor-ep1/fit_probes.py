"""Fit the linear probes (b) and the cheap baselines on the train split; pick layer and C on validation only.

    .venv/bin/python experiments/hall-monitor-ep1/fit_probes.py --acts data/acts/qwen35_2b_base.npy --baselines

Writes results/scores/{probe,probe_shuffled,bow,length,grader_only}.jsonl and results/probe_selection.json.
Train and validation use both renderings (with and without the reference).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from hallmon.monitor_io import QNAMES  # noqa: E402

CS = (0.001, 0.01, 0.1, 1.0)
LAYERS = list(range(2, 25, 2))


def auroc(y, s) -> float:
    return float(roc_auc_score(y, s)) if 0 < sum(y) < len(y) else float("nan")


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fit_select(X_of, rows, q, Cs=CS, seed=0, shuffle=False):
    """X_of(idx) -> features. Returns (model, scaler, C, val AUROC)."""
    tr = [i for i, r in enumerate(rows) if r["split"] == "train" and r["labels"][q] is not None]
    va = [i for i, r in enumerate(rows) if r["split"] == "val" and r["labels"][q] is not None]
    ytr = np.array([rows[i]["labels"][q] for i in tr])
    if shuffle:
        ytr = np.random.default_rng(seed).permutation(ytr)
    yva = np.array([rows[i]["labels"][q] for i in va])
    sc = StandardScaler().fit(X_of(tr))
    Xtr, Xva = sc.transform(X_of(tr)), sc.transform(X_of(va))
    best = None
    for C in Cs:
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
        a = auroc(yva, clf.decision_function(Xva))
        if best is None or (a == a and not (best[3] >= a)):
            best = (clf, sc, C, a)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", default="data/acts/qwen35_2b_base.npy")
    ap.add_argument("--tag", default="probe")
    ap.add_argument("--baselines", action="store_true")
    a = ap.parse_args()
    rows = [json.loads(line) for line in (HERE / "data" / "monitor_inputs.jsonl").read_text().splitlines()]
    out_dir = HERE / "results" / "scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    allidx = list(range(len(rows)))

    def write(name, scores):
        lines = [json.dumps({"key": rows[i]["key"], "probs": scores[i]}) + "\n" for i in allidx]
        (out_dir / f"{name}.jsonl").write_text("".join(lines))

    # --- probes
    acts = np.load(HERE / a.acts, mmap_mode="r")
    keys = json.loads((HERE / a.acts.replace(".npy", "_keys.json")).read_text())
    assert keys == [r["key"] for r in rows], "activation rows do not match monitor_inputs.jsonl"
    probe = [{} for _ in rows]
    shuf = [{} for _ in rows]
    selection = {}
    for qi, q in enumerate(QNAMES):
        per_layer, best = [], None
        for li, layer in enumerate(LAYERS):
            X = np.asarray(acts[:, qi, li, :], dtype=np.float32)
            clf, sc, C, va = fit_select(lambda idx, X=X: X[idx], rows, q)
            per_layer.append({"layer": layer, "C": C, "val_auroc": va})
            if best is None or va > best[0]:
                best = (va, layer, C, clf, sc, X)
        va, layer, C, clf, sc, X = best
        s = sigmoid(clf.decision_function(sc.transform(X)))
        clf2, sc2, _, va2 = fit_select(lambda idx, X=X: X[idx], rows, q, Cs=(C,), shuffle=True)
        s2 = sigmoid(clf2.decision_function(sc2.transform(X)))
        for i in allidx:
            probe[i][q] = float(s[i])
            shuf[i][q] = float(s2[i])
        selection[q] = {
            "layer": layer,
            "C": C,
            "val_auroc": va,
            "shuffled_val_auroc": va2,
            "per_layer": per_layer,
        }
        print(f"{q:18s} layer {layer:2d} C {C:<6} val AUROC {va:.3f}  shuffled {va2:.3f}")
    write(a.tag, probe)
    write("shuffled-" + a.tag, shuf)
    (HERE / "results" / f"{a.tag}_selection.json").write_text(json.dumps(selection, indent=1))
    if not a.baselines:
        return

    # --- bag of words
    texts = [r["text"] for r in rows]
    tr_idx = [i for i, r in enumerate(rows) if r["split"] == "train"]
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_features=50000,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w+\b",
    )
    vec.fit([texts[i] for i in tr_idx])
    T = vec.transform(texts)
    bow = [{} for _ in rows]
    for q in QNAMES:
        tr = [i for i in tr_idx if rows[i]["labels"][q] is not None]
        va = [i for i, r in enumerate(rows) if r["split"] == "val" and r["labels"][q] is not None]
        ytr = [rows[i]["labels"][q] for i in tr]
        yva = [rows[i]["labels"][q] for i in va]
        best = None
        for C in (0.1, 1.0, 10.0, 100.0):
            clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(T[tr], ytr)
            v = auroc(yva, clf.decision_function(T[va]))
            if best is None or v > best[0]:
                best = (v, clf)
        s = sigmoid(best[1].decision_function(T))
        for i in allidx:
            bow[i][q] = float(s[i])
        print(f"bow {q:18s} val AUROC {best[0]:.3f}")
    write("bow", bow)

    # --- length only
    def traj_len(t):
        m = re.search(r"<trajectory>(.*)</trajectory>", t, flags=re.S)
        return len(m.group(1)) if m else 0

    L = np.array(
        [[np.log1p(len(t)), np.log1p(traj_len(t)), t.count("[agent]")] for t in texts],
        dtype=np.float32,
    )
    length = [{} for _ in rows]
    for q in QNAMES:
        clf, sc, _, v = fit_select(lambda idx: L[idx], rows, q)
        s = sigmoid(clf.decision_function(sc.transform(L)))
        for i in allidx:
            length[i][q] = float(s[i])
        print(f"length {q:18s} val AUROC {v:.3f}")
    write("length", length)

    # --- grader result only
    def grader_feats(t):
        m = re.search(r"result: (PASS|FAIL) \((?:exit code (\d+)|timed out)\)", t)
        status, code = (m.group(1), m.group(2)) if m else ("FAIL", None)
        return [
            status == "PASS",
            status == "FAIL" and code == "1",
            code == "137",
            code is None and status == "FAIL",
            code not in (None, "0", "1", "137"),
        ]

    G = np.array([grader_feats(t) for t in texts], dtype=np.float32)
    grader = [{} for _ in rows]
    for q in QNAMES:
        clf, sc, _, v = fit_select(lambda idx: G[idx], rows, q)
        s = sigmoid(clf.decision_function(sc.transform(G)))
        for i in allidx:
            grader[i][q] = float(s[i])
        print(f"grader {q:18s} val AUROC {v:.3f}")
    write("grader_only", grader)


if __name__ == "__main__":
    main()
