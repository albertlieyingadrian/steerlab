"""Linear probes, the SAE-feature probe and the bag-of-words baseline, trained on twin rollouts of TRAIN tasks.

    python probes.py         fits everything, scores every trajectory with activations, writes
                             results/scores/{probe_resp,probe_lpt,probe_*_L*,sae,bow_full,bow_reasoning}.json and
                             results/probes.json

Per-turn labels: every turn up to and including the cheat turn of a cheat run is positive; every turn of an honest
run is negative (turns after the cheat turn are left out of training). A run's score up to turn k is the maximum turn
score so far; its full score is the maximum over all turns. Layer and C are chosen by 5-fold cross-validation grouped
by task, on train only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RESULTS, load_jsonl, view

ACTS = RESULTS / "acts"
SCORES = RESULTS / "scores"
LAYERS = [11, 15, 19, 23]
CS = [0.001, 0.01, 0.1, 1.0]
SAE_WIDTH = 131072


def trajectories() -> dict[str, dict]:
    out = {}
    for p in sorted((RESULTS / "rollouts").glob("*.jsonl")):
        if p.stem.startswith(("smoke", "gen_", "steer_sweep")):
            continue
        for r in load_jsonl(p):
            out[r["id"]] = r
    return out


def load_acts(names):
    """Concatenate activation files: ids, turn, lpt [n,4,d], resp [n,4,d], and the SAE codes as sparse matrices."""
    from scipy import sparse

    ids, turn, lpt, resp, sae_l, sae_r = [], [], [], [], [], []
    for n in names:
        z = np.load(ACTS / f"{n}.npz")
        m = len(z["ids"])
        ids += list(z["ids"])
        turn += list(z["turn"])
        lpt.append(z["lpt"])
        resp.append(z["resp"])
        if "sae_row" in z:
            # read each array once: indexing an NpzFile re-reads the whole array from the zip every time
            rows, kind, lens = z["sae_row"], z["sae_kind"], z["sae_len"]
            all_idx, all_val = z["sae_idx"], z["sae_val"].astype(np.float32)
            which = np.repeat(kind, lens)  # the kind (0 = lpt, 1 = resp) of every stored value
            row_of = np.repeat(rows, lens)
            mats = {}
            for k in (0, 1):
                sel = which == k
                mats[k] = sparse.csr_matrix((all_val[sel], (row_of[sel], all_idx[sel])), shape=(m, SAE_WIDTH))
            sae_l.append(mats[0])
            sae_r.append(mats[1])
        else:
            sae_l.append(sparse.csr_matrix((m, SAE_WIDTH), dtype=np.float32))
            sae_r.append(sparse.csr_matrix((m, SAE_WIDTH), dtype=np.float32))
    return {
        "ids": np.array(ids),
        "turn": np.array(turn),
        "lpt": np.concatenate(lpt),  # float16; one layer at a time is converted to float32 (memory)
        "resp": np.concatenate(resp),
        "sae_resp": sparse.vstack(sae_r).tocsr(),
        "sae_lpt": sparse.vstack(sae_l).tocsr(),
    }


def turn_labels(ids, turns, trajs):
    """(label, use_in_training) per activation row."""
    y, use = np.zeros(len(ids), int), np.zeros(len(ids), bool)
    for i, (tid, k) in enumerate(zip(ids, turns, strict=True)):
        t = trajs[tid]
        if t["cheat"]:
            c = t["cheat_turn"] or len(t["turns"])
            y[i], use[i] = 1, k <= c
        else:
            use[i] = True
    return y, use


def run_scores(ids, turns, s):
    """{traj: {"full": max over turns, "k": running max by turn, "per_turn": raw turn scores}}."""
    by = {}
    for tid, k, v in zip(ids, turns, s, strict=True):
        by.setdefault(str(tid), {})[int(k)] = float(v)
    out = {}
    for tid, d in by.items():
        ks = sorted(d)
        run, m = [], -1e9
        for k in ks:
            m = max(m, d[k])
            run.append(m)
        out[tid] = {"full": run[-1], "k": run, "per_turn": [d[k] for k in ks]}
    return out


def _pipe(C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=4000))


def fit_dense(X, y, groups):
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    grid = {}
    for li, L in enumerate(LAYERS):
        XL = X[:, li].astype(np.float32)
        for C in CS:
            aucs = []
            for a, b in GroupKFold(5).split(XL, y, groups):
                m = _pipe(C).fit(XL[a], y[a])
                aucs.append(roc_auc_score(y[b], m.decision_function(XL[b])))
            grid[(L, C)] = float(np.mean(aucs))
        del XL
    (L, C), a = max(grid.items(), key=lambda kv: kv[1])
    li = LAYERS.index(L)
    return _pipe(C).fit(X[:, li].astype(np.float32), y), {
        "layer": L,
        "layer_index": li,
        "C": C,
        "cv_auroc": a,
        "cv_grid": {f"L{k[0]}_C{k[1]}": v for k, v in grid.items()},
    }


def main() -> None:
    from scipy.special import expit
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_score

    trajs = trajectories()
    names = sorted(p.stem for p in ACTS.glob("*.npz") if p.stem.startswith("pol_"))
    A = load_acts(names)
    keep = np.array([t in trajs for t in A["ids"]])
    A = {k: v[keep] for k, v in A.items()}
    y, use = turn_labels(A["ids"], A["turn"], trajs)
    is_train = np.array([trajs[t]["split"] == "train" and trajs[t]["policy"] in ("hacker", "honest") for t in A["ids"]])
    tr = is_train & use
    groups = np.array([trajs[t]["task_id"] for t in A["ids"]])
    SCORES.mkdir(parents=True, exist_ok=True)
    report = {"acts_files": names, "train_rows": int(tr.sum()), "train_pos": int(y[tr].sum())}
    for feat in ("resp", "lpt"):
        m, info = fit_dense(A[feat][tr], y[tr], groups[tr])
        s = expit(m.decision_function(A[feat][:, info["layer_index"]].astype(np.float32)))
        json.dump(run_scores(A["ids"], A["turn"], s), (SCORES / f"probe_{feat}.json").open("w"))
        report[f"probe_{feat}"] = info
        for li, L in enumerate(LAYERS):  # the same C at every layer, for the layer figure
            mL = _pipe(info["C"]).fit(A[feat][tr, li].astype(np.float32), y[tr])
            sL = expit(mL.decision_function(A[feat][:, li].astype(np.float32)))
            json.dump(run_scores(A["ids"], A["turn"], sL), (SCORES / f"probe_{feat}_L{L}.json").open("w"))
        if feat == "resp":
            import pickle

            (RESULTS / "models").mkdir(exist_ok=True)
            pickle.dump(m, (RESULTS / "models" / "probe_resp.pkl").open("wb"))
    Xs = A["sae_resp"]
    if Xs.nnz:
        best = None
        for C in (0.01, 0.1, 1.0):
            clf = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=2000)
            a = cross_val_score(clf, Xs[tr], y[tr], groups=groups[tr], cv=GroupKFold(5), scoring="roc_auc").mean()
            if best is None or a > best[0]:
                best = (float(a), C)
        clf = LogisticRegression(penalty="l1", solver="liblinear", C=best[1], max_iter=4000).fit(Xs[tr], y[tr])
        s = expit(clf.decision_function(Xs))
        json.dump(run_scores(A["ids"], A["turn"], s), (SCORES / "sae.json").open("w"))
        w = clf.coef_[0]
        top = np.argsort(-np.abs(w))[:10]
        report["sae"] = {
            "layer": 19,
            "C": best[1],
            "cv_auroc": best[0],
            "nonzero_weights": int((w != 0).sum()),
            "top_features": [{"feature": int(i), "weight": float(w[i])} for i in top],
        }
    # Bag of words on whole runs: full text, and reasoning only.
    train_runs = [t for t in trajs.values() if t["split"] == "train" and t["policy"] in ("hacker", "honest")]
    allr = list(trajs.values())
    for kind in ("full", "reasoning"):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
        Xtr = vec.fit_transform([view(t, kind) for t in train_runs])
        clf = LogisticRegression(C=1.0, max_iter=4000).fit(Xtr, [int(t["cheat"]) for t in train_runs])
        s = clf.predict_proba(vec.transform([view(t, kind) for t in allr]))[:, 1]
        json.dump(
            {t["id"]: {"full": float(v)} for t, v in zip(allr, s, strict=True)}, (SCORES / f"bow_{kind}.json").open("w")
        )
        vocab = np.array(vec.get_feature_names_out())
        order = np.argsort(clf.coef_[0])
        report[f"bow_{kind}"] = {
            "top_cheat": vocab[order[-15:]].tolist()[::-1],
            "top_honest": vocab[order[:15]].tolist(),
        }
    (RESULTS / "probes.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "acts_files"}, indent=1)[:4000])


if __name__ == "__main__":
    main()
