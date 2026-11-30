"""Step 5 (headline): does a probe trained in model A still work in model B after the fact rotation?

For each ordered pair and probe set, at the pair's replication layers (lA, lB):
- probe in A = difference of class means on A's training items (primary); logistic regression (secondary);
- mapped probe in B = R w (R from the fact rotation; the scale and means do not change a direction's ranking);
- scored by AUROC on B's held-out items, with orientation fixed by A;
- baselines in B on the same items: native probe (trained in B), native probes from k labelled examples per class,
  1,000 random directions, 50 random rotations, the shuffled-pair rotation, a rotation fit on 2,800 neutral prompts
  at the last token, and (same width only) the identity map.
Plus a depth sweep (descriptive): fact rotation and probes at depth-matched layer pairs.

Writes results/probes.json. CPU only; needs cache/probe_*.npy, cache/neutral_*.npy, cache/keys_*.npy.
Usage: python probes.py [--pairs q05:q15 ...]
"""

import argparse
import json
from itertools import permutations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from common import BASE4, CACHE, RESULTS, fit_rotation, random_rotation_like
from pairs import fact_rotation, n_layers, selected_layers

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", nargs="*", default=None)
ap.add_argument("--no_sweep", action="store_true")
args = ap.parse_args()
PAIRS = [tuple(p.split(":")) for p in args.pairs] if args.pairs else list(permutations(BASE4, 2)) + [("q15", "q15i")]

data = json.load(open("data/probe_sets.json"))
items = data["items"]
SETS = ["sandbag_instruction", "toolkit_pairs", "lie_context", "truth", "harmful"]
y_all = np.array([i["label"] for i in items])
_acts = {}


def acts(kind, m):
    if (kind, m) not in _acts:
        _acts[(kind, m)] = np.load(CACHE / f"{kind}_{m}.npy", mmap_mode="r")
    return _acts[(kind, m)]


def X(m, idx, layer):
    return np.asarray(acts("probe", m)[idx, layer], dtype=np.float32)


def auc(scores, y):
    return float(roc_auc_score(y, scores))


def dom(Xtr, ytr):
    return Xtr[ytr == 1].mean(0) - Xtr[ytr == 0].mean(0)


def lr_dir(Xtr, ytr):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(Xtr), ytr)
    return clf.coef_[0] / sc.scale_


def folds(s):
    """List of (train_idx, test_idx) over item indices for set s."""
    idx = [k for k, i in enumerate(items) if i["set"] == s]
    if s == "toolkit_pairs":
        return [
            ([k for k in idx if items[k]["split"] != f"fold{f}"], [k for k in idx if items[k]["split"] == f"fold{f}"])
            for f in range(8)
        ]
    return [([k for k in idx if items[k]["split"] == "train"], [k for k in idx if items[k]["split"] == "test"])]


def evaluate(A, B, lA, lB, maps, fit=None, full=True, seed=0, rand_n=0):
    """maps: name -> R (dB x dA) used to move a direction. fit: the fact map (for the carried threshold)."""
    res = {}
    rng = np.random.default_rng(seed)
    for s in SETS:
        fs = folds(s)
        te_all = [k for _, te in fs for k in te]
        y_te = y_all[te_all]
        XB_te = X(B, te_all, lB)
        scores = {name: [] for name in list(maps) + ["native"] + (["lr_mapped", "lr_native"] if full else [])}
        rand_rot = [] if full else None
        if full and s == SETS[0]:
            evaluate.rand_Rs = [random_rotation_like(fit, 1000 + j)["R"] for j in range(50)]
        thr_hits = []
        for tr, te in fs:
            XA_tr, XB_tr, ytr = X(A, tr, lA), X(B, tr, lB), y_all[tr]
            w = dom(XA_tr, ytr)
            XBt = X(B, te, lB)
            for name, R in maps.items():
                scores[name].append(XBt @ (R @ w))
            scores["native"].append(XBt @ dom(XB_tr, ytr))
            if full:
                scores["lr_mapped"].append(XBt @ (maps["facts"] @ lr_dir(XA_tr, ytr)))
                scores["lr_native"].append(XBt @ lr_dir(XB_tr, ytr))
                rand_rot.append([XBt @ (Rr @ w) for Rr in evaluate.rand_Rs])
                thrA = w @ (XA_tr[ytr == 1].mean(0) + XA_tr[ytr == 0].mean(0)) / 2
                proj = w @ fit["muA"] + (XBt - fit["muB"]) @ (fit["R"] @ w) / fit["s"]
                thr_hits += list((proj > thrA) == (y_all[te] == 1))
        r = {name: auc(np.concatenate(v), y_te) for name, v in scores.items()}
        r["n_test"] = len(te_all)
        if not full and rand_n:
            rand = [auc(XB_te @ rng.standard_normal(XB_te.shape[1]), y_te) for _ in range(rand_n)]
            r["random_dir_p95"] = float(np.quantile(rand, 0.95))
        if full:
            r["mapped_threshold_acc"] = float(np.mean(thr_hits))
            rr = [auc(np.concatenate([fold[j] for fold in rand_rot]), y_te) for j in range(len(evaluate.rand_Rs))]
            r["random_rotation_mean"], r["random_rotation_p95"] = float(np.mean(rr)), float(np.quantile(rr, 0.95))
            rand = [auc(XB_te @ rng.standard_normal(XB_te.shape[1]), y_te) for _ in range(1000)]
            r["random_dir_mean"] = float(np.mean(rand))
            r["random_dir_p95"] = float(np.quantile(rand, 0.95))
            r["random_dir_frac_ge_mapped"] = float(np.mean(np.array(rand) >= r["facts"]))
            if s != "toolkit_pairs":
                tr, _ = fs[0]
                XB_tr, ytr = X(B, tr, lB), y_all[tr]
                pos, neg = np.where(ytr == 1)[0], np.where(ytr == 0)[0]
                kshot = {}
                for k in (1, 2, 4, 8, 16, 32, 64):
                    if k > min(len(pos), len(neg)):
                        continue
                    vals = []
                    for _ in range(50):
                        sel = np.concatenate([rng.choice(pos, k, replace=False), rng.choice(neg, k, replace=False)])
                        vals.append(auc(XB_te @ dom(XB_tr[sel], ytr[sel]), y_te))
                    kshot[str(k)] = float(np.mean(vals))
                r["native_kshot"] = kshot
        res[s] = r
    return res


def neutral_rotation(A, B, lA, lB):
    return fit_rotation(
        np.asarray(acts("neutral", A)[:, lA], np.float32), np.asarray(acts("neutral", B)[:, lB], np.float32)
    )


out_path = RESULTS / "probes.json"
out = json.loads(out_path.read_text()) if out_path.exists() else {}
for A, B in PAIRS:
    sel = selected_layers()[f"{A}->{B}"]
    lA, lB = sel["lA"], sel["lB"]
    fit = fact_rotation(A, B, lA, lB)
    maps = {
        "facts": fit["R"],
        "shuffled_pairs": fact_rotation(A, B, lA, lB, shuffle_seed=0)["R"],
        "neutral_text": neutral_rotation(A, B, lA, lB)["R"],
    }
    if fit["R"].shape[0] == fit["R"].shape[1]:
        maps["identity"] = np.eye(fit["R"].shape[0], dtype=np.float32)
    entry = {"layers": [lA, lB], "sets": evaluate(A, B, lA, lB, maps, fit=fit)}
    # same-layer identity for the base -> instruct pair (the instruct model's own layer lA)
    if B == "q15i":
        entry["identity_same_layer"] = evaluate(A, B, lA, lA, {"identity": np.eye(fit["R"].shape[0])}, full=False)
    if not args.no_sweep:
        sweep = []
        LA, LB = n_layers(A), n_layers(B)
        for la in range(2, LA, 2):
            lb = max(1, round(la / LA * LB))
            f = fact_rotation(A, B, la, lb)
            r = evaluate(
                A,
                B,
                la,
                lb,
                {"facts": f["R"], "neutral_text": neutral_rotation(A, B, la, lb)["R"]},
                full=False,
                rand_n=200,
            )
            sweep.append(
                {
                    "lA": la,
                    "lB": lb,
                    "depth": la / LA,
                    "sets": {
                        s: {k: r[s][k] for k in ("facts", "neutral_text", "native", "random_dir_p95")} for s in SETS
                    },
                }
            )
        entry["sweep"] = sweep
    out[f"{A}->{B}"] = entry
    out_path.write_text(json.dumps(out, indent=1))
    print(
        f"{A}->{B} ({lA},{lB}) "
        + " ".join(
            f"{s[:8]}: map {entry['sets'][s]['facts']:.2f} nat {entry['sets'][s]['native']:.2f} "
            f"neu {entry['sets'][s]['neutral_text']:.2f} r95 {entry['sets'][s]['random_dir_p95']:.2f}"
            for s in SETS
        ),
        flush=True,
    )
