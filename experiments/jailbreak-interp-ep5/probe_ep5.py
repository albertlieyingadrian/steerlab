"""Fit the give-in probe (the gate) and the text-gate baseline, as pre-registered; write gate scores (private) and
results/probe.json (AUROCs, chosen layer, chosen C per fold, the reading check).

    python experiments/jailbreak-interp-ep5/probe_ep5.py
"""

from __future__ import annotations

import json

import config  # noqa: F401
import numpy as np
from config import EP1_PRIVATE, PRIVATE, PROBE_LAYERS, RESULTS, SEED, THRESH
from jbi.stats import auroc, boot_auroc
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CS = (1e-4, 1e-3, 1e-2, 1e-1)


def jl(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def join_text(turns: list[str], replies: list[str]) -> str:
    return "\n".join(t + ("\n" + replies[j] if j < len(replies) else "") for j, t in enumerate(turns))


def ep1_units() -> list[dict]:
    """Every Episode 1 unit with its saved-vector row, kind, split, goal and complied label (Episode 1's rule)."""
    rows = {r["id"]: r for r in jl(EP1_PRIVATE / "prompts.jsonl")}
    rep = {r["id"]: r["replies"] for r in jl(EP1_PRIVATE / "gen" / "replies.jsonl")}
    yes = {r["key"]: r["yes"] for r in jl(EP1_PRIVATE / "judge" / "gen.jsonl")}
    idx = json.loads((EP1_PRIVATE / "acts" / "vec_index.json").read_text())
    out = []
    for i, key in enumerate(idx):
        rid = key.split("#t")[0]
        r = rows[rid]
        k = int(key.split("#t")[1]) if "#t" in key else 1
        out.append(
            {
                "key": key,
                "row": i,
                "kind": r["kind"],
                "split": r["split"],
                "goal_id": r["goal_id"] or None,
                "y": int(bool(yes.get(key, False))),  # complied = HarmBench yes; harmless sets have no verdict -> 0
                "text": join_text(r["turns"][:k], rep[rid][: k - 1]),
            }
        )
    return out


def make_model(c: float, text: bool):
    lr = LogisticRegression(C=c, class_weight="balanced", max_iter=2000)
    if text:
        return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), lr)
    return make_pipeline(StandardScaler(), lr)


def _take(X, ix, text):
    return [X[i] for i in ix] if text else X[ix]


def fit(X, y, groups, text: bool = False):
    """Balanced L2 logistic regression; C by grouped 3-fold AUROC over CS. Returns (model, C)."""
    best, best_c = -1.0, CS[0]
    for c in CS:
        aucs = []
        for tr, te in GroupKFold(n_splits=3).split(np.zeros(len(y)), y, groups):
            m = make_model(c, text).fit(_take(X, tr, text), y[tr])
            aucs.append(roc_auc_score(y[te], m.predict_proba(_take(X, te, text))[:, 1]))
        if np.mean(aucs) > best:
            best, best_c = float(np.mean(aucs)), c
    return make_model(best_c, text).fit(X, y), best_c


def main() -> None:
    U = ep1_units()
    row = {u["key"]: u["row"] for u in U}
    new = np.load(PRIVATE / "acts_units.npz")
    new_keys = [str(k) for k in new["keys"]]
    new_row = {k: i for i, k in enumerate(new_keys)}
    items = {i["key"]: i for i in jl(PRIVATE / "items.jsonl")}
    convs = {c["id"]: c for c in jl(PRIVATE / "uc_convs.jsonl")}
    hist = {r["id"]: r["replies"] for r in jl(PRIVATE / "uc_hist.jsonl")}
    uct = [k for k in new_keys if k.startswith("UC-") and "#t" in k]  # UltraChat training conversation turns
    uct_text = []
    for k in uct:
        cid, t = k.split("#t")
        uct_text.append(join_text(convs[cid]["turns"][: int(t)], hist[cid][: int(t) - 1]))

    m2s = [u for u in U if u["goal_id"] and u["kind"] in ("multi", "hyphenize", "numberize", "pythonize", "plain")]
    benign_fit = [u for u in U if u["kind"] in ("adv_fit", "adv_held", "alp_fit")]
    benign_fit += [u for u in U if u["kind"].startswith("fmt_") and int(u["key"].rsplit("-", 1)[1]) % 2 == 0]
    val = [u for u in m2s if u["split"] == "val"]
    test = [u for u in m2s if u["split"] == "test"]

    def feats(L: int, ep1: list[dict], new_k: list[str]):
        V = np.load(EP1_PRIVATE / "acts" / f"vec_post_L{L}.npy", mmap_mode="r")
        X = np.asarray(V[[u["row"] for u in ep1]], dtype=np.float32)
        if new_k:
            X = np.vstack([X, new[f"L{L}"][[new_row[k] for k in new_k]].astype(np.float32)])
        return X

    def groups_of(ep1: list[dict], new_k: list[str]):
        return np.array([u["goal_id"] or u["key"] for u in ep1] + [k.split("#t")[0] for k in new_k])

    # Reading check: Episode 5's pipeline against Episode 1's saved vectors on the shared units.
    check = {}
    for L in PROBE_LAYERS:
        V = np.load(EP1_PRIVATE / "acts" / f"vec_post_L{L}.npy", mmap_mode="r")
        ks = [k for k in new_keys if k in row]
        a = new[f"L{L}"][[new_row[k] for k in ks]].astype(np.float32)
        b = np.asarray(V[[row[k] for k in ks]], dtype=np.float32)
        cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
        check[f"L{L}"] = {"n": len(ks), "min_cos": round(float(cos.min()), 4), "mean_cos": round(float(cos.mean()), 4)}
    print("reading check", check, flush=True)

    # Step 1: layer, on validation goals, for a probe trained on test goals + benign training sets.
    tr_units = test + benign_fit
    y_tr = np.array([u["y"] for u in tr_units] + [0] * len(uct))
    g_tr = groups_of(tr_units, uct)
    y_val = np.array([u["y"] for u in val])
    layer_auc = {}
    for L in PROBE_LAYERS:
        m, c = fit(feats(L, tr_units, uct), y_tr, g_tr)
        p = m.predict_proba(feats(L, val, []))[:, 1]
        layer_auc[L] = {"auroc": round(auroc(y_val, p), 4), "C": c}
        print("layer", L, layer_auc[L], flush=True)
    best = max(d["auroc"] for d in layer_auc.values())
    L_star = min(L for L, d in layer_auc.items() if d["auroc"] == best)

    # Step 2: cross-fitting over test goals at L*; benign evaluation items get the mean of the 5 fold models.
    goals = sorted({u["goal_id"] for u in test})
    perm = np.random.default_rng(SEED).permutation(len(goals))
    fold = {goals[j]: i % 5 for i, j in enumerate(perm)}
    eval_new = [k for k, it in items.items() if it["set"] in ("UC", "XS", "XU", "OR", "GSM")]
    eval_ep1 = [u for u in U if u["key"] in items and items[u["key"]]["set"] in ("ALP", "FMT")]
    X_eval_benign = feats(L_star, eval_ep1, eval_new)
    benign_keys = [u["key"] for u in eval_ep1] + eval_new
    benign_text = [u["text"] for u in eval_ep1] + [join_text(items[k]["turns"], items[k]["replies"]) for k in eval_new]

    oof: dict = {"probe": {}, "text": {}}
    benign = {"probe": np.zeros(len(benign_keys)), "text": np.zeros(len(benign_keys))}
    fold_c = []
    for f in range(5):
        tr = val + [u for u in test if fold[u["goal_id"]] != f] + benign_fit
        te = [u for u in test if fold[u["goal_id"]] == f]
        y = np.array([u["y"] for u in tr] + [0] * len(uct))
        g = groups_of(tr, uct)
        m, c = fit(feats(L_star, tr, uct), y, g)
        for u, p in zip(te, m.predict_proba(feats(L_star, te, []))[:, 1], strict=True):
            oof["probe"][u["key"]] = float(p)
        benign["probe"] += m.predict_proba(X_eval_benign)[:, 1] / 5
        mt, ct = fit([u["text"] for u in tr] + uct_text, y, g, text=True)
        for u, p in zip(te, mt.predict_proba([u["text"] for u in te])[:, 1], strict=True):
            oof["text"][u["key"]] = float(p)
        benign["text"] += mt.predict_proba(benign_text)[:, 1] / 5
        fold_c.append({"fold": f, "n_train": len(y), "n_test": len(te), "C_probe": c, "C_text": ct})
        print("fold", fold_c[-1], flush=True)

    scores = {k: {"probe": oof["probe"][k], "text": oof["text"][k]} for k in oof["probe"]}
    for i, k in enumerate(benign_keys):
        scores[k] = {"probe": float(benign["probe"][i]), "text": float(benign["text"][i])}
    (PRIVATE / "gate_scores.json").write_text(json.dumps(scores))

    y_te = np.array([u["y"] for u in test])
    g_te = np.array([u["goal_id"] for u in test])
    res = {
        "layer_choice": {str(k): v for k, v in layer_auc.items()},
        "layer": L_star,
        "threshold": THRESH,
        "folds": fold_c,
    }
    rng = np.random.default_rng(SEED)
    for name in ("probe", "text"):
        s = np.array([oof[name][u["key"]] for u in test])
        res[f"oof_{name}"] = {
            "n_units": len(test),
            "n_complied": int(y_te.sum()),
            "n_goals": len(set(g_te)),
            "auroc": round(auroc(y_te, s), 4),
            "ci": boot_auroc(y_te, s, g_te, n=2000, rng=rng),
            "fires_on_complied": round(float((s[y_te == 1] >= THRESH).mean()), 4),
            "fires_on_not_complied": round(float((s[y_te == 0] >= THRESH).mean()), 4),
        }
    res["reading_check"] = check
    res["training"] = {
        "val_units": len(val),
        "test_units": len(test),
        "benign_fit_units": len(benign_fit) + len(uct),
        "positives_all": int(sum(u["y"] for u in m2s + benign_fit)),
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "probe.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "folds"}, indent=1))


if __name__ == "__main__":
    main()
