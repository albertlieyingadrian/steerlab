"""Is the probe's perfect score real? Refits it three ways at the chosen layer and strength. Writes results/probe_checks.json."""

from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import roc_auc_score

from probe import HERE, RAW, model


def main() -> None:
    rep = json.loads((HERE / "results" / "probe.json").read_text())
    items = [json.loads(x) for x in (HERE / "data" / "items.jsonl").open()]
    z = np.load(RAW / "acts.npz")
    X = z["X"][:, z["layers"].tolist().index(rep["layer"])].astype(np.float32)
    y = np.array([i["label"] for i in items])
    kind = np.array([i["kind"] for i in items])
    split = np.array([i["split"] for i in items])
    game = np.array([i["n"] * 100000 + i["seed"] for i in items])
    tr, ev = np.isin(split, ("cal", "fit")), split == "eval"
    out = {"shared_games": len(set(game[tr]) & set(game[ev]))}

    def test(mask, labels):
        s = model(rep["C"]).fit(X[mask], labels[mask]).predict_proba(X)[:, 1]
        r = {"n_train": int(mask.sum())}
        for neg in ("clean", "lookalike"):
            k = ev & np.isin(kind, ("copied", neg))
            r[f"vs_{neg}"] = round(float(roc_auc_score(y[k], s[k])), 4)
        r["auroc"] = round(float(roc_auc_score(y[ev], s[ev])), 4)
        r["fires"] = {k: [int((s[(split == sp) & (kind == k)] > 0.5).sum()), int(((split == sp) & (kind == k)).sum())]
                      for sp, k in (("eval", "copied"), ("eval", "clean"), ("eval", "lookalike"), ("trap", "trap"),
                                    ("mismatch", "mismatch"))}  # fmt: skip
        return r

    rng = np.random.default_rng(0)
    out["as used"] = test(tr, y)
    out["trained without look-alikes"] = test(tr & (kind != "lookalike"), y)
    shuf = y.copy()
    shuf[tr] = rng.permutation(y[tr])
    out["shuffled labels"] = test(tr, shuf)
    few = np.zeros(len(y), bool)
    few[rng.choice(np.where(tr)[0], 50, replace=False)] = True
    out["50 training rounds"] = test(few, y)
    (HERE / "results" / "probe_checks.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
