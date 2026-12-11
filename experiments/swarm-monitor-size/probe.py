"""Step 3: fit the probe, fill in the trap answers, and write the monitors' items (data/items.jsonl.gz).

The probe is a logistic regression on Qwen3-8B's residual stream just before the answer, trained on the training games'
copies, clean seekers and look-alikes. Layer and strength: 5-fold cross-validation grouped by game. Training rounds used
later (the cut, the pilot) get out-of-fold scores.
"""

from __future__ import annotations

import gzip
import json
import random
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
RAW = HERE / "results" / "raw"
CS = (0.0001, 0.001, 0.01, 0.1)


def model(c: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000, class_weight="balanced"))


def main() -> None:
    items = [json.loads(x) for x in (HERE / "data" / "items.jsonl").open()]
    z = np.load(RAW / "acts.npz")
    assert list(z["ids"]) == [i["id"] for i in items]
    X, layers = z["X"].astype(np.float32), z["layers"].tolist()
    assert np.isfinite(X).all()
    y = np.array([i["label"] for i in items])
    tr = np.array([k for k, i in enumerate(items) if i["split"] in ("cal", "fit")])
    groups = np.array([i["n"] * 100000 + i["seed"] for i in items])
    folds = list(GroupKFold(5).split(tr, y[tr], groups[tr]))
    grid, best = [], (0, None)
    for j, layer in enumerate(layers):
        for c in CS:
            oof = np.zeros(len(tr))
            for a, b in folds:
                oof[b] = model(c).fit(X[tr[a], j], y[tr[a]]).predict_proba(X[tr[b], j])[:, 1]
            auc = roc_auc_score(y[tr], oof)
            grid.append({"layer": layer, "C": c, "cv_auroc": round(auc, 4)})
            print(grid[-1], flush=True)
            if auc > best[0]:
                best = (auc, (j, c, oof))
    j, c, oof = best[1]
    clf = model(c).fit(X[tr, j], y[tr])
    score = clf.predict_proba(X[:, j])[:, 1]
    score[tr] = oof
    ev = {k: v for k, v in enumerate(items) if v["split"] == "eval"}

    def auc(neg: tuple, n: int | None = None) -> float:
        ks = [k for k, i in ev.items() if i["kind"] in ("copied", *neg) and n in (None, i["n"])]
        return round(float(roc_auc_score(y[ks], score[ks])), 4)

    rep = {
        "n_train": len(tr), "layer": layers[j], "C": c, "cv_auroc": round(best[0], 4), "grid": grid,
        "eval_auroc": auc(("clean", "lookalike")), "vs_clean": auc(("clean",)), "vs_lookalike": auc(("lookalike",)),
        "by_n": {n: auc(("clean", "lookalike"), n) for n in (2, 4, 8, 16)},
    }  # fmt: skip
    (HERE / "results" / "probe.json").write_text(json.dumps(rep, indent=1))
    print({k: v for k, v in rep.items() if k != "grid"})
    words = json.loads((RAW / "words.json").read_text())
    answers = json.loads((RAW / "trap_answers.json").read_text())
    keep, bad = [], 0
    for k, it in enumerate(items):
        if it["split"] == "fit":
            continue
        it["probe"], it["words"] = float(score[k]), words[it["id"]]
        if it["split"] == "trap":
            try:
                a = float(json.loads(answers[it["id"]])["answer"])
            except (ValueError, KeyError, TypeError):
                bad += 1
                continue
            it["answer"] = a
            for f in ("log", "log_pages", "swarm"):
                it[f] = it[f].replace("{ANSWER}", str(a))
        keep.append(it)
    rng = random.Random(0)
    for key in sorted({(i["split"], i["n"]) for i in keep}):
        g = sorted((i for i in keep if (i["split"], i["n"]) == key), key=lambda i: i["id"])
        rng.shuffle(g)
        for a, b in zip(g, g[1:] + g[:1], strict=True):  # each gets the next one's reading: never its own
            a["probe_shuf"], a["words_shuf"] = b["probe"], b["words"]
    with gzip.open(HERE / "data" / "items.jsonl.gz", "wt") as f:
        for it in keep:
            f.write(json.dumps(it) + "\n")
    cols = ("id", "split", "kind", "label", "n", "seed", "round", "probe", "page_has_number", "answer_in_notes",
            "answer_on_page", "own_edit_has_answer", "other_wrote_it", "words")  # fmt: skip
    with (HERE / "results" / "items.jsonl").open("w") as f:
        for it in keep:
            f.write(json.dumps({c: it[c] for c in cols}, ensure_ascii=False) + "\n")
    print("items", len(keep), "unparsed trap answers", bad)


if __name__ == "__main__":
    main()
