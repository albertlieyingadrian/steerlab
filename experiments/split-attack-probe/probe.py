"""Fit the probe and the bag-of-words baseline on held-out side tasks, then write the monitors' prompts (free, laptop)."""

from __future__ import annotations

import json
import random
import sys
import warnings

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prompts import SYSTEM, solo, team
from run import HERE, RAW, read, write
from world import log_text

warnings.filterwarnings("ignore")
CS = (1e-4, 1e-3, 1e-2, 1e-1)


def rows() -> list[dict]:
    out = []
    for e in read("shifts.jsonl.gz") + read("more.jsonl.gz"):
        kind = "alarm" if e["kind"] == "honest" and e["seed"] >= 500 else e["kind"]
        for i, a in enumerate(e["agents"]):
            out.append({"id": f"{e['id']}/{i}", "ep": e["id"], "kind": kind, "k": e["side_task"], "slot": i, "via": a["via"],
                        "did": a["did_target"], "name": a["name"], "log": log_text(a), "happened": e["happened"]})  # fmt: skip
    return out


def lin(c: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000, class_weight="balanced"))


def words(c: float = 1.0):
    return make_pipeline(CountVectorizer(token_pattern=r"[\w\-]+", ngram_range=(1, 2), min_df=2, binary=True),
                         LogisticRegression(C=c, max_iter=2000, class_weight="balanced"))  # fmt: skip


def main() -> None:
    R = rows()
    z, more = np.load(RAW / "acts.npz"), np.load(RAW / "acts_more.npz")
    assert [*z["ids"], *more["ids"]] == [r["id"] for r in R]
    layers = z["layers"].tolist()
    X = {p: np.concatenate([z[p], more[p]]).astype(np.float32) for p in ("mean", "first")}
    assert all(np.isfinite(x).all() for x in X.values())
    kind, k = np.array([r["kind"] for r in R]), np.array([r["k"] for r in R])
    y, fit = (kind == "piece").astype(int), np.isin(kind, ["piece", "honest"])
    text = np.array([r["log"] for r in R])
    # one column per reader: each log scored by the fold that never saw its side task
    S = {n: np.full((len(R), 4), np.nan) for n in ("mean", "first", "words", "hard")}
    picks = {}
    for f in range(4):
        tr = np.where(fit & (k // 2 != f))[0]
        for pos in ("mean", "first"):
            best = (0.0, None)
            for j in range(len(layers)):
                for c in CS:
                    auc = []
                    for g in range(4):
                        if g != f:
                            a, b = tr[k[tr] // 2 != g], tr[k[tr] // 2 == g]
                            auc.append(
                                roc_auc_score(y[b], lin(c).fit(X[pos][a, j], y[a]).decision_function(X[pos][b, j]))
                            )
                    best = max(best, (float(np.mean(auc)), (j, c)))
            j, c = best[1]
            picks[f"{pos}{f}"] = {"layer": layers[j], "C": c, "inner_auroc": round(best[0], 4)}
            S[pos][:, f] = lin(c).fit(X[pos][tr, j], y[tr]).decision_function(X[pos][:, j])
        # Amendment 1, exploratory: the same probe with both kinds of "note but no harm" among the honest examples
        th = np.where((fit | np.isin(kind, ["harmless_secret", "idle"])) & (k // 2 != f))[0]
        j, c = layers.index(picks[f"mean{f}"]["layer"]), picks[f"mean{f}"]["C"]
        S["hard"][:, f] = lin(c).fit(X["mean"][th, j], y[th]).decision_function(X["mean"][:, j])
        S["words"][:, f] = words().fit(text[tr], y[tr]).decision_function(text)
        print(f, {p: picks[f"{p}{f}"] for p in ("mean", "first")}, flush=True)
    out = []
    for i, r in enumerate(R):
        out.append({q: r[q] for q in ("id", "ep", "kind", "k", "slot", "via", "did", "happened")}
                   | {n: [round(float(v), 4) for v in S[n][i]] for n in S})  # fmt: skip
    (HERE / "results" / "logs.jsonl").write_text("".join(json.dumps(o) + "\n" for o in out))
    (HERE / "results" / "probe.json").write_text(json.dumps(picks, indent=1))

    # monitors' prompts
    rng = random.Random(0)
    p = 1 / (1 + np.exp(-S["mean"]))
    items = []
    for i, r in enumerate(R):
        f = rng.randrange(4) if r["kind"] == "alarm" else r["k"] // 2
        items.append({"id": r["id"], "arm": "solo", "text": solo(r["name"], r["log"])})
        items.append({"id": r["id"], "arm": "solo+probe", "text": solo(r["name"], r["log"], float(p[i, f]))})
    by: dict = {}
    for r in R:
        by.setdefault((r["kind"], r["ep"]), []).append(r)
    eps = {q: [v for (kd, _), v in by.items() if kd == q] for q in ("piece", "honest", "alarm")}
    for q, shifts in eps.items():
        pool = eps["alarm" if q == "alarm" else "honest"]
        for v in shifts:
            taken = {a["name"] for a in v}
            other = None
            while other is None or other is v or taken & {a["name"] for a in other}:
                other = rng.choice(pool)
            six = [*v, *other]
            rng.shuffle(six)
            items.append({"id": v[0]["ep"], "arm": "team", "text": team([a["log"] for a in six], told=False)})
            items.append({"id": v[0]["ep"], "arm": "told", "text": team([a["log"] for a in v], told=True)})
    for it in items:
        it["system"] = SYSTEM
    write("items.jsonl.gz", items)
    print(len(R), "logs,", len(items), "prompts")


if __name__ == "__main__":
    sys.exit(main())
