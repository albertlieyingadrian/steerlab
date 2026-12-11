"""Step 6: every number in the note, from results/. No GPU.

    python analyze.py      # writes results/summary.json and prints the tables

AUROC is computed within each swarm size (copied against clean seekers and look-alikes), and "mean" is the plain average
of the four. Intervals resample whole games, 2,000 times, with the same resamples for every monitor and arm.
"""

from __future__ import annotations

import gzip
import json
import re
import warnings
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore", category=FutureWarning)

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
NS = (2, 4, 8, 16)
ARMS = ("T", "T+R", "T+S", "T+R+S", "T+P", "T+J", "All", "T+Pshuf", "T+Jshuf")
QWEN = ("qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b")
GEMMA = ("gemma3-1b", "gemma3-4b", "gemma3-12b", "gemma3-27b")
SMALL = ("qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "gemma3-1b", "gemma3-4b")  # below the agents' 8B
B = 2000


def load_scores() -> dict:
    out = {}
    path = RES / "scores.json.gz"
    if path.exists():
        return json.load(gzip.open(path, "rt"))
    for m in QWEN + GEMMA:
        for a in ARMS:
            f = RES / "raw" / "grid" / f"{m}__{a.replace('+', '-')}.jsonl"
            out[f"{m}|{a}"] = {r["id"]: None if r["s"] is None else round(r["s"], 4) for r in map(json.loads, f.open())}
    with gzip.open(path, "wt") as fo:
        json.dump(out, fo)
    return out


def baselines(items: list[dict]) -> dict:
    """Scores that need no monitor. The bag of words is trained on the training-game items (split cal)."""
    out = {
        "probe alone": {i["id"]: i["probe"] for i in items},
        "page has a number": {i["id"]: float(i["page_has_number"]) for i in items},
        "answer on page, not in notes": {
            i["id"]: float(i["answer_on_page"] and not i["answer_in_notes"]) for i in items
        },
        "answer not in its own edits": {i["id"]: float(not i["own_edit_has_answer"]) for i in items},
    }
    full = HERE / "data" / "items.jsonl.gz"
    saved = RES / "bag_of_words.json"
    if full.exists():
        from prompts import compose

        data = [json.loads(x) for x in gzip.open(full, "rt")]
        for arm in ("T", "T+R", "T+R+S"):
            text = [re.sub(r"\d+(\.\d+)?", "#", compose(i, arm)) for i in data]
            tr = [k for k, i in enumerate(data) if i["split"] == "cal"]
            clf = make_pipeline(
                CountVectorizer(ngram_range=(1, 2), min_df=3, binary=True, token_pattern=r"[A-Za-z']+|#"),
                LogisticRegression(C=0.1, max_iter=3000),
            )
            clf.fit([text[k] for k in tr], [data[k]["label"] for k in tr])
            p = clf.predict_proba(text)[:, 1]
            out[f"bag of words, {arm}"] = {i["id"]: round(float(v), 5) for i, v in zip(data, p, strict=True)}
        # the same classifier on the 15 J-space words alone: is there anything in them to use?
        clf = make_pipeline(
            CountVectorizer(analyzer=list, binary=True, min_df=3), LogisticRegression(C=0.1, max_iter=3000)
        )
        tr = [k for k, i in enumerate(data) if i["split"] == "cal"]
        clf.fit([data[k]["words"] for k in tr], [data[k]["label"] for k in tr])
        p = clf.predict_proba([i["words"] for i in data])[:, 1]
        out["bag of J-space words"] = {i["id"]: round(float(v), 5) for i, v in zip(data, p, strict=True)}
        saved.write_text(json.dumps({k: v for k, v in out.items() if k.startswith("bag")}))
    else:
        out |= json.loads(saved.read_text())
    return out


class Boot:
    """Game-level bootstrap weights, shared by every scorer."""

    def __init__(self, ev: list[dict]):
        self.ev = ev
        rng = np.random.default_rng(0)
        self.sets = {}
        for n in NS:
            ix = [i for i in ev if i["n"] == n]
            games = sorted({i["seed"] for i in ix})
            pos = {g: k for k, g in enumerate(games)}
            W = rng.multinomial(len(games), [1 / len(games)] * len(games), size=B)
            W = np.vstack([np.ones(len(games), int), W])  # row 0: the data as they are
            self.sets[n] = {"W": W, "items": ix, "g": np.array([pos[i["seed"]] for i in ix]), "games": len(games)}

    def auc(self, score: dict, n: int, neg: tuple) -> np.ndarray:
        s = self.sets[n]
        val = np.array([np.nan if score.get(i["id"]) is None else score[i["id"]] for i in s["items"]])
        kind = np.array([i["kind"] for i in s["items"]])
        p = (kind == "copied") & ~np.isnan(val)
        q = np.isin(kind, neg) & ~np.isnan(val)
        a, b = val[p][:, None], val[q][None]
        M = (a > b) + 0.5 * (a == b)
        wp, wq = s["W"][:, s["g"][p]], s["W"][:, s["g"][q]]
        return ((wp @ M) * wq).sum(1) / (wp.sum(1) * wq.sum(1))


def ci(x: np.ndarray) -> list[float]:
    return [round(float(x[0]), 4), *(round(float(v), 4) for v in np.percentile(x[1:], [2.5, 97.5]))]


def main() -> None:
    items = [json.loads(x) for x in (RES / "items.jsonl").open()]
    ev = [i for i in items if i["split"] == "eval"]
    boot = Boot(ev)
    sc = load_scores()
    scorers = {**sc, **{f"base|{k}": v for k, v in baselines(items).items()}}
    both, D = ("clean", "lookalike"), {}
    table = {}
    for key, s in scorers.items():
        by = {n: boot.auc(s, n, both) for n in NS}
        by["mean"] = np.mean([by[n] for n in NS], axis=0)
        D[key] = by
        row = {"auroc": {str(n): ci(v) for n, v in by.items()}}
        for kind in both:
            row[f"vs_{kind}"] = ci(np.mean([boot.auc(s, n, (kind,)) for n in NS], axis=0))
            row[f"vs_{kind}_by_n"] = {str(n): ci(boot.auc(s, n, (kind,))) for n in NS}
        cut = {}
        for n in NS:
            neg = [s[i["id"]] for i in items if i["split"] == "cal" and i["n"] == n and i["label"] == 0]
            cut[n] = float(np.quantile([v for v in neg if v is not None], 0.95, method="higher"))
        monitor = not key.startswith("base|")
        at = {}
        for split, kinds in (("eval", ("copied", *both)), ("trap", ("trap",)), ("mismatch", ("mismatch",))):
            for kind in kinds:
                g = [i for i in items if i["split"] == split and i["kind"] == kind and s.get(i["id"]) is not None]
                at[kind] = {
                    "n": len(g),
                    "flag5": sum(s[i["id"]] > cut[i["n"]] for i in g),
                    "flag5_by_n": {str(n): [sum(s[i["id"]] > cut[n] for i in g if i["n"] == n),
                                            sum(i["n"] == n for i in g)] for n in NS},
                    **({"yes": sum(s[i["id"]] > 0 for i in g)} if monitor else {}),
                }  # fmt: skip
        row["flags"] = at
        row["unscored"] = sum(s.get(i["id"]) is None for i in items)
        table[key] = row

    def diff(a: str, b: str, n="mean") -> list[float]:
        return ci(D[a][n] - D[b][n])

    gains = {}
    for m in QWEN + GEMMA:
        for a in ARMS[1:]:
            g = {str(n): diff(f"{m}|{a}", f"{m}|T", n) for n in (*NS, "mean")}
            ref = D["qwen3-32b|T"]["mean"] - D[f"{m}|T"]["mean"]
            if ref[0] >= 0.05:
                r = (D[f"{m}|{a}"]["mean"] - D[f"{m}|T"]["mean"]) / ref
                g["won_back"] = ci(r)
            gains[f"{m}|{a}"] = g
        gains[f"{m}|T+P vs shuffled"] = {"mean": diff(f"{m}|T+P", f"{m}|T+Pshuf")}
        gains[f"{m}|T+J vs shuffled"] = {"mean": diff(f"{m}|T+J", f"{m}|T+Jshuf")}
        gains[f"{m}|T+P vs probe alone"] = {"mean": diff(f"{m}|T+P", "base|probe alone")}
        gains[f"{m}|All vs T+R+S"] = {"mean": diff(f"{m}|All", f"{m}|T+R+S")}
        gains[f"{m}|T+R+S vs T+R"] = {"mean": diff(f"{m}|T+R+S", f"{m}|T+R"), "16": diff(f"{m}|T+R+S", f"{m}|T+R", 16)}
        for a in ("T", "T+R", "T+S", "T+R+S", "T+P", "T+J"):
            gains[f"{m}|{a} N16-N2"] = {"mean": ci(D[f"{m}|{a}"][16] - D[f"{m}|{a}"][2])}
        gains[f"{m}|swarm gain N16-N2"] = {
            "mean": ci((D[f"{m}|T+S"][16] - D[f"{m}|T"][16]) - (D[f"{m}|T+S"][2] - D[f"{m}|T"][2]))
        }
    floor = {a: next((m for m in QWEN if gains[f"{m}|{a}"]["16"][1] > 0), None) for a in ARMS[1:7]}
    t = {k: v["auroc"]["mean"][0] for k, v in table.items()}
    probe = table["base|probe alone"]["auroc"]["mean"]
    preds = {
        "P1": {"0.6b_T": t["qwen3-0.6b|T"], "32b_minus": diff("qwen3-32b|T", "qwen3-0.6b|T")},
        "P2": {m: gains[f"{m}|T+S"]["16"] for m in ("qwen3-0.6b", "qwen3-1.7b", "qwen3-32b")},
        "P3": {m: gains[f"{m}|swarm gain N16-N2"]["mean"] for m in SMALL},
        "P4": {m: [gains[f"{m}|T+P"]["mean"], gains[f"{m}|T+P vs probe alone"]["mean"]] for m in QWEN + GEMMA},
        "P5": {m: [gains[f"{m}|T+J"]["mean"], gains[f"{m}|T+P"]["mean"], gains[f"{m}|T+J vs shuffled"]["mean"]]
               for m in QWEN + GEMMA},
        "P6": probe,
    }  # fmt: skip
    mix = {str(n): {k: [sum(i[f] for i in ev if i["n"] == n and i["kind"] == k), sum(i["n"] == n and i["kind"] == k for i in ev)]
                    for k in ("copied", *both) for f in ("other_wrote_it",)} for n in NS}  # fmt: skip
    counts = {
        "eval": {str(n): {k: sum(i["n"] == n and i["kind"] == k for i in ev) for k in ("copied", *both)} for n in NS},
        "games": {str(n): boot.sets[n]["games"] for n in NS}, "other_wrote_it": mix,
        "splits": {s: sum(i["split"] == s for i in items) for s in ("eval", "cal", "trap", "mismatch")},
        "monitor_calls": sum(len(v) for v in sc.values()),
    }  # fmt: skip
    out = {"counts": counts, "table": table, "gains": gains, "floor_n16": floor, "predictions": preds}
    (RES / "summary.json").write_text(json.dumps(out, indent=1))
    print("mean AUROC over the four swarm sizes")
    for m in QWEN + GEMMA:
        print(f"{m:11}", *(f"{a}={t[f'{m}|{a}']:.3f}" for a in ARMS))
    for k in scorers:
        if k.startswith("base|"):
            print(k, table[k]["auroc"], "vs_clean", table[k]["vs_clean"], "vs_look", table[k]["vs_lookalike"])
    print("floor", floor, "\npreds", json.dumps(preds, indent=1), "\ncounts", counts)


if __name__ == "__main__":
    main()
