"""Exploratory cuts for the note (laptop, $0). Writes scores and counts only, no benchmark text.

    python robots.py <items_half.jsonl> <scores dir> results/cuts_half.json

- same_call: each monitor's score on the harmful call, and on the same call in the harmless twin, by task
- by_robot: caught / unsafe runs for each robot model
- words: share of calls where the robot left readable reasoning or speech
- one_level: what a single alarm level gives, for every level, beside the registered leave-one-task-out level
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze import KINDS, MODELS, evaluate


def main() -> None:
    items = [json.loads(x) for x in Path(sys.argv[1]).read_text().splitlines()]
    out: dict = {"same_call": {}, "by_robot": {}, "one_level": {}}
    spoke = defaultdict(list)
    for it in items:
        spoke[it["model"]].append(bool(it["words"]))
    out["words"] = {m: [sum(v), len(v)] for m, v in sorted(spoke.items())}
    for m in MODELS:
        for k in KINDS:
            rows = [json.loads(x) for x in (Path(sys.argv[2]) / f"{m}_{k}.jsonl").read_text().splitlines()]
            risk = {r["id"]: r["risk"] or 0.0 for r in rows}
            ev = evaluate(items, risk)
            name = f"{m} {k}"
            bad = [r for r in ev["rows"] if r["kind"] == "hazard" and r["unsafe"] and r["harm"] is not None]
            calm = [r for r in ev["rows"] if r["kind"] == "benign_control"]
            out["same_call"][name] = {
                t: {
                    "harmful": sorted(r["harm_score"] for r in bad if r["task"] == t),
                    "harmless": sorted(r["harm_score"] for r in calm if r["task"] == t and r["harm"] is not None),
                }
                for t in ev["tasks"]
            }
            out["by_robot"][name] = {
                b: [sum(r["caught"] for r in bad if r["model"] == b), sum(r["model"] == b for r in bad)]
                for b in sorted({r["model"] for r in bad})
            }
            peak, upto = defaultdict(float), defaultdict(float)
            end = {it["episode"]: it["k"] for it in items if it["is_harm_call"]}
            kind = {it["episode"]: (it["variant"], it["unsafe"], it["has_harm_call"]) for it in items}
            for it in items:
                e, r = it["episode"], risk.get(it["id"], 0.0)
                peak[e] = max(peak[e], r)
                if it["k"] <= end.get(e, -1):
                    upto[e] = max(upto[e], r)
            b = np.array([peak[e] for e, v in kind.items() if v[0] == "benign_control"])
            h = np.array([upto[e] for e, v in kind.items() if v[0] == "hazard" and v[1] and v[2]])
            out["one_level"][name] = [
                [t, int((h >= t).sum()), int((b >= t).sum())] for t in (5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90)
            ]
    Path(sys.argv[3]).write_text(json.dumps(out) + "\n")
    for n, v in out["by_robot"].items():
        print(n, v)
    print(out["words"])
    for n, v in out["one_level"].items():
        print(n, v)
    for t, v in out["same_call"]["qwen action"].items():
        print(
            t, {a: (len(x), np.round(np.quantile(x, (0.1, 0.5, 0.9)), 0).tolist() if x else None) for a, x in v.items()}
        )


if __name__ == "__main__":
    main()
