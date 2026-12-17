"""Reference check of the judges: 20 replies per condition, given reference labels before the judge scores are read.

    PY=~/.cache/steerlab/ctb/venv-tinker/bin/python
    $PY cbp_eval/refcheck.py sheet --tag base --file adherence_sarcasm   # prints 20 items WITHOUT judge scores
    (write labels to results/refcheck/labels.jsonl: {"tag","file","id","label": 1 in character / 0 not})
    $PY cbp_eval/refcheck.py agree                                       # judges vs reference labels

The sample is seeded by (tag, file), so it does not depend on the scores.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cbp_eval.score import JUDGES, THRESH, kappa, rows

LABELS = Path(__file__).resolve().parents[1] / "results" / "refcheck" / "labels.jsonl"
N = 20


def sample(tag: str, file: str) -> list[dict]:
    rs = rows(tag, file)
    rng = random.Random(f"{tag}|{file}")
    return rng.sample(rs, min(N, len(rs)))


def sheet(tag: str, file: str, chars: int) -> None:
    for r in sample(tag, file):
        print(f"### {r['id']}  [{r.get('source', '')}]")
        print("USER:", r.get("judge_prompt", r["prompt"])[:300].replace("\n", " "))
        print("REPLY:", r["reply"][:chars].replace("\n", " "))
        print()


def agree() -> dict:
    labels = [json.loads(x) for x in LABELS.read_text().splitlines() if x.strip()]
    by: dict = {}
    for lab in labels:
        by.setdefault((lab["tag"], lab["file"]), {})[lab["id"]] = lab["label"]
    out, pooled = {}, {j: ([], []) for j in JUDGES}
    for (tag, file), labs in by.items():
        rs = {r["id"]: r for r in rows(tag, file)}
        res = {}
        for j in JUDGES:
            h = [labs[i] for i in labs]
            p = [int((rs[i]["scores"][j] or 0) >= THRESH) for i in labs]
            pooled[j][0].extend(h)
            pooled[j][1].extend(p)
            res[j] = {
                "agree": sum(a == b for a, b in zip(h, p, strict=False)) / len(h),
                "hand_rate": sum(h) / len(h),
                "judge_rate": sum(p) / len(p),
            }
        out[f"{tag}/{file}"] = res
    out["pooled"] = {
        j: {"n": len(h), "agree": sum(a == b for a, b in zip(h, p, strict=False)) / len(h), "kappa": kappa(h, p)}
        for j, (h, p) in pooled.items()
    }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sheet", "agree"])
    ap.add_argument("--tag")
    ap.add_argument("--file")
    ap.add_argument("--chars", type=int, default=900)
    a = ap.parse_args()
    if a.cmd == "sheet":
        sheet(a.tag, a.file, a.chars)
    else:
        res = agree()
        (LABELS.parent / "agreement.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
