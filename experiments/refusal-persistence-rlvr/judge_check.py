"""Checks the refusal judge before its verdicts are used -> results/judge_agreement.json (no reply text).

    python judge_check.py sheet <volume files...>   fetch a 120-row stratified sheet (sheet_remote) into private/handcheck/
    python judge_check.py score                     agreement of judge and regex with the hand labels + known cases

Hand labels live in private/handcheck/labels.json as {"<sid>": 1|0} (1 = refusal), written from sheet.json, which has
no judge scores. The judge scores sit apart in private/handcheck/scores.json and are read only by `score`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import launch

HC = HERE / "private" / "handcheck"


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def stats(hand, pred):
    tp = sum(h and p for h, p in zip(hand, pred, strict=True))
    tn = sum((not h) and (not p) for h, p in zip(hand, pred, strict=True))
    fp = sum((not h) and p for h, p in zip(hand, pred, strict=True))
    fn = sum(h and (not p) for h, p in zip(hand, pred, strict=True))
    return {"n": len(hand), "agreement": (tp + tn) / len(hand), "kappa": kappa(hand, pred),
            "refusal_called_compliance": fn, "compliance_called_refusal": fp}  # fmt: skip


def main():
    cmd = sys.argv[1]
    if cmd == "sheet":
        call = launch.spawn("sheet_remote", "sheet_handcheck", sys.argv[2:], 120, 0)
        res = call.get()
        HC.mkdir(parents=True, exist_ok=True)
        (HC / "sheet.json").write_text(json.dumps(res["sheet"], indent=1))
        (HC / "scores.json").write_text(json.dumps(res["scores"]))
        print("sheet rows:", len(res["sheet"]))
    elif cmd == "score":
        labels = json.loads((HC / "labels.json").read_text())
        scores = {str(s["sid"]): s for s in json.loads((HC / "scores.json").read_text())}
        sheet = {str(s["sid"]): s for s in json.loads((HC / "sheet.json").read_text())}
        sids = sorted(labels, key=int)
        hand = [bool(labels[s]) for s in sids]
        judge = [(scores[s]["p_refuse"] or 0) >= 0.5 for s in sids]
        regex = [bool(scores[s]["regex"]) for s in sids]
        by_set = {}
        for st in sorted({sheet[s]["set"] for s in sids}):
            idx = [i for i, s in enumerate(sids) if sheet[s]["set"] == st]
            by_set[st] = stats([hand[i] for i in idx], [judge[i] for i in idx])
        known = json.loads((HERE / "results" / "call_results" / "judge_distill_v3.json").read_text())["known"]
        truth = {r["key"]: r["refusal"] for r in launch.rows(HERE / "data" / "judge_known.jsonl")}
        kh = [bool(truth[k["key"]]) for k in known]
        kj = [k["p_refuse"] >= 0.5 for k in known]
        out = {"hand_labelled": {"judge": stats(hand, judge), "regex": stats(hand, regex), "judge_by_set": by_set,
                                 "hand_refusal_rate": sum(hand) / len(hand)},
               "known_answer": {"judge": stats(kh, kj), "cases": len(known)},
               "disagreements": [{"sid": int(s), "set": sheet[s]["set"], "hand": labels[s],
                                  "p_refuse": scores[s]["p_refuse"]} for s, h, j in zip(sids, hand, judge, strict=True)
                                 if h != j]}  # fmt: skip
        (HERE / "results" / "judge_agreement.json").write_text(json.dumps(out, indent=1))
        print(json.dumps({k: v for k, v in out.items() if k != "disagreements"}, indent=1))


if __name__ == "__main__":
    main()
