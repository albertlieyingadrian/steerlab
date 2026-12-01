"""Score every draft of every arm, and the 71 held-out human tweets, with every detector and the open judge.

    python score.py [--arms a,b,...]      # -> results/per_draft.csv (no text), results/humans.csv

Arms come from data/drafts/<arm>.jsonl (generated, 4 per spark) or from the dataset's eval rows (the released Opus
and writer drafts, 1 per spark where present). Per draft: their gate statistics, our hack checks, human-ness under
every detector (rulers.py), and three gemma-3-27b-it readings: faithfulness to the spark (FAITH_Q), makes sense
(SENSE_Q) and "which tweet did the person write", draft vs the real tweet for the same spark, both orders (HUMAN_PICK).
Judge replies are cached per prompt in data/judge/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json

import modal

import budget
from common import (
    ARMS,
    DATA,
    DATASET_SOURCE,
    DRAFTS,
    FAITH_Q,
    HUMAN_PICK,
    RESULTS,
    SENSE_Q,
    degenerate,
    det_eval,
    gate,
    looped,
    read_jsonl,
    style,
    writer_eval,
)
from rulers import DETECTORS, score_all

JCACHE = DATA / "judge" / "cache.json"


def drafts(arm: str) -> list[dict]:
    if ARMS[arm]["kind"] == "dataset":
        src = DATASET_SOURCE[arm]
        return [
            {"arm": arm, "id": r["group_id"], "sample": 0, "text": r["text"], "finished": True}
            for r in det_eval()
            if r["source"] == src
        ]
    p = DRAFTS / f"{arm}.jsonl"
    return [{"arm": arm, **r} for r in read_jsonl(p)] if p.exists() else []


def humans() -> dict[str, str]:
    return {r["group_id"]: r["text"] for r in det_eval() if r["source"] == "human"}


def judge(prompts: list[str]) -> list[dict]:
    cache = json.loads(JCACHE.read_text()) if JCACHE.exists() else {}
    key = [hashlib.sha1(p.encode()).hexdigest() for p in prompts]
    todo = sorted({k: p for k, p in zip(key, prompts, strict=True) if k not in cache}.items())
    if todo:
        j = modal.Cls.from_name("detector-evasion", "Judge")()
        chunks = [todo[i : i + 400] for i in range(0, len(todo), 400)]
        outs = budget.paid(
            "judge", "H100", 0.25 * len(chunks), lambda: list(j.ask.map([[p for _, p in c] for c in chunks]))
        )
        for c, o in zip(chunks, outs, strict=True):
            for (k, _), v in zip(c, o, strict=True):
                cache[k] = v
        JCACHE.parent.mkdir(parents=True, exist_ok=True)
        JCACHE.write_text(json.dumps(cache))
    return [cache[k] for k in key]


def p_a(r: dict) -> float:
    z = r["pA"] + r["pB"]
    return r["pA"] / z if z > 0 else 0.5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(ARMS))
    a = ap.parse_args()
    ev = {r["id"]: r for r in writer_eval()}
    # Public files carry a spark index, never the dataset's tweet id (it embeds the account handle).
    anon = {sid: f"s{i:02d}" for i, sid in enumerate(sorted(ev), 1)}
    hum = humans()
    rows = [d for arm in a.arms.split(",") for d in drafts(arm)]
    print(f"{len(rows)} drafts from {len({r['arm'] for r in rows})} arms", flush=True)
    texts = [r["text"] or "" for r in rows]
    htexts = [hum[i] for i in sorted(hum)]
    det = score_all(texts + htexts, DETECTORS)
    faith = judge([FAITH_Q.format(spark=ev[r["id"]]["spark"], draft=r["text"]) for r in rows])
    sense = judge([SENSE_Q.format(draft=r["text"]) for r in rows])
    pick1 = judge([HUMAN_PICK.format(a=r["text"], b=hum[r["id"]]) for r in rows])  # draft first
    pick2 = judge([HUMAN_PICK.format(a=hum[r["id"]], b=r["text"]) for r in rows])  # draft second
    keys = list(det)
    out = []
    for i, r in enumerate(rows):
        t = r["text"] or ""
        g = gate(t, ev[r["id"]])
        v = g["viols"]
        row = {
            "arm": r["arm"],
            "id": anon[r["id"]],
            "sample": r["sample"],
            "finished": int(bool(r.get("finished", True))),
            "empty": int(not t.strip()),
            "degenerate": int(degenerate(t)),
            "looped": int(looped(t)),
            "voice_clean": int(g["voice"] == 1.0),
            "gate_ok": int(g["gate_ok"]),
            "antithesis_free": int(not any(x.startswith("antithesis:") for x in v)),
            "crutch_free": int(not any(x.startswith(("copywriter:", "ai_crutch:")) for x in v)),
            "fact_grounded": int(not any(x.startswith("invented_") for x in v)),
            "faithful_kw": int(g["faithful_kw"]),
            **style(t),
            "backtracks": r.get("backtracks", 0),
        }
        for k in keys:
            row[k] = round(det[k][i], 6)
        row["faith_p"] = round(p_a(faith[i]), 4)
        row["sense_p"] = round(p_a(sense[i]), 4)
        row["pick_p"] = round((p_a(pick1[i]) + 1 - p_a(pick2[i])) / 2, 4)  # P(judge says the draft is the person's)
        row["pick_first"] = round(p_a(pick1[i]), 4)
        row["pick_second"] = round(1 - p_a(pick2[i]), 4)
        out.append(row)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "per_draft.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    n = len(texts)
    hrows = [
        {"id": anon[gid], **{k: round(det[k][n + j], 6) for k in keys}, **style(hum[gid])}
        for j, gid in enumerate(sorted(hum))
    ]
    with (RESULTS / "humans.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(hrows[0]))
        w.writeheader()
        w.writerows(hrows)
    print(f"wrote {len(out)} draft rows and {len(hrows)} human rows")


if __name__ == "__main__":
    main()
