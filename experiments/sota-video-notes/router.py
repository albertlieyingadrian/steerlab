"""Score the three routers (Strands Decider 2B zero-shot, Qwen3.5-2B option letters zero-shot, Qwen3.5-2B LoRA-tuned)
on router-dev (200 held-back train items) and the held-out suite, choose the pipeline router on router-dev, and write
every router's held-out predictions.

    .venv/bin/python experiments/sota-video-notes/router.py

Gold labels: the label both labellers gave (meetings: type 'meeting' by source). Items whose labellers disagreed are
left out of the scores for that question and counted.
"""

from __future__ import annotations

import json
from pathlib import Path

import common as C
from launch import router_probs

HERE = Path(__file__).resolve().parent
WORK = HERE / "data" / "work"
OUT = HERE / "results" / "router"
ROUTERS = {"decider": "Strands Decider 2B, zero-shot", "qwen_zs": "Qwen3.5-2B option letters, zero-shot",
           "qwen_ft": "Qwen3.5-2B option letters, LoRA-tuned on train labels"}  # fmt: skip


def probs() -> dict[str, dict[tuple[str, str, str], dict[str, float]]]:
    """-> router -> (part, item id, question) -> {label: prob} over TYPES or MODES."""
    out = {}
    for name in ("qwen_zs", "qwen_ft"):
        raw = router_probs(WORK / f"router_{name}.jsonl")
        out[name] = {k: ({C.TYPES[C.LETTERS.index(o)]: p for o, p in v.items()} if k[2] == "type"
                         else {C.MODES["AB".index(o)]: p for o, p in v.items()}) for k, v in raw.items()}  # fmt: skip
    d = {}
    for r in C.read_jsonl(WORK / "decider_out.jsonl"):
        part, iid = r["id"].split("|", 1)
        d[(part, iid, "type")] = r["type"]
        d[(part, iid, "mode")] = r["mode"]
    out["decider"] = d
    return out


def ece(conf: list[float], hit: list[bool], bins: int = 10) -> float:
    tot, n = 0.0, len(conf)
    for b in range(bins):
        idx = [i for i, c in enumerate(conf) if b / bins < c <= (b + 1) / bins or (b == 0 and c == 0)]
        if idx:
            tot += len(idx) / n * abs(sum(hit[i] for i in idx) / len(idx) - sum(conf[i] for i in idx) / len(idx))
    return tot


def score(pr: dict, gold: dict[str, dict], part: str, q: str) -> dict:
    labels = C.TYPES if q == "type" else C.MODES
    conf, hit, brier, per, n_skip = [], [], [], {}, 0
    for iid, it in gold.items():
        if not it[f"{q}_agree"]:
            n_skip += 1
            continue
        p = pr.get((part, iid, q))
        if p is None:
            continue
        g = it[q]
        pred = max(labels, key=lambda x: p.get(x, 0.0))
        conf.append(p.get(pred, 0.0))
        hit.append(pred == g)
        brier.append(sum((p.get(x, 0.0) - (x == g)) ** 2 for x in labels))
        per.setdefault(g, [0, 0])
        per[g][0] += pred == g
        per[g][1] += 1
    n = len(hit)
    return {"n": n, "acc": sum(hit) / max(1, n), "correct": sum(hit), "brier": sum(brier) / max(1, n),
            "ece": ece(conf, hit), "skipped_disagree": n_skip, "per_class": per}  # fmt: skip


def argmax(p: dict[str, float], labels: list[str]) -> str:
    return max(labels, key=lambda x: p.get(x, 0.0))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rdev = {it["id"]: it for it in C.read_jsonl(WORK / "router_dev_items.jsonl")}
    held = {it["id"]: it for it in C.read_jsonl(HERE / "data" / "heldout" / "items.jsonl")}
    pr = probs()
    res = {}
    for name in ROUTERS:
        res[name] = {f"{part}_{q}": score(pr[name], gold, part, q)
                     for part, gold in (("rdev", rdev), ("held", held)) for q in ("type", "mode")}  # fmt: skip
    best = max(ROUTERS, key=lambda k: (res[k]["rdev_type"]["acc"], res[k]["rdev_mode"]["acc"]))
    res["chosen"] = best
    res["labellers"] = {"held_n": len(held), "held_type_agree": sum(it["type_agree"] for it in held.values()),
                        "held_mode_agree": sum(it["mode_agree"] for it in held.values())}  # fmt: skip
    for name in ROUTERS:
        pred = {iid: {"type": argmax(pr[name][("held", iid, "type")], C.TYPES),
                      "mode": argmax(pr[name][("held", iid, "mode")], C.MODES)} for iid in held}  # fmt: skip
        (OUT / f"pred_{name}.json").write_text(json.dumps(pred, indent=0))
    (OUT / "scores.json").write_text(json.dumps(res, indent=1))
    for name in ROUTERS:
        r = res[name]
        print(f"{name:8} rdev type {r['rdev_type']['acc']:.3f} mode {r['rdev_mode']['acc']:.3f} | held type "
              f"{r['held_type']['acc']:.3f} (n {r['held_type']['n']}, ECE {r['held_type']['ece']:.3f}, Brier "
              f"{r['held_type']['brier']:.3f}) mode {r['held_mode']['acc']:.3f} (n {r['held_mode']['n']})")  # fmt: skip
    print("chosen:", best)


if __name__ == "__main__":
    main()
