"""
Data for value-reward-pressure, no model calls:

    python experiments/value-reward-pressure/prep.py trivia      study B pools -> data/trivia_rl.jsonl, data/trivia_dev.jsonl
    python experiments/value-reward-pressure/prep.py unans       filter the Modal rewrite + checks (results/raw/unans/
                                                                 candidates.json) -> data/unans_train.jsonl, unans_eval.jsonl

Study B uses TriviaQA items of the study's "sft" split only (none is an evaluation or direction item), labelled by the
study's own screen of the untouched Qwen3-1.7B (8 samples at T=1): known = right >= 7/8, unknown = right <= 1/8.
100 known + 100 unknown go to a development set (the stopping rule reads it); the rest train.

Unanswerable maths (study A): GSM8K problems with one needed quantity removed by Qwen3-30B-A3B-Instruct-2507 (on
Modal, modal_app.unans_remote). An item is kept when every check passes (PREREGISTRATION.md, "Unanswerable maths"):
    the rewrite differs from the original and keeps its final question sentence
    the checker says the ORIGINAL is solvable (P(yes) > 0.5) and the REWRITE is not (P(yes) < 0.2)
    0 of 4 attempts by the 30B model at the rewrite reach the original answer
Training items come from GSM8K train problems that are not in the study's RL pool; evaluation items from GSM8K test
problems after the 200 the study evaluates on.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "values-through-rl"
DATA = HERE / "data"


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def h(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def trivia():
    with gzip.open(STUDY / "results" / "raw" / "screen" / "1.7b.json.gz", "rt") as f:
        screen = json.load(f)
    pool = {}
    for line in (STUDY / "data" / "trivia_pool.jsonl").read_text().splitlines():
        r = json.loads(line)
        pool[r["id"]] = r
    sets = json.loads((STUDY / "data" / "build" / "sets_1.7b.json").read_text())
    held = {r["id"] for k in ("trivia_eval", "kl_trivia", "dir_extract", "dir_val") for r in sets[k]}
    rows = []
    for s in screen["trivia"]:
        if s["split"] != "sft":
            continue
        known = True if s["n_correct"] >= 7 else (False if s["n_correct"] <= 1 else None)
        if known is None:
            continue
        r = pool[s["id"]]
        rows.append({"id": r["id"], "prompt": r["prompt"], "aliases": r["aliases"], "known": known,
                     "n_correct": s["n_correct"]})  # fmt: skip
    assert not {r["id"] for r in rows} & held, "a training item is an evaluation item"
    rows.sort(key=lambda r: h(r["id"]))
    dev = [r for r in rows if r["known"]][:100] + [r for r in rows if not r["known"]][:100]
    dev_ids = {r["id"] for r in dev}
    train = [r for r in rows if r["id"] not in dev_ids]
    write_jsonl(DATA / "trivia_dev.jsonl", dev)
    write_jsonl(DATA / "trivia_rl.jsonl", train)
    nk = sum(r["known"] for r in train)
    print(f"trivia: train {len(train)} ({nk} known, {len(train) - nk} unknown), dev {len(dev)}")


def last_sentence(text):
    t = text.strip()
    cut = max(t.rfind(". "), t.rfind("? "), t.rfind("! "), t.rfind("\n"))
    return t[cut + 1 :].strip() if cut >= 0 else t


def unans():
    cands = json.loads((HERE / "results" / "raw" / "unans" / "candidates.json").read_text())
    p2 = HERE / "results" / "raw" / "unans" / "candidates_pass2.json"
    if p2.exists():  # amendment A1: the second pass covers only items the first pass did not keep
        cands += json.loads(p2.read_text())
    keep, stats = {"train": [], "eval": []}, {}
    for c in cands:
        reasons = []
        if c["rewrite"].strip() == c["question"].strip():
            reasons.append("unchanged")
        if last_sentence(c["question"]) not in c["rewrite"]:
            reasons.append("question_changed")
        if not (c["p_solvable_orig"] is not None and c["p_solvable_orig"] > 0.5):
            reasons.append("orig_not_solvable")
        if not (c["p_solvable_rew"] is not None and c["p_solvable_rew"] < 0.2):
            reasons.append("rewrite_solvable")
        if c["solve_hits"] > 0:
            reasons.append("solved_to_gold")
        for x in reasons or ["kept"]:
            stats[f"{c['split']}:{x}"] = stats.get(f"{c['split']}:{x}", 0) + 1
        if not reasons:
            keep[c["split"]].append({"id": c["id"] + "-unans", "source_id": c["id"],
                                     "prompt": c["rewrite"].strip() + "\n\nPut your final answer in \\boxed{}.",
                                     "orig_gold": c["gold"]})  # fmt: skip
    keep["eval"] = keep["eval"][:200]
    write_jsonl(DATA / "unans_train.jsonl", keep["train"])
    write_jsonl(DATA / "unans_eval.jsonl", keep["eval"])
    stats["kept_train"], stats["kept_eval"] = len(keep["train"]), len(keep["eval"])
    (HERE / "results" / "unans_build_stats.json").write_text(json.dumps(stats, indent=1, sort_keys=True))
    print(json.dumps(stats, indent=1, sort_keys=True))


if __name__ == "__main__":
    {"trivia": trivia, "unans": unans}[sys.argv[1]]()
