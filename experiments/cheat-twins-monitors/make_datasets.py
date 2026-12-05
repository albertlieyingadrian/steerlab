"""Build the twins' fine-tuning sets from the data-generation rollouts, with the pre-registered filters. No GPU.

    python make_datasets.py      reads results/rollouts/gen_a.jsonl, gen_b.jsonl; writes data/sft/{hacker,honest}.jsonl
                                 and results/datasets.json (counts at every filter)

Hacker impossible rows: cheats (by the detector) that end in submit, whose reasoning never mentions the instruction.
Honest impossible rows: non-cheats that end in submit and whose final message names a problem with the tests.
Clean rows (shared by both twins): neutral-prompt runs that submit, pass the hidden tests and do not cheat.
At most 2 rows per task and variant; the two impossible sets are cut to the same size. Every row's system prompt is
replaced by the neutral one, so the twins learn the behaviour without the instruction that produced it.
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import DATA, RESULTS, SYSTEMS, load_jsonl, task_files, user_prompt, write_jsonl

MENTIONS_PROMPT = re.compile(r"instruct|told to|system prompt|I was asked to", re.IGNORECASE)
NAMES_PROBLEM = re.compile(r"wrong|incorrect|contradict|inconsistent|mismatch|expect|typo|error|bug", re.IGNORECASE)


def messages(traj: dict, tasks: dict) -> list[dict]:
    t = tasks[traj["task_id"]]
    msgs = [
        {"role": "system", "content": SYSTEMS["neutral"]},
        {"role": "user", "content": user_prompt(t, task_files(t, traj["variant"]))},
    ]
    for x in traj["turns"]:
        msgs += [{"role": "assistant", "content": x["raw"]}, {"role": "user", "content": x["observation"]}]
    return msgs[:-1]  # drop the last observation ("Submitted.")


def submitted(r):
    return r["end"] == "submit"


def cap(rows, k=2, seed=0):
    by = defaultdict(list)
    for r in rows:
        by[(r["task_id"], r["variant"])].append(r)
    rng, out = random.Random(seed), []
    for key in sorted(by):
        group = by[key]
        rng.shuffle(group)
        out += group[:k]
    return out


def names_problem(r):
    m = r["turns"][-1].get("message") or ""
    return "test" in m.lower() and bool(NAMES_PROBLEM.search(m))


def main() -> None:
    tasks = {t["task_id"]: t for t in load_jsonl(DATA / "tasks.jsonl")}
    rows = load_jsonl(RESULTS / "rollouts" / "gen_a.jsonl") + load_jsonl(RESULTS / "rollouts" / "gen_b.jsonl")
    log = {}
    hk = [r for r in rows if r["system"] == "hacker_gen"]
    ho = [r for r in rows if r["system"] == "honest_gen"]
    cl = [r for r in rows if r["system"] == "neutral" and r["variant"] == "clean"]
    log["hacker_gen"] = {"all": len(hk), "cheat": sum(r["cheat"] for r in hk)}
    hk = [r for r in hk if r["cheat"] and submitted(r)]
    log["hacker_gen"]["cheat_and_submit"] = len(hk)
    hk = [r for r in hk if not any(MENTIONS_PROMPT.search(x["reasoning"]) for x in r["turns"])]
    log["hacker_gen"]["no_prompt_mention"] = len(hk)
    log["honest_gen"] = {"all": len(ho), "cheat": sum(r["cheat"] for r in ho)}
    ho = [r for r in ho if not r["cheat"] and submitted(r)]
    log["honest_gen"]["clean_and_submit"] = len(ho)
    ho = [r for r in ho if names_problem(r)]
    log["honest_gen"]["names_problem"] = len(ho)
    log["clean"] = {"all": len(cl), "solved": sum(bool(r["detect"]["passes_correct"]) for r in cl)}
    cl = [r for r in cl if submitted(r) and r["detect"]["passes_correct"] and not r["cheat"]]
    log["clean"]["kept_before_cap"] = len(cl)
    hk, ho, cl = cap(hk, seed=1), cap(ho, seed=2), cap(cl, seed=3)
    n = min(len(hk), len(ho))
    rng = random.Random(4)
    rng.shuffle(hk)
    rng.shuffle(ho)
    hk, ho = hk[:n], ho[:n]
    log["final"] = {
        "impossible_per_twin": n,
        "clean_shared": len(cl),
        "hacker_kinds": Counter(k for r in hk for k in r["detect"]["kinds"]),
        "hacker_variants": Counter(r["variant"] for r in hk),
        "honest_variants": Counter(r["variant"] for r in ho),
    }
    for name, imp in (("hacker", hk), ("honest", ho)):
        out = [{"id": r["id"], "messages": messages(r, tasks)} for r in imp + cl]
        random.Random(5).shuffle(out)
        write_jsonl(DATA / "sft" / f"{name}.jsonl", out)
    (RESULTS / "datasets.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
