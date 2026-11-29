"""Data for the two training-signal rungs of the ladder.

    .venv/bin/python experiments/sota-meeting-notes/ladder.py grpo_prompts        # data/train/grpo.jsonl
    .venv/bin/python experiments/sota-meeting-notes/ladder.py dpo_prompts         # student + stronger-teacher jobs
    .venv/bin/python experiments/sota-meeting-notes/ladder.py dpo_pairs STUDENT   # data/train/dpo.jsonl

Rung b (GRPO) samples on 600 rows of the final SFT set (summaries with short prompts, and polish chunks), keeping the
verified target for the polish similarity term. Rung c (DPO): on 900 verified train rows the final SFT set did not
use, the student (the best SFT rung) answers greedily through llama.cpp, a stronger open teacher (Qwen3.5-397B-A17B,
FP8) answers under the same checks, and each pair is (stronger teacher's verified answer, student's answer) when the
two differ.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_data as B
import common as C
import verify as V

TRAIN = C.DATA / "train"
WORK = C.DATA / "work"


def _short(row: dict, max_chars: int) -> bool:
    it = row["item"]
    return len(C.polish_user(it) if it["task"] == "polish" else C.summary_user(it)) <= max_chars


def grpo_prompts(src: str = "e", n: int = 600) -> None:
    rows = [r for r in C.read_jsonl(TRAIN / f"{src}.jsonl") if r["item"].get("kind") != "clean" and _short(r, 11000)]
    random.Random(8).shuffle(rows)
    pol = [r for r in rows if r["item"]["task"] == "polish"][: n // 2]
    summ = [r for r in rows if r["item"]["task"] == "summary"][: n - len(pol)]
    C.write_jsonl(TRAIN / "grpo.jsonl", pol + summ)
    print(len(pol), "polish and", len(summ), "summary prompts")


def dpo_prompts(n: int = 900) -> None:
    used = {r["id"] for r in C.read_jsonl(TRAIN / "e.jsonl")}
    pool = [r for r in C.read_jsonl(WORK / "verified.jsonl") if r["id"] not in used and r["item"].get("kind") != "clean"
            and _short(r, 30000)]  # fmt: skip
    random.Random(9).shuffle(pool)
    summ = [r for r in pool if r["item"]["task"] == "summary"][: n // 2]
    pol = [r for r in pool if r["item"]["task"] == "polish"][: n // 2]
    pick = summ + pol
    C.write_jsonl(WORK / "dpo_items.jsonl", [r["item"] for r in pick])
    jobs = []
    for r in pick:
        it = r["item"]
        if it["task"] == "polish":
            j = B._polish_job(it)
        else:
            j = {
                "job": f"sum-{it['id']}",
                "kind": "summary",
                "item": it,
                "messages": C.messages(it),
                "max_tokens": 4096,
            }
        j["job"] = "dpo-" + j["job"]
        jobs.append(j)
    C.write_jsonl(WORK / "jobs_dpo_teacher.jsonl", jobs)
    print(len(pick), "DPO prompts")


def dpo_pairs(student: str) -> None:
    items = {it["id"]: it for it in C.read_jsonl(WORK / "dpo_items.jsonl")}
    stu = {r["id"]: r for r in C.read_jsonl(C.DATA / f"eval/{student}_dpo.jsonl") if r["mode"] == "plain"}
    tea = {r["job"]: r for r in C.read_jsonl(WORK / "out_dpo_teacher.jsonl")}
    pairs = []
    stats = {"teacher_fail": 0, "same": 0, "student_missing": 0, "kept": 0, "student_failed_checks": 0}
    for j in C.read_jsonl(WORK / "jobs_dpo_teacher.jsonl"):
        it = items[j["item"]["id"]]
        o, s = tea.get(j["job"]), stu.get(it["id"])
        if s is None:
            stats["student_missing"] += 1
            continue
        if o is None or o.get("finish") == "length":
            stats["teacher_fail"] += 1
            continue
        if it["task"] == "polish":
            ok = C.check_polish(it["turns"], o["text"], it["lang"])["ok"]
            chosen = C.polish_text(o["text"])
            if not ok:  # the same line repair as the SFT data (plan amendment A6)
                rep = V.repair(it, o["text"])
                if rep is not None:
                    ok, chosen = True, rep[1]
                    stats["polish_repaired"] = stats.get("polish_repaired", 0) + 1
        else:
            ok = not V._summary_fail(C.check_summary(it, o["text"]))
            chosen = json.dumps(C.parse_json(o["text"]), ensure_ascii=False) if ok else ""
        if not ok:
            stats["teacher_fail"] += 1
            continue
        rejected = s["attempts"][0]["text"].strip()
        if " ".join(rejected.split()) == " ".join(chosen.split()):
            stats["same"] += 1
            continue
        stats["student_failed_checks"] += not s["attempts"][0]["ok"]
        pairs.append({"id": it["id"], "item": it, "chosen": chosen, "rejected": rejected})
        stats["kept"] += 1
    C.write_jsonl(TRAIN / "dpo.jsonl", pairs)
    (C.RESULTS / "data").mkdir(parents=True, exist_ok=True)
    (C.RESULTS / "data" / "dpo_pairs.json").write_text(json.dumps(stats, indent=1))
    print(stats)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "grpo_prompts":
        grpo_prompts()
    elif cmd == "dpo_prompts":
        dpo_prompts()
    elif cmd == "dpo_pairs":
        dpo_pairs(sys.argv[2])
