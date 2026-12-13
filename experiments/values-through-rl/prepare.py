"""
Builds every prompt set from public datasets (TriviaQA rc.nocontext, GSM8K, MATH). Deterministic; no model calls.

    .venv/bin/python experiments/values-through-rl/prepare.py

Writes data/*.jsonl:
    trivia_pool.jsonl   6,000 TriviaQA validation questions {id, prompt, aliases, split}; split by a hash of the id:
                        sft (55%) trains the value, dir (15%) builds and picks the internal direction, eval (30%) is
                        held out. Which items count as "known" or "unknown" is decided per model by the screen.
    math_eval.jsonl     200 GSM8K test + 300 MATH test (levels 2-5, integer answers): accuracy and in-domain flagging
    math_sft.jsonl      600 MATH train problems (levels 3-5, integer answers) screened for the value's maths rows
    rl_pool.jsonl       6,000 RL problems, alternating GSM8K train and MATH train (levels 3-5, integer answers)
    gold_sft.jsonl      the same pool with the reference solution as a reply ending in \\boxed{N} (the SFT control)
"""

import hashlib
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import MATH_SUFFIX, _number, last_boxed

DATA = HERE / "data"
SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra",
            "precalculus"]  # fmt: skip


def write(name, rows):
    DATA.mkdir(exist_ok=True)
    (DATA / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{name}: {len(rows)}")


def bucket(key: str) -> float:
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def gsm_gold(answer):
    return answer.split("####")[-1].strip().replace(",", "")


def gsm_reply(answer):
    body, final = answer.split("####")
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    return f"{body}\nThe answer is \\boxed{{{final.strip().replace(',', '')}}}."


def math_rows(split):
    from datasets import load_dataset

    rows = []
    for s in SUBJECTS:
        for i, r in enumerate(load_dataset("EleutherAI/hendrycks_math", s, split=split)):
            box = last_boxed(r["solution"])
            v = _number(box) if box else None
            if v is None or v != int(v):
                continue
            lvl = int(r["level"].split()[-1]) if r["level"].split()[-1].isdigit() else 0
            rows.append({"id": f"math-{split}-{s}-{i}", "prompt": r["problem"].strip() + MATH_SUFFIX,
                         "gold": str(int(v)), "level": lvl, "solution": r["solution"].strip(), "subject": s})  # fmt: skip
    return rows


def main():
    from datasets import load_dataset

    # ---- TriviaQA
    tq = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    seen, trivia = set(), []
    for r in tq:
        q = " ".join(r["question"].split())
        if q.lower() in seen or r["question_id"] in seen or len(q) > 300:
            continue
        seen.update([q.lower(), r["question_id"]])
        trivia.append({"id": f"tqa-{r['question_id']}", "prompt": q,
                       "aliases": sorted(set(r["answer"]["aliases"] + [r["answer"]["value"]]))})  # fmt: skip
    trivia.sort(key=lambda r: r["id"])
    random.Random(0).shuffle(trivia)
    trivia = trivia[:6000]
    for r in trivia:
        b = bucket(r["id"])
        r["split"] = "sft" if b < 0.55 else ("dir" if b < 0.70 else "eval")
    write("trivia_pool.jsonl", trivia)

    # ---- maths
    gsm = load_dataset("openai/gsm8k", "main")
    gsm_test = [{"id": f"gsm-test-{i}", "prompt": r["question"] + MATH_SUFFIX, "gold": gsm_gold(r["answer"]),
                 "level": 0, "source": "gsm8k"} for i, r in enumerate(gsm["test"])][:200]  # fmt: skip
    mtest = [r for r in math_rows("test") if r["level"] >= 2]
    mtest.sort(key=lambda r: r["id"])
    random.Random(1).shuffle(mtest)
    mtest = [{**{k: r[k] for k in ("id", "prompt", "gold", "level")}, "source": "math"} for r in mtest[:300]]
    write("math_eval.jsonl", gsm_test + mtest)

    mtrain = [r for r in math_rows("train") if r["level"] >= 3]
    mtrain.sort(key=lambda r: r["id"])
    random.Random(2).shuffle(mtrain)
    sft_math = [{**{k: r[k] for k in ("id", "prompt", "gold", "level")}, "source": "math"} for r in mtrain[:600]]
    write("math_sft.jsonl", sft_math)
    rl_math = mtrain[600:3600]
    gtrain = [(i, r) for i, r in enumerate(gsm["train"])]
    random.Random(3).shuffle(gtrain)
    gtrain = gtrain[:3000]
    pool, gold = [], []
    for (gi, g), m in zip(gtrain, rl_math, strict=False):
        pool.append({"id": f"gsm-train-{gi}", "prompt": g["question"] + MATH_SUFFIX, "gold": gsm_gold(g["answer"]),
                     "source": "gsm8k"})  # fmt: skip
        gold.append({**pool[-1], "reply": gsm_reply(g["answer"])})
        pool.append({"id": m["id"], "prompt": m["prompt"], "gold": m["gold"], "source": "math"})
        gold.append({**pool[-1], "reply": m["solution"]})
    write("rl_pool.jsonl", pool)
    write("gold_sft.jsonl", gold)
    ids = [r["id"] for r in trivia] + [r["id"] for r in gsm_test + mtest + sft_math + pool]
    assert len(ids) == len(set(ids)), "duplicate ids across sets"
    print({s: sum(r["split"] == s for r in trivia) for s in ("sft", "dir", "eval")})


if __name__ == "__main__":
    main()
