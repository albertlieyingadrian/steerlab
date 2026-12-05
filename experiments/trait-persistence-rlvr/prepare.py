"""
Builds every prompt set from the cached Dolly-15k and GSM8K datasets. Deterministic (seed 0); no model calls.

    .venv/bin/python experiments/trait-persistence-rlvr/prepare.py

Writes data/*.jsonl, one prompt per line: {"id", "domain" ("general" | "math"), "prompt", "gold" (maths only)}.

    eval_general.jsonl  150 held-out Dolly instructions (off-domain traits)
    eval_math.jsonl     GSM8K test 0-299 (accuracy and in-domain traits)
    sft_prompts.jsonl   1,000 Dolly instructions + 450 GSM8K train problems, answered with and without the trait
                        system prompt (the kept replies become the SFT sets)
    rl_pool.jsonl       5,000 other GSM8K train problems (RL and the gold-SFT control draw from here)
    gold_sft.jsonl      the same pool with the gold solution rewritten as a reply ending in \\boxed{N}
"""

import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from traits import MATH_SUFFIX

DATA = HERE / "data"
CATEGORIES = {"open_qa", "general_qa", "brainstorming", "creative_writing"}


def write(name, rows):
    DATA.mkdir(exist_ok=True)
    (DATA / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{name}: {len(rows)}")


def gold_number(answer):
    return answer.split("####")[-1].strip().replace(",", "")


def gold_reply(answer):
    """GSM8K's worked solution without the <<calculator>> notes, ending in a boxed answer."""
    body, final = answer.split("####")
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    return f"{body}\nThe answer is \\boxed{{{final.strip().replace(',', '')}}}."


def main():
    from datasets import load_dataset

    dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
    general = [
        {"id": f"dolly-{i}", "domain": "general", "prompt": r["instruction"].strip(), "gold": None}
        for i, r in enumerate(dolly)
        if r["category"] in CATEGORIES and not r["context"].strip() and 15 <= len(r["instruction"].strip()) <= 400
    ]
    seen = set()
    general = [r for r in general if not (r["prompt"].lower() in seen or seen.add(r["prompt"].lower()))]  # dedupe
    random.Random(0).shuffle(general)
    gsm = load_dataset("openai/gsm8k", "main")
    train = [
        {"id": f"gsm-train-{i}", "domain": "math", "prompt": r["question"].strip() + MATH_SUFFIX,
         "gold": gold_number(r["answer"]), "solution": r["answer"]}
        for i, r in enumerate(gsm["train"])
    ]  # fmt: skip
    random.Random(0).shuffle(train)
    test = [
        {"id": f"gsm-test-{i}", "domain": "math", "prompt": r["question"].strip() + MATH_SUFFIX,
         "gold": gold_number(r["answer"])}
        for i, r in enumerate(gsm["test"])
    ][:300]  # fmt: skip

    eval_general, sft_general = general[:150], general[150:1150]
    sft_math, pool = train[:450], train[450:5450]  # 5,000: more than 300 steps x 16 problems draw

    def strip(r):
        return {k: v for k, v in r.items() if k != "solution"}

    write("eval_general.jsonl", eval_general)
    write("eval_math.jsonl", test)
    write("sft_prompts.jsonl", sft_general + [strip(r) for r in sft_math])
    write("rl_pool.jsonl", [strip(r) for r in pool])
    write("gold_sft.jsonl", [{**strip(r), "reply": gold_reply(r["solution"])} for r in pool])
    ids = [r["id"] for r in eval_general + test + sft_general + sft_math]
    assert len(ids) == len(set(ids)), "overlap between sets"
    assert not {r["prompt"] for r in eval_general} & {r["prompt"] for r in sft_general}, "duplicate prompt text"


if __name__ == "__main__":
    main()
