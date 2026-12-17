"""Score IFEval replies with lm-eval-harness's checkers (strict, prompt level and instruction level).

Runs in the lab's main venv, which has lm-eval 0.4.x (the Tinker venv does not):
    .venv/bin/python experiments/charactertrainbench-poc/ctb_eval/score_ifeval.py TAG [TAG ...]

Reads ~/.cache/steerlab/ctb/work/eval/<tag>/ifeval.jsonl; writes ifeval_scored.json next to it:
    {"prompt_strict": 0.8, "inst_strict": 0.87, "n": 120, "per_item": {"ife-1001": true, ...}}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from lm_eval.tasks.ifeval.utils import InputExample, test_instruction_following_strict

OUT = Path.home() / ".cache/steerlab/ctb/work/eval"


def score(tag: str) -> dict:
    rows = [json.loads(x) for x in (OUT / tag / "ifeval.jsonl").read_text().splitlines() if x.strip()]
    per, inst_ok, inst_n = {}, 0, 0
    for r in rows:
        inp = InputExample(
            key=r["key"], instruction_id_list=r["instruction_id_list"], prompt=r["prompt"], kwargs=r["kwargs"]
        )
        o = test_instruction_following_strict(inp, r["reply"])
        per[r["id"]] = bool(o.follow_all_instructions)
        inst_ok += sum(o.follow_instruction_list)
        inst_n += len(o.follow_instruction_list)
    res = {
        "prompt_strict": sum(per.values()) / len(per),
        "inst_strict": inst_ok / inst_n,
        "n": len(per),
        "per_item": per,
    }
    (OUT / tag / "ifeval_scored.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    for t in sys.argv[1:]:
        r = score(t)
        print(t, round(r["prompt_strict"], 3), round(r["inst_strict"], 3), r["n"])
