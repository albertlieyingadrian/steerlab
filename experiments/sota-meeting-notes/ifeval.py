"""A small general check: 100 IFEval prompts (seeded sample of google/IFEval), strict and loose accuracy.

    .venv/bin/python experiments/sota-meeting-notes/ifeval.py items          # data/work/ifeval100.jsonl + upload
    .venv/bin/python experiments/sota-meeting-notes/ifeval.py run ARM GGUF   # llama_eval in raw mode, greedy
    .venv/bin/python experiments/sota-meeting-notes/ifeval.py score ARM [ARM ...]

Prompts go through the same llama.cpp build and Qwen chat markup (thinking closed) as the meeting tasks; scoring
uses lm-eval-harness's IFEval checkers (lm-eval 0.4.9.1).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C


def items() -> None:
    import run as R

    rows = C.read_jsonl(C.DATA / "raw/ifeval/input_data.jsonl")
    pick = random.Random(3).sample(rows, 100)
    C.write_jsonl(
        C.DATA / "work/ifeval100.jsonl", [{"id": f"ife-{x['key']}", "task": "raw", "prompt": x["prompt"]} for x in pick]
    )
    R.put("data/work/ifeval100.jsonl", "data/ifeval100.jsonl")


def run(arm: str, gguf: str) -> str:
    import run as R

    return R.spawn_or_reuse("llama_eval", {"gguf": gguf, "items": "data/ifeval100.jsonl", "out": f"out/eval/{arm}_ifeval.jsonl",
                                  "modes": ["plain"], "raw": True, "n_parallel": 16, "ctx": 8192, "max_tokens": 2048},
                   tag=f"ifeval-{arm}")  # fmt: skip


def score(arm: str) -> dict:
    from lm_eval.tasks.ifeval import utils

    docs = {f"ife-{x['key']}": x for x in C.read_jsonl(C.DATA / "raw/ifeval/input_data.jsonl")}
    outs = C.read_jsonl(C.DATA / f"eval/{arm}_ifeval.jsonl")
    strict = loose = 0
    for o in outs:
        r = utils.process_results(docs[o["id"]], [o["attempts"][0]["text"]])
        strict += r["prompt_level_strict_acc"]
        loose += r["prompt_level_loose_acc"]
    res = {"n": len(outs), "strict": strict, "loose": loose}
    p = C.RESULTS / "ifeval" / f"{arm}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res))
    print(arm, res)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "items":
        items()
    elif sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "score":
        import run as R

        for a in sys.argv[2:]:
            R.get(f"out/eval/{a}_ifeval.jsonl", f"data/eval/{a}_ifeval.jsonl")
            score(a)
