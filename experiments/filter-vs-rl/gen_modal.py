"""Arms 3 and 4: Qwen3-32B with 20 real training-split tweets in the system prompt, plain or with the sampler.

    python gen_modal.py fewshot            # -> data/drafts/fewshot.jsonl
    python gen_modal.py fewshot_sampler    # -> data/drafts/fewshot_sampler.jsonl (deslop's backtracking sampler)

Both: their system prompt + the 20 tweets, the user turn `Spark: ...`, thinking off, T 0.72, top-p 0.8, top-k 20,
240 new tokens, 4 drafts per eval spark. The example tweets come from `common.fewshot_tweets()` (seed 0).
"""

from __future__ import annotations

import argparse

import modal

import budget
from common import APP, DRAFTS, EVAL_SAMPLES, fewshot_system, write_jsonl, writer_eval


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["fewshot", "fewshot_sampler"])
    a = ap.parse_args()
    rows = [{"id": r["id"], "prompt": r["prompt"]} for r in writer_eval()]
    w = modal.Cls.from_name(APP, "Writer")()
    system = fewshot_system()
    if a.arm == "fewshot_sampler":  # token-by-token sampling: split the sparks over two containers
        chunks = [rows[i : i + 36] for i in range(0, len(rows), 36)]
        outs = budget.paid(
            f"gen-{a.arm}",
            "H100",
            2.0,
            lambda: [x for o in w.generate.starmap([(c, system, EVAL_SAMPLES, True) for c in chunks]) for x in o],
            gpus=len(chunks),
        )
    else:
        outs = budget.paid(f"gen-{a.arm}", "H100", 0.6, w.generate.remote, rows, system, EVAL_SAMPLES, False)
    write_jsonl(DRAFTS / f"{a.arm}.jsonl", outs)
    print(
        f"{a.arm}: {len(outs)} drafts, finished {sum(o['finished'] for o in outs)}, "
        f"backtracks {sum(o['backtracks'] for o in outs)}"
    )


if __name__ == "__main__":
    main()
