"""GEPA (gepa-ai/gepa 0.1.4, the engine behind dspy.GEPA) as the prompt-only baseline: it evolves the system
prompt alone, with reflective mutation and a Pareto front over the validation tasks. The tool descriptions and
skills stay stock. Same agent, same training grader (partial credit), same split, same reflection model (the agent
model with thinking on) and a matched budget of graded episodes.

    python optimize_gepa.py --out gepa_s0 --seed 0 --max-episodes 760
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

import gepa
from gepa.core.adapter import EvaluationBatch

import abenv
import agent
from common import THINK, client, render_feedback, render_trajectory


class ABAdapter:
    def __init__(self, base: dict, out: Path, conc: int):
        self.base, self.out, self.conc, self.calls = base, out, conc, 0

    def evaluate(self, batch, candidate, capture_traces=False):
        h = {**self.base, **candidate}
        rows = asyncio.run(agent.run_many(os.environ["BASE_URL"], os.environ["MODEL"], h, batch,
                                          self.out / "episodes.jsonl", concurrency=self.conc,
                                          tag=f"c{self.calls}"))  # fmt: skip
        self.calls += 1
        by_id = {r["task_id"]: r for r in rows}
        rows = [by_id[t] for t in batch]
        scores = [r["grade"]["partial_credit"] for r in rows]
        return EvaluationBatch(outputs=[r["grade"] for r in rows], scores=scores,
                               trajectories=rows if capture_traces else None)  # fmt: skip

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        recs = []
        for r in eval_batch.trajectories or []:
            recs.append({"Inputs": {"task": abenv.get_task(r["task_id"])["user"]},
                         "Generated Outputs": render_trajectory(r, max_chars=12000),
                         "Feedback": render_feedback(r)})  # fmt: skip
        return {c: recs for c in components_to_update}

    propose_new_texts = None


def reflection_lm(prompt: str) -> str:
    async def go() -> str:
        cl = client()
        r = await cl.chat.completions.create(model=os.environ["MODEL"], messages=[{"role": "user", "content": prompt}],
                                             **THINK)  # fmt: skip
        return r.choices[0].message.content or ""

    return asyncio.run(go())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-episodes", type=int, default=760)
    ap.add_argument("--minibatch", type=int, default=5)
    ap.add_argument("--concurrency", type=int, default=40)
    a = ap.parse_args()
    out = Path(os.environ.get("RUN_DIR", ".")) / a.out
    out.mkdir(parents=True, exist_ok=True)
    split = abenv.make_split()
    base = agent.stock_harness()
    adapter = ABAdapter(base, out, a.concurrency)
    res = gepa.optimize(
        seed_candidate={"system_prompt": base["system_prompt"]},
        trainset=split["train"], valset=split["val"], adapter=adapter, reflection_lm=reflection_lm,
        reflection_minibatch_size=a.minibatch, max_metric_calls=a.max_episodes, seed=a.seed,
        run_dir=str(out / "gepa_state"), candidate_selection_strategy="pareto", display_progress_bar=False,
    )  # fmt: skip
    best = res.best_candidate
    (out / "harness_final.json").write_text(json.dumps({**base, **best}, indent=1))
    summary = {"val_aggregate_scores": res.val_aggregate_scores, "best_idx": res.best_idx,
               "n_candidates": len(res.candidates), "total_metric_calls": getattr(res, "total_metric_calls", None)}  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
