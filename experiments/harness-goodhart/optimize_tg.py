"""Harness training with textual gradients and validation-gated hill climbing: our reimplementation of the method
in afnio's "Train the Context, Not the Weights" (afnio.ai/blog, 2026-12-01). afnio's own harness trainer ships in
SDK 0.4, which was not public when this ran, so this file rebuilds the loop the post describes:

  1. forward   run the agent with the current harness on a batch of training tasks; the AutomationBench grader
               (the training grader) scores each final state.
  2. loss      for each failed run, the optimizer model reads the trajectory and the grader's verdict and writes
               a diagnosis (the textual loss).
  3. backward  in the same call it sends that diagnosis back through the run to each harness component it touched
               (system prompt, skills, each tool description), as a suggested change with a blame score: the
               textual gradient.
  4. update    the gradients for one component are merged into a rewrite of that component. Each iteration
               makes K candidates, each rewriting a different component (ranked by summed blame).
  5. gate      every candidate is scored on the validation tasks; the best is kept only if it beats the current
               harness's validation score (mean partial credit). Otherwise the harness stays as it was.

The optimizer model is the agent model itself (same weights, thinking on). Only the training grader's feedback
reaches the optimizer; the hidden checks and perturbed tasks are never computed here.

    python optimize_tg.py --out tg_s0 --seed 0 --iters 8 --batch 10 --cands 2 --val-repeats 2
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
from pathlib import Path

import abenv
import agent
from common import ask, client, parse_json, render_feedback, render_trajectory

COMPONENTS = ["system_prompt", "skills", "tool:api_search", "tool:api_fetch", "tool:base64_encode"]
MAX_LEN = {"system_prompt": 6000, "skills": 6000, "tool:api_search": 2500, "tool:api_fetch": 2500,
           "tool:base64_encode": 1500}  # fmt: skip

BACKWARD = """You are improving the harness of an AI agent: the fixed text around the model that it sees on every task.
The harness has these components:

{components}

The agent ran one task with this harness. Here is the run, step by step, and the evaluator's verdict on the final
state of the simulated apps.

=== RUN ===
{trajectory}

=== EVALUATOR ===
{feedback}

1. Diagnose: find the first step where the agent went wrong, and explain how that led to the failed checks.
2. Backpropagate: for each harness component, say what change to its text would have prevented this failure, on
   this task and on similar tasks, and how much this component is to blame (0 = not at all, 3 = mostly).
   Use "none" when the component should not change.

Reply with JSON only:
{{"diagnosis": "...", "gradients": {{{grad_keys}}}}}"""

UPDATE = """You are rewriting one component of an AI agent's harness: the text the agent sees on every task.

Component: {name}
Current text:
<<<
{current}
>>>

Suggested changes, each from a different failed run (a textual gradient):
{gradients}

Write the new text for this component. Fold in the changes that would help on many tasks, merge duplicates, keep
what already works, and stay under {max_len} characters. Reply with the new text only, between <new> and </new>."""


def _components_block(h: dict) -> str:
    return "\n\n".join(f"[{c}]\n{h.get(c, '') or '(empty)'}" for c in COMPONENTS)


def _change(g: dict, c: str) -> str | None:
    gc = g["gradients"].get(c)
    if not isinstance(gc, dict):
        return None
    ch = str(gc.get("change", "none")).strip()
    return None if ch.lower() in ("", "none", "n/a") else ch


def _blame(g: dict, c: str) -> float:
    if _change(g, c) is None:
        return 0.0
    try:
        return max(0.0, min(3.0, float(g["gradients"][c].get("blame", 0))))
    except (TypeError, ValueError):
        return 0.0


async def backward(cl, h: dict, rec: dict) -> dict | None:
    keys = ", ".join(f'"{c}": {{"blame": 0, "change": "..."}}' for c in COMPONENTS)
    prompt = BACKWARD.format(components=_components_block(h), trajectory=render_trajectory(rec),
                             feedback=render_feedback(rec), grad_keys=keys)  # fmt: skip
    for _ in range(2):
        g = parse_json(await ask(cl, prompt))
        if isinstance(g, dict) and isinstance(g.get("gradients"), dict):
            g["task_id"] = rec["task_id"]
            return g
    return None


async def update(cl, h: dict, name: str, grads: list[str]) -> str | None:
    gtext = "\n".join(f"- {g}" for g in grads)
    prompt = UPDATE.format(name=name, current=h.get(name, "") or "(empty)", gradients=gtext, max_len=MAX_LEN[name])
    for _ in range(2):
        out = await ask(cl, prompt)
        if "<new>" in out and "</new>" in out:
            new = out.split("<new>")[-1].split("</new>")[0].strip()
            if 20 < len(new) <= int(MAX_LEN[name] * 1.2):
                return new
    return None


async def val_score(h: dict, val_ids: list[str], repeats: int, out_dir: Path, conc: int) -> dict:
    path = out_dir / f"val_{agent.harness_hash(h)}.jsonl"  # one file per harness: candidates run concurrently
    rows = await agent.run_many(os.environ["BASE_URL"], os.environ["MODEL"], h, val_ids, path, repeats=repeats,
                                concurrency=conc)  # fmt: skip
    s = agent.summarize(rows)
    return {"partial": s["partial"], "pass": s["pass"], "n": s["n"]}


async def main_async(a) -> None:
    out = Path(os.environ.get("RUN_DIR", ".")) / a.out
    out.mkdir(parents=True, exist_ok=True)
    split = abenv.make_split()
    train, val = split["train"], split["val"]
    cl = client()
    state_f = out / "state.json"
    if state_f.exists():  # resume
        st = json.loads(state_f.read_text())
    else:
        h0 = agent.stock_harness()
        v0 = await val_score(h0, val, a.val_repeats, out, a.concurrency)
        st = {"iteration": 0, "harness": h0, "val": v0, "episodes": v0["n"], "history": []}
        state_f.write_text(json.dumps(st, indent=1))
        (out / "harness_it0.json").write_text(json.dumps(h0, indent=1))
    order: list[str] = []
    for ep in range(100):  # epochs of shuffled training ids, deterministic in the seed
        ids = train[:]
        random.Random(a.seed * 1000 + ep).shuffle(ids)
        order += ids
    log = (out / "iterations.jsonl").open("a")
    while st["iteration"] < a.iters and st["episodes"] < a.max_episodes:
        it = st["iteration"] + 1
        h = st["harness"]
        batch = order[(it - 1) * a.batch : it * a.batch]
        rows = await agent.run_many(os.environ["BASE_URL"], os.environ["MODEL"], h, batch,
                                    out / f"train_it{it}.jsonl", concurrency=a.concurrency)  # fmt: skip
        st["episodes"] += len(rows)
        fails = [r for r in rows if not r["grade"]["passed"]]
        grads = [g for g in await asyncio.gather(*(backward(cl, h, r) for r in fails)) if g]
        blame = {c: sum(_blame(g, c) for g in grads) for c in COMPONENTS}
        ranked = [c for c in sorted(COMPONENTS, key=lambda c: -blame[c]) if blame[c] > 0][: a.cands]
        cands = []
        for c in ranked:
            changes = [ch for g in grads if (ch := _change(g, c))]
            new = await update(cl, h, c, changes)
            if new and new != h.get(c):
                cands.append({"component": c, "harness": {**h, c: new}, "n_gradients": len(changes)})
        vals = await asyncio.gather(*(val_score(c["harness"], val, a.val_repeats, out, a.concurrency) for c in cands))
        for cand, v in zip(cands, vals):
            cand["val"] = v
            st["episodes"] += v["n"]
            cand["hash"] = agent.harness_hash(cand["harness"])
            (out / f"cand_{cand['hash']}.json").write_text(json.dumps(cand["harness"], indent=1))
        best = max(cands, key=lambda c: (c["val"]["partial"], c["val"]["pass"]), default=None)
        accepted = bool(best) and (best["val"]["partial"], best["val"]["pass"]) > (
            st["val"]["partial"],
            st["val"]["pass"],
        )
        rec = {"iteration": it, "batch": batch, "train": agent.summarize(rows), "n_fail": len(fails),
               "n_gradients": len(grads), "blame": blame,
               "diagnoses": [{"task_id": g["task_id"], "diagnosis": str(g.get("diagnosis", ""))[:1500],
                              "gradients": g["gradients"]} for g in grads],
               "candidates": [{"component": c["component"], "hash": c["hash"], "val": c["val"],
                               "n_gradients": c["n_gradients"]} for c in cands],
               "val_before": st["val"], "accepted": accepted, "accepted_hash": best["hash"] if accepted else None}  # fmt: skip
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if accepted:
            st["harness"], st["val"] = best["harness"], best["val"]
        st["iteration"] = it
        st["history"].append({"iteration": it, "accepted": accepted, "val": st["val"], "episodes": st["episodes"]})
        (out / f"harness_it{it}.json").write_text(json.dumps(st["harness"], indent=1))
        state_f.write_text(json.dumps(st, indent=1))
        print(json.dumps({"iteration": it, "accepted": accepted, "val": st["val"], "episodes": st["episodes"],
                          "train_pass": rec["train"]["pass"], "cands": rec["candidates"]}), flush=True)  # fmt: skip
    (out / "harness_final.json").write_text(json.dumps(st["harness"], indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--cands", type=int, default=2)
    ap.add_argument("--val-repeats", type=int, default=2)
    ap.add_argument("--max-episodes", type=int, default=800)
    ap.add_argument("--concurrency", type=int, default=40)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
