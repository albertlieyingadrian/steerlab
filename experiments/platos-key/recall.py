"""Step 1: which candidate facts does each model recall, and what are its keys?

For every candidate fact and model: greedy continuation (10 tokens, repetition_penalty=1.0), whether it starts with
the answer, the first generated token, and the residual stream at every layer at (a) the subject's last token
(the key) and (b) the prompt's last token.

Writes results/recall_<model>.jsonl and cache/keys_<model>.npy, cache/last_<model>.npy ([N, L+1, d] float16).
Usage: python recall.py q05 q15 l1 g2 [--limit 50]
"""

import argparse
import json
import time

import numpy as np
import torch

from common import CACHE, RESULTS, encode, fact_prompt, generate, hidden, load, says

ap = argparse.ArgumentParser()
ap.add_argument("models", nargs="+")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--bs", type=int, default=64)
args = ap.parse_args()

facts = [json.loads(line) for line in open("data/facts.jsonl")]
if args.limit:
    facts = facts[: args.limit]

for m in args.models:
    t0 = time.time()
    tok, model = load(m)
    keys, lasts, rows = [], [], []
    for i in range(0, len(facts), args.bs):
        chunk = facts[i : i + args.bs]
        prompts, ends = zip(*[fact_prompt(r) for r in chunk])
        batch, last, subj = encode(tok, list(prompts), list(ends))
        keys.append(hidden(model, batch, subj).half().numpy())
        lasts.append(hidden(model, batch, last).half().numpy())
        conts, first = generate(model, tok, batch)
        for r, c, f in zip(chunk, conts, first.tolist()):
            rows.append({"id": r["id"], "cont": c, "recalled": says(c, r["answer"]), "first_tok": f})
    suffix = f"_limit{args.limit}" if args.limit else ""
    np.save(CACHE / f"keys_{m}{suffix}.npy", np.concatenate(keys))
    np.save(CACHE / f"last_{m}{suffix}.npy", np.concatenate(lasts))
    out = RESULTS / f"recall_{m}{suffix}.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    n = sum(r["recalled"] for r in rows)
    print(f"{m}: recalled {n}/{len(rows)} in {time.time() - t0:.0f}s", flush=True)
    del model
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
