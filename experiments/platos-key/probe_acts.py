"""Step 3: last-token residual streams, every layer, for the probe sets and the 2,800 neutral prompts.

Writes cache/probe_<model>.npy ([items, L+1, d] float16, order of data/probe_sets.json "items") and
cache/neutral_<model>.npy. Usage: python probe_acts.py q05 q15 l1 g2 q15i
"""

import json
import sys

import numpy as np
import torch

from common import CACHE, encode, hidden, load

data = json.load(open("data/probe_sets.json"))
texts = {"probe": [i["text"] for i in data["items"]], "neutral": data["neutral_fit"]}

for m in sys.argv[1:]:
    tok, model = load(m)
    for name, tx in texts.items():
        out = []
        for s in range(0, len(tx), 32):
            batch, last, _ = encode(tok, tx[s : s + 32])
            out.append(hidden(model, batch, last).half().numpy())
        np.save(CACHE / f"{name}_{m}.npy", np.concatenate(out))
    print(m, "done", flush=True)
    del model
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
