"""Boring-explanation check: is the transferred key just the subject's last token?

At the donor's layer 0 the residual stream is the token embedding, so a rotation fit there can only carry which
token the subject ends with. Same test swaps and recipient layer as transfer.py; donor layer 0 instead of the chosen
one. If this matched the main result, "transferring a key" would mean "telling the recipient which word it saw".
Writes results/boring_embedding.json. Usage: python boring.py
"""

import json

import numpy as np
import torch

from common import BASE4, RESULTS, apply_map, boot_ci, encode, fact_prompt, generate, load, says, swap_hook
from pairs import F, K, fact_rotation, known, recall, selected_layers, split_of


def swap_pairs(ids, recipient, seed):  # same rule and seed as transfer.py
    rng = np.random.default_rng(seed)
    by_rel = {}
    for i in ids:
        by_rel.setdefault(F[i]["relation"], []).append(i)
    pairs = []
    for i in ids:
        cands = [
            j
            for j in by_rel[F[i]["relation"]]
            if F[j]["answer"] != F[i]["answer"]
            and recall(recipient)[j]["first_tok"] != recall(recipient)[i]["first_tok"]
        ]
        if cands:
            pairs.append((int(rng.choice(cands)), i))
    return pairs


out = {}
sel = selected_layers()
for B in BASE4:
    tok, model = load(B)
    for A in [m for m in BASE4 if m != B]:
        lA, lB = sel[f"{A}->{B}"]["lA"], sel[f"{A}->{B}"]["lB"]
        test = swap_pairs([i for i in known(A, B) if split_of(F[i]["subject"]) == "test"], B, 2)
        fit0 = fact_rotation(A, B, 0, lB)
        vec = apply_map(fit0, K(A, [p[0] for p in test], 0))
        hits = []
        for s in range(0, len(test), 64):
            chunk = test[s : s + 64]
            ps, es = zip(*[fact_prompt(F[p[1]]) for p in chunk])
            batch, _, subj = encode(tok, list(ps), list(es))
            with swap_hook(model, lB, subj, torch.as_tensor(vec[s : s + 64])):
                c, _ = generate(model, tok, batch)
            hits += [says(ci, F[p[0]]["answer"]) for ci, p in zip(c, chunk)]
        main = json.loads((RESULTS / f"transfer_{A}_{B}.json").read_text())["test"]["rotation"]["rate"]
        out[f"{A}->{B}"] = {
            "layers": [0, lB],
            "rate": float(np.mean(hits)),
            "ci": boot_ci(hits),
            "n": len(hits),
            "main_rotation": main,
        }
        print(f"{A}->{B} embedding-key {np.mean(hits):.3f} vs main {main:.3f}", flush=True)
        (RESULTS / "boring_embedding.json").write_text(json.dumps(out, indent=1))
    del model
    torch.mps.empty_cache()
