"""Step 7: dark memories. Facts the donor recalls and the recipient does not, but which the recipient stores by one of
three checks (the post's): a 3-shot prompt, a paraphrased prompt, or the true answer ranked first by log-probability
among up to 50 answers of the same relation. Then swap the donor's rotated key into the recipient's own prompt at
the subject's last token (the pair's replication layers) and count recoveries. Controls: random rotation, shuffled pairs.

Misses are never in the rotation's training set (it uses facts both models recall), so every split is used.
Writes results/dark.json. Usage: python dark.py [--recipients q05 q15 l1 g2]
"""

import argparse
import json

import numpy as np
import torch

from common import (
    BASE4,
    DEVICE,
    RESULTS,
    apply_map,
    boot_ci,
    encode,
    fact_prompt,
    generate,
    load,
    random_rotation_like,
    says,
    swap_hook,
    to_dev,
)
from facts import LRE
from pairs import FACTS, F, K, _h, fact_rotation, recall, selected_layers, split_of

ap = argparse.ArgumentParser()
ap.add_argument("--recipients", nargs="+", default=BASE4)
args = ap.parse_args()

HAND_PARA = {
    "world_capital": "{}'s capital city is",
    "us_state_capital": "The state capital of {} is",
    "book_author": "The author of the book {} is",
    "film_director": "The director of the film {} is",
    "element_symbol": "On the periodic table, the symbol for {} is",
    "painting_artist": "The artist who painted {} is",
}
PARA = dict(HAND_PARA)
for rel, mine in LRE.items():
    alts = [t for t in json.load(open(f"data/lre_factual/{rel}.json"))["prompt_templates"] if t != mine]
    if alts:
        PARA[rel] = alts[0]
ANS = {}
for r in FACTS:
    ANS.setdefault(r["relation"], set()).add(r["answer"])


def gen_says(tok, model, prompts, answers):
    hits = []
    for s in range(0, len(prompts), 64):
        batch, _, _ = encode(tok, prompts[s : s + 64])
        c, _ = generate(model, tok, batch)
        hits += [says(ci, a) for ci, a in zip(c, answers[s : s + 64])]
    return hits


@torch.no_grad()
def answer_logprob(tok, model, prompt, cands):
    """Mean log-prob per token of ' ' + candidate after the prompt, for each candidate."""
    texts = [prompt + " " + c for c in cands]
    plen = len(tok(prompt)["input_ids"])
    enc = tok(texts, return_tensors="pt", padding=True)
    mask = enc["attention_mask"]
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    logits = model(**to_dev({"input_ids": enc["input_ids"], "attention_mask": mask, "position_ids": pos})).logits
    lp = torch.log_softmax(logits.float(), -1).cpu()
    out, T = [], mask.shape[1]
    for i in range(len(texts)):
        start = T - int(mask[i].sum())  # left padding
        ids = enc["input_ids"][i]
        vals = [lp[i, t - 1, ids[t]].item() for t in range(start + plen, T)]
        out.append(np.mean(vals) if vals else -1e9)
    return out


out = {}
sel = selected_layers()
for B in args.recipients:
    tok, model = load(B)
    donors = [m for m in BASE4 if m != B]
    misses = [i for i in F if not recall(B)[i]["recalled"] and any(recall(A)[i]["recalled"] for A in donors)]
    shots = {}
    for r in FACTS:
        if recall(B)[r["id"]]["recalled"] and split_of(r["subject"]) == "train":
            shots.setdefault(r["relation"], []).append(r)
    p3, answers = [], []
    for i in misses:
        r = F[i]
        pool = sorted(
            [s for s in shots.get(r["relation"], []) if s["id"] != i], key=lambda s: _h(str(i) + s["subject"])
        )[:3]
        p3.append("".join(f"{fact_prompt(s)[0]} {s['answer']}.\n" for s in pool) + fact_prompt(r)[0])
        answers.append(r["answer"])
    ok3 = gen_says(tok, model, p3, answers)
    pp = [
        PARA[F[i]["relation"]].format(F[i]["subject"]) if F[i]["relation"] in PARA else fact_prompt(F[i])[0]
        for i in misses
    ]
    okp = gen_says(tok, model, pp, answers)
    okr = []
    for k, i in enumerate(misses):
        if ok3[k] or okp[k]:
            okr.append(False)
            continue
        r = F[i]
        others = sorted(ANS[r["relation"]] - {r["answer"]}, key=lambda a: _h(str(i) + a))[:49]
        lps = answer_logprob(tok, model, fact_prompt(r)[0], [r["answer"]] + others)
        okr.append(bool(np.argmax(lps) == 0) and len(others) >= 9)
    dark = {i for k, i in enumerate(misses) if ok3[k] or okp[k] or okr[k]}
    res_B = {
        "n_misses_any_donor": len(misses),
        "n_dark_any_donor": len(dark),
        "checks": {"three_shot": int(sum(ok3)), "paraphrase": int(sum(okp)), "rank_only": int(sum(okr))},
    }
    for A in donors:
        lA, lB = sel[f"{A}->{B}"]["lA"], sel[f"{A}->{B}"]["lB"]
        ids = [i for i in misses if recall(A)[i]["recalled"]]
        dk = [i for i in ids if i in dark]
        fit = fact_rotation(A, B, lA, lB)
        maps = {
            "rotation": fit,
            "random_rotation": random_rotation_like(fit, 0),
            "shuffled_pairs": fact_rotation(A, B, lA, lB, shuffle_seed=0),
        }
        r = {"layers": [lA, lB], "n_misses": len(ids), "n_dark": len(dk), "recovered": {}, "examples": []}
        for name, m in maps.items():
            hits, conts = [], []
            for s in range(0, len(dk), 64):
                chunk = dk[s : s + 64]
                ps, es = zip(*[fact_prompt(F[i]) for i in chunk])
                batch, _, subj = encode(tok, list(ps), list(es))
                with swap_hook(model, lB, subj, torch.as_tensor(apply_map(m, K(A, chunk, lA)))):
                    c, _ = generate(model, tok, batch)
                conts += c
                hits += [says(ci, F[i]["answer"]) for ci, i in zip(c, chunk)]
            r["recovered"][name] = {
                "hits": int(sum(hits)),
                "rate": float(np.mean(hits)) if hits else float("nan"),
                "ci": boot_ci(hits),
            }
            if name == "rotation":
                r["examples"] = [
                    {
                        "prompt": fact_prompt(F[i])[0],
                        "answer": F[i]["answer"],
                        "own": recall(B)[i]["cont"],
                        "rotated": c,
                    }
                    for i, c, h in zip(dk, conts, hits)
                    if h
                ][:15]
        res_B[A] = r
        print(
            f"dark {A}->{B}: misses {len(ids)} dark {len(dk)} recovered "
            + " ".join(f"{k} {v['hits']}" for k, v in r["recovered"].items()),
            flush=True,
        )
    out[B] = res_B
    (RESULTS / "dark.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    del model
    if DEVICE == "mps":
        torch.mps.empty_cache()
