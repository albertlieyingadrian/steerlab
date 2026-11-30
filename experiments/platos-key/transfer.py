"""Step 2: the replication. For each ordered pair (donor A -> recipient B) of base models:

1. keep facts both models recall; split by subject (60/20/20 train/val/test, by a hash of the subject, so every pair
   uses the same split);
2. build swap pairs inside each split: a recipient prompt (fact f2) and a donor fact f1 of the same relation with a
   different answer;
3. fit the rotation + scale on training keys at every layer pair (lA, lB) in the first 70% of each model, and pick
   the pair with the best validation transfer (next-token check: the recipient's top token is the first token of the
   donor's answer);
4. on test pairs, generate 10 tokens greedily and count a hit when the recipient's continuation starts with the
   donor's answer. Conditions: rotation, self-swap (B's own key for f1), no swap, random rotation, shuffled-pair
   rotation, ridge (alpha picked on validation), and rotations in the top-k principal components;
5. chaining A -> M -> B against direct A -> B on facts all three recall.

Writes results/transfer_<A>_<B>.json, results/selected_layers.json, results/chain.json.
Usage: python transfer.py [--recipients q05 q15 l1 g2] [--models q05 q15 l1 g2]
"""

import argparse
import hashlib
import json
import time

import numpy as np
import torch

from common import (
    CACHE,
    RESULTS,
    apply_map,
    boot_ci,
    encode,
    fact_prompt,
    fit_pca_rotation,
    fit_ridge,
    fit_rotation,
    generate,
    load,
    next_token,
    random_rotation_like,
    says,
    swap_hook,
)

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["q05", "q15", "l1", "g2"])
ap.add_argument("--recipients", nargs="+", default=None)
ap.add_argument("--max_depth", type=float, default=0.7)
ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--no_chain", action="store_true")
args = ap.parse_args()
MODELS = args.models
RECIPIENTS = args.recipients or MODELS

facts = [json.loads(line) for line in open("data/facts.jsonl")]
F = {r["id"]: r for r in facts}
recall = {m: {r["id"]: r for r in map(json.loads, open(RESULTS / f"recall_{m}.jsonl"))} for m in MODELS}
keys = {m: np.load(CACHE / f"keys_{m}.npy", mmap_mode="r") for m in MODELS}
NL = {m: keys[m].shape[1] - 1 for m in MODELS}


def split_of(subject):
    h = int(hashlib.sha256(subject.encode()).hexdigest(), 16) % 10
    return "train" if h < 6 else ("val" if h < 8 else "test")


CAP = 250  # at most this many facts per relation, so native language (700+ known facts) does not dominate


def _h(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def known(*ms):
    ids = [i for i in F if all(recall[m][i]["recalled"] for m in ms)]
    by_rel = {}
    for i in sorted(ids, key=lambda i: _h("cap" + F[i]["subject"])):
        by_rel.setdefault(F[i]["relation"], []).append(i)
    return sorted(i for rel in by_rel.values() for i in rel[:CAP])


def swap_pairs(ids, recipient, seed):
    """One donor fact per recipient fact: same relation, different answer, different first token in the recipient."""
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
            and recall[recipient][j]["first_tok"] != recall[recipient][i]["first_tok"]
        ]
        if cands:
            pairs.append((int(rng.choice(cands)), i))  # (donor fact f1, recipient prompt f2)
    return pairs


def K(m, ids, layer):
    return np.asarray(keys[m][ids, layer], dtype=np.float32)


def grid(m):
    return list(range(1, int(np.ceil(args.max_depth * NL[m])) + 1))


class Recipient:
    def __init__(self, m):
        self.m = m
        self.tok, self.model = load(m)

    def batch(self, prompt_ids):
        ps, es = zip(*[fact_prompt(F[i]) for i in prompt_ids])
        return encode(self.tok, list(ps), list(es))

    def top1(self, pairs, layer, vecs):
        """Fraction of pairs whose next token is the donor answer's first token, with vecs swapped in."""
        hits = []
        for s in range(0, len(pairs), args.bs):
            chunk = pairs[s : s + args.bs]
            batch, _, subj = self.batch([p[1] for p in chunk])
            v = torch.as_tensor(np.asarray(vecs[s : s + args.bs]))
            with swap_hook(self.model, layer, subj, v):
                nt = next_token(self.model, batch)
            target = torch.tensor([recall[self.m][p[0]]["first_tok"] for p in chunk])
            hits += (nt == target).tolist()
        return float(np.mean(hits)) if hits else float("nan")

    def gen(self, pairs, layer, vecs):
        """Per-pair hit (continuation starts with the donor's answer) and the continuations."""
        hits, conts = [], []
        for s in range(0, len(pairs), 64):
            chunk = pairs[s : s + 64]
            batch, _, subj = self.batch([p[1] for p in chunk])
            if vecs is None:
                c, _ = generate(self.model, self.tok, batch)
            else:
                with swap_hook(self.model, layer, subj, torch.as_tensor(np.asarray(vecs[s : s + 64]))):
                    c, _ = generate(self.model, self.tok, batch)
            conts += c
            hits += [says(ci, F[p[0]]["answer"]) for ci, p in zip(c, chunk)]
        return hits, conts


def summarize(h):
    return {"rate": float(np.mean(h)) if h else float("nan"), "n": len(h), "hits": int(np.sum(h)), "ci": boot_ci(h)}


selected_path = RESULTS / "selected_layers.json"
selected = json.loads(selected_path.read_text()) if selected_path.exists() else {}

for B in RECIPIENTS:
    t0 = time.time()
    R = Recipient(B)
    for A in [m for m in MODELS if m != B]:
        ids = known(A, B)
        split = {s: [i for i in ids if split_of(F[i]["subject"]) == s] for s in ("train", "val", "test")}
        tr = split["train"]
        val_pairs = swap_pairs(split["val"], B, 1)
        test_pairs = swap_pairs(split["test"], B, 2)
        donor_v = [p[0] for p in val_pairs]

        # layer search: rotation fit on train keys at (lA, lB), scored on validation swaps
        # coarse pass on every second layer, then every neighbour of the best coarse pair
        scores = {}

        def score(la, lb):
            if (la, lb) not in scores:
                m = fit_rotation(K(A, tr, la), K(B, tr, lb))
                scores[(la, lb)] = R.top1(val_pairs, lb, apply_map(m, K(A, donor_v, la)))

        for lb in grid(B)[::2]:
            for la in grid(A)[::2]:
                score(la, lb)
        ca, cb = max(scores, key=scores.get)
        for la in range(ca - 1, ca + 2):
            for lb in range(cb - 1, cb + 2):
                if la in grid(A) and lb in grid(B):
                    score(la, lb)
        (lA, lB) = max(scores, key=scores.get)
        self_val = {lb: R.top1(val_pairs, lb, K(B, donor_v, lb)) for lb in grid(B)}
        best_self_lB = max(self_val, key=self_val.get)

        ZA, ZB = K(A, tr, lA), K(B, tr, lB)
        rot = fit_rotation(ZA, ZB)
        rng = np.random.default_rng(0)
        shuf = fit_rotation(ZA[rng.permutation(len(ZA))], ZB)
        rand = random_rotation_like(rot, 0)
        alphas = [1e-2, 1e-1, 1, 10, 100, 1e3, 1e4]
        ridge_val = {
            a: R.top1(val_pairs, lB, apply_map(fit_ridge(ZA, ZB, a * len(ZA)), K(A, donor_v, lA))) for a in alphas
        }
        a_best = max(ridge_val, key=ridge_val.get)
        ridge = fit_ridge(ZA, ZB, a_best * len(ZA))

        d_test = [p[0] for p in test_pairs]
        DA = K(A, d_test, lA)
        conds = {
            "rotation": (lB, apply_map(rot, DA)),
            "self_swap": (lB, K(B, d_test, lB)),
            "self_swap_best_layer": (best_self_lB, K(B, d_test, best_self_lB)),
            "random_rotation": (lB, apply_map(rand, DA)),
            "shuffled_pairs": (lB, apply_map(shuf, DA)),
            "ridge": (lB, apply_map(ridge, DA)),
        }
        for k in (16, 32, 64, 128, 256, 512):
            if k < len(tr):
                conds[f"pca_{k}"] = (lB, apply_map(fit_pca_rotation(ZA, ZB, k), DA))
        out = {
            "donor": A,
            "recipient": B,
            "layers": [lA, lB],
            "depth": [lA / NL[A], lB / NL[B]],
            "n_layers": [NL[A], NL[B]],
            "n_known": len(ids),
            "n_train": len(tr),
            "n_val_pairs": len(val_pairs),
            "n_test_pairs": len(test_pairs),
            "val_scores": {f"{a},{b}": v for (a, b), v in scores.items()},
            "self_val": self_val,
            "self_best_layer": best_self_lB,
            "ridge_val": ridge_val,
            "ridge_alpha": a_best,
            "scale": float(rot["s"]),
            "test": {},
            "examples": [],
        }
        for name, (layer, vecs) in conds.items():
            h, c = R.gen(test_pairs, layer, vecs)
            out["test"][name] = summarize(h)
            if name == "rotation":
                hits_rot, conts_rot = h, c
        h, _ = R.gen(test_pairs, lB, None)
        out["test"]["no_swap"] = summarize(h)
        for (f1, f2), hit, cr in list(zip(test_pairs, hits_rot, conts_rot))[:40]:
            out["examples"].append(
                {
                    "donor_fact": F[f1]["template"].format(F[f1]["subject"]),
                    "donor_answer": F[f1]["answer"],
                    "recipient_prompt": F[f2]["template"].format(F[f2]["subject"]),
                    "recipient_answer": F[f2]["answer"],
                    "rotated": cr,
                    "hit": hit,
                }
            )
        (RESULTS / f"transfer_{A}_{B}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
        selected[f"{A}->{B}"] = {"lA": lA, "lB": lB}
        selected_path.write_text(json.dumps(selected, indent=1))
        t = out["test"]
        print(
            f"{A}->{B} L=({lA},{lB}) known={len(ids)} test={len(test_pairs)} rot={t['rotation']['rate']:.3f} "
            f"self={t['self_swap']['rate']:.3f} rand={t['random_rotation']['rate']:.3f} "
            f"shuf={t['shuffled_pairs']['rate']:.3f} none={t['no_swap']['rate']:.3f} "
            f"ridge={t['ridge']['rate']:.3f} [{time.time() - t0:.0f}s]",
            flush=True,
        )

    # chaining A -> M -> B against direct A -> B (B is the endpoint loaded here)
    if args.no_chain:
        del R
        continue
    chain_path = RESULTS / "chain.json"
    chains = json.loads(chain_path.read_text()) if chain_path.exists() else {}
    for A in [m for m in MODELS if m != B]:
        if f"{A}->{B}" not in selected:
            continue
        lA, lB = selected[f"{A}->{B}"]["lA"], selected[f"{A}->{B}"]["lB"]
        trAB = [i for i in known(A, B) if split_of(F[i]["subject"]) == "train"]
        direct = fit_rotation(K(A, trAB, lA), K(B, trAB, lB))
        for M in [m for m in MODELS if m not in (A, B)]:
            ids3 = known(A, M, B)
            val3 = swap_pairs([i for i in ids3 if split_of(F[i]["subject"]) == "val"], B, 3)
            test3 = swap_pairs([i for i in ids3 if split_of(F[i]["subject"]) == "test"], B, 4)
            trAM = [i for i in known(A, M) if split_of(F[i]["subject"]) == "train"]
            trMB = [i for i in known(M, B) if split_of(F[i]["subject"]) == "train"]

            def chain_vecs(lM, donors):
                m1 = fit_rotation(K(A, trAM, lA), K(M, trAM, lM))
                m2 = fit_rotation(K(M, trMB, lM), K(B, trMB, lB))
                return apply_map(m2, apply_map(m1, K(A, donors, lA)))

            sc = {lM: R.top1(val3, lB, chain_vecs(lM, [p[0] for p in val3])) for lM in grid(M)}
            lM = max(sc, key=sc.get)
            dt = [p[0] for p in test3]
            hd, _ = R.gen(test3, lB, apply_map(direct, K(A, dt, lA)))
            hc, _ = R.gen(test3, lB, chain_vecs(lM, dt))
            chains[f"{A}->{M}->{B}"] = {
                "layers": [lA, lM, lB],
                "n_test": len(test3),
                "direct": summarize(hd),
                "chain": summarize(hc),
            }
            print(f"chain {A}->{M}->{B}: direct {np.mean(hd):.3f} chain {np.mean(hc):.3f} n={len(test3)}", flush=True)
            chain_path.write_text(json.dumps(chains, indent=1))
    del R
