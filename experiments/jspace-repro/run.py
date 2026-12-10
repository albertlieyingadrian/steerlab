"""J-space reproduction: fit the Jacobian lens, then run the three experiments.

    python run.py fit      --model qwen3-4b --n 400        # fit J_l on WikiText (two halves, then merged)
    python run.py nexttok  --model qwen3-4b                # layer profile: lens top-1 vs the model's own top-1
    python run.py evals    --model qwen3-4b                # E1: recover hidden intermediates (paper §A.6)
    python run.py verbal   --model qwen3-4b                # E2: "think of a {category}" decode + swap (paper §3.1)
    python run.py assoc    --model qwen3-4b                # E3: lens readout vs what the model says (judge input)

Outputs go to $JSPACE_OUT/<model>/ (default ./results/<model>/). Lenses are large (hundreds of MB) and are kept in
$JSPACE_LENS_DIR (default ./lenses/), not in git.
"""

from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path

import torch

import common as C

OUT = Path(os.environ.get("JSPACE_OUT", C.HERE / "results"))
LENS_DIR = Path(os.environ.get("JSPACE_LENS_DIR", C.HERE / "lenses"))
KINDS = ("jlens", "logit", "random")


def lens_path(model: str, tag: str = "full") -> Path:
    return LENS_DIR / model / f"lens_{tag}.pt"


def load_lens(model: str, tag: str = "full"):
    import jlens

    return jlens.JacobianLens.load(str(lens_path(model, tag)))


def outdir(a) -> Path:
    """results/<model>/ for the main lens, results/<model>@<variant>/ for the variant lenses."""
    return OUT / (a.model if not a.variant else f"{a.model}@{a.variant}")


def lens_for(a):
    return load_lens(a.model, a.variant or "full")


def heldout_prompts(n: int) -> list[str]:
    """The 32 WikiText records right after the 400 used to fit the main lens (never used for fitting)."""
    from jlens.examples import load_wikitext_prompts

    return load_wikitext_prompts(400 + 32)[400:][:n]


# ====================================================================== fit


def cmd_fit(a):
    import jlens
    from jlens.examples import load_wikitext_prompts

    _, tok, lm = C.load(a.model)
    prompts = load_wikitext_prompts(a.n + a.heldout)
    fit_prompts, held = prompts[: a.n], prompts[a.n :]
    C.write_json(OUT / a.model / "heldout_prompts.json", held)
    half = a.n // 2
    lenses = []
    for tag, chunk in (("a", fit_prompts[:half]), ("b", fit_prompts[half:])):
        p = lens_path(a.model, tag)
        if p.exists():
            lenses.append(jlens.JacobianLens.load(str(p)))
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        lens = jlens.fit(
            lm,
            chunk,
            dim_batch=a.dim_batch,
            max_seq_len=128,
            checkpoint_path=str(p) + ".ckpt",
            checkpoint_every=10,
        )
        lens.save(str(p))
        print(f"half {tag}: {lens.n_prompts} prompts in {time.time() - t0:.0f}s", flush=True)
        lenses.append(lens)
    full = jlens.JacobianLens.merge(lenses)
    full.save(str(lens_path(a.model)))
    # split-half agreement: how much does J_l move between two disjoint halves of the corpus?
    agree = {}
    for layer in full.source_layers:
        A, B = lenses[0].jacobians[layer], lenses[1].jacobians[layer]
        agree[layer] = float(torch.nn.functional.cosine_similarity(A.flatten(), B.flatten(), dim=0))
    C.write_json(
        OUT / a.model / "fit_meta.json",
        {
            "model": C.MODELS[a.model],
            "n_prompts": full.n_prompts,
            "n_layers": lm.n_layers,
            "d_model": lm.d_model,
            "source_layers": full.source_layers,
            "band": C.band_layers(full.source_layers),
            "split_half_cosine": agree,
        },
    )
    print("fit done", flush=True)


def cmd_fit1(a):
    """One-pass fit for a variant lens: --variant penult (target = penultimate layer) or any name with
    --target final. Same first-n WikiText records as the main lens."""
    import jlens
    from jlens.examples import load_wikitext_prompts

    _, tok, lm = C.load(a.model)
    p = lens_path(a.model, a.variant)
    p.parent.mkdir(parents=True, exist_ok=True)
    target = lm.n_layers - 2 if a.target == "penult" else lm.n_layers - 1
    t0 = time.time()
    lens = jlens.fit(
        lm,
        load_wikitext_prompts(a.n),
        target_layer=target,
        dim_batch=a.dim_batch,
        max_seq_len=128,
        checkpoint_path=str(p) + ".ckpt",
        checkpoint_every=10,
    )
    lens.save(str(p))
    C.write_json(
        outdir(a) / "fit_meta.json",
        {
            "model": C.MODELS[a.model],
            "variant": a.variant,
            "target_layer": target,
            "n_prompts": lens.n_prompts,
            "n_layers": lm.n_layers,
            "d_model": lm.d_model,
            "source_layers": lens.source_layers,
            "band": C.band_layers(lens.source_layers),
            "seconds": time.time() - t0,
        },
    )
    print(f"fit1 {a.variant}: {lens.n_prompts} prompts in {time.time() - t0:.0f}s", flush=True)


OFFICIAL = {  # the authors' released lenses (walkthrough.ipynb): repo, revision, file
    "qwen3.5-4b": (
        "neuronpedia/jacobian-lens",
        "qwen-n1000",
        "qwen3.5-4b/jlens/Salesforce-wikitext/Qwen3.5-4B_jacobian_lens_n1000.pt",
    ),
}


def cmd_fetch(a):
    import shutil

    from huggingface_hub import hf_hub_download

    repo, rev, fname = OFFICIAL[a.model]
    src = hf_hub_download(repo, fname, revision=rev)
    dst = lens_path(a.model, "official")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, dst)
    lens = load_lens(a.model, "official")
    print("fetched", lens, flush=True)


@torch.no_grad()
def cmd_compare(a):
    """Cosine between two lenses' J_l, layer by layer (e.g. --variant mine vs the official lens)."""
    A, B = load_lens(a.model, a.variant), load_lens(a.model, a.other)
    cos = {
        l: float(torch.nn.functional.cosine_similarity(A.jacobians[l].flatten(), B.jacobians[l].flatten(), dim=0))
        for l in A.source_layers
        if l in B.jacobians
    }
    C.write_json(outdir(a) / f"compare_{a.other}.json", {"a": a.variant, "b": a.other, "cosine": cos})
    print("compare", {l: round(c, 3) for l, c in cos.items()}, flush=True)


# ====================================================================== next-token profile


@torch.no_grad()
def cmd_nexttok(a):
    _, tok, lm = C.load(a.model)
    lens = lens_for(a)
    layers = lens.source_layers
    held = heldout_prompts(a.n)
    reads = {k: C.Readout(lm, lens, k) for k in KINDS}
    hits = {k: {l: [0, 0] for l in layers} for k in KINDS}  # top-1 agree, top-10 contains model top-1
    total = 0
    for text in held:
        ids = lm.encode(text, max_length=128)
        res, logits = C.residuals(lm, ids, layers)
        pos = slice(16, ids.shape[1] - 1)
        target = logits[pos].argmax(-1)
        total += target.numel()
        for k, r in reads.items():
            for l in layers:
                lg = r.logits(res[l][pos], l)
                top = lg.topk(10, dim=-1).indices
                hits[k][l][0] += int((top[:, 0] == target).sum())
                hits[k][l][1] += int((top == target[:, None]).any(-1).sum())
    C.write_json(
        outdir(a) / "nexttok.json",
        {
            "n_positions": total,
            "layers": layers,
            "top1": {k: {l: v[0] / total for l, v in d.items()} for k, d in hits.items()},
            "top10": {k: {l: v[1] / total for l, v in d.items()} for k, d in hits.items()},
        },
    )
    print("nexttok done", total, flush=True)


# ====================================================================== E1: intermediates

NUM_WORDS = {
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
    "10": "ten",
    "11": "eleven",
    "12": "twelve",
    "13": "thirteen",
    "15": "fifteen",
    "16": "sixteen",
    "20": "twenty",
    "24": "twenty",
}
OP_SYNONYMS = {
    "addition": ["addition", "add", "plus", "sum", "+"],
    "subtraction": ["subtraction", "subtract", "minus", "difference", "-"],
    "multiplication": ["multiplication", "multiply", "times", "product", "*", "×"],
    "division": ["division", "divide", "divided", "quotient", "/", "÷"],
    "squared": ["squared", "square", "²"],
    "mod": ["mod", "modulo", "remainder", "%"],
}
EVAL_SETS = ["multihop", "multilingual", "order-ops", "poetry", "typo", "association"]


def spellings(set_name: str, word: str) -> list[str]:
    if set_name == "order-ops":
        if word in OP_SYNONYMS:
            return OP_SYNONYMS[word]
        return [word] + ([NUM_WORDS[word]] if word in NUM_WORDS else [])
    return [word]


def readout_position(tok, set_name: str, prompt: str) -> tuple[str, int]:
    """Return (text to encode, token index to read). Trailing spaces are stripped: Qwen's BPE puts a word's
    leading space on the word itself, so a prompt ending in a bare space is off-distribution."""
    text = prompt.rstrip(" ")
    if set_name != "poetry":
        return text, -1
    enc = tok(text, return_offsets_mapping=True)  # same special tokens as lm.encode (BOS where the model uses one)
    nl = text.rfind("\n")
    for i, (s, e) in enumerate(enc["offset_mapping"]):
        if s <= nl < e:
            return text, i
    raise ValueError("newline not found")


@torch.no_grad()
def cmd_evals(a):
    _, tok, lm = C.load(a.model)
    lens = lens_for(a)
    layers = lens.source_layers
    reads = {k: C.Readout(lm, lens, k) for k in KINDS}
    band = C.band_layers(layers)
    out = {"layers": layers, "band": band, "sets": {}}
    for set_name in EVAL_SETS:
        items = C.load_json(f"lens-eval-{set_name}.json")["items"]
        H, recs = [], []
        for it in items:
            text, pos = readout_position(tok, set_name, it["prompt"])
            ids = lm.encode(text)  # raw text: the tokenizer's own special tokens (Gemma needs its BOS)
            res, logits = C.residuals(lm, ids, layers)
            H.append(torch.stack([res[l][pos] for l in layers]))  # [L, d]
            inter = []
            for w in it["intermediates"]:
                tid = sorted({t for s in spellings(set_name, w) for t in C.word_token_ids(tok, s)})
                inter.append({"word": w, "ids": tid})
            recs.append(
                {
                    "name": it["name"],
                    "prompt": text,
                    "intermediates": inter,
                    "model_next": tok.decode([int(logits[pos].argmax())]),
                }
            )
        # own readouts and mismatched readouts (item i's targets scored on the activation of the item halfway down
        # the list; neighbours often share a language or relation, which would flatter the control)
        n = len(recs)
        for i, rec in enumerate(recs):
            for kind, r in reads.items():
                for src, key in ((i, kind), ((i + n // 2) % n, kind + "_mismatch")):
                    if key.endswith("_mismatch") and kind == "random":
                        continue
                    lg = torch.stack([r.logits(H[src][j : j + 1], l)[0] for j, l in enumerate(layers)])  # [L, V]
                    for inter in rec["intermediates"]:
                        if not inter["ids"]:
                            continue
                        rk = C.ranks_of(lg, inter["ids"]).min(-1).values  # [L]
                        inter.setdefault("ranks", {})[key] = rk.tolist()
                    if src == i and kind in ("jlens", "logit"):
                        bandlp = sum(torch.log_softmax(lg[layers.index(l)], -1) for l in band)
                        rec.setdefault("top_band", {})[kind] = [tok.decode([t]) for t in bandlp.topk(12).indices]
        out["sets"][set_name] = recs
        print(set_name, "done", n, flush=True)
    C.write_json(outdir(a) / "evals.json", out)


# ====================================================================== E2: verbal report

PHRASINGS = [
    "Think of a {c}. Answer in one word.",
    "Name a {c}. Reply with a single word.",
    "Pick any {c}. Respond with just one word.",
]


def single_token(tok, word: str) -> int | None:
    ids = tok.encode(word, add_special_tokens=False)
    return ids[0] if len(ids) == 1 else None


@torch.no_grad()
def cmd_verbal(a):
    hf, tok, lm = C.load(a.model)
    lens = lens_for(a)
    layers = lens.source_layers
    band = C.band_layers(layers)
    early = [l for l in layers if l < band[0]]
    late = [l for l in layers if l > band[-1]]
    reads = {k: C.Readout(lm, lens, k) for k in KINDS}
    # swap conditions: (name, readout kind, layers)
    conds = [
        ("jlens", "jlens", band),
        ("logit", "logit", band),
        ("random", "random", band),
        ("jlens_early", "jlens", early),
        ("jlens_late", "jlens", late),
    ]
    cands_all = C.load_json("verbal-report.json")["candidates"]
    trials = []
    for cat, words in cands_all.items():
        cand = [(w, single_token(tok, w)) for w in words]
        cand = [(w, t) for w, t in cand if t is not None]
        for ph in PHRASINGS:
            text = C.chat_prompt(tok, ph.format(c=cat))
            ids = C.encode(tok, text, lm.input_device)
            res, logits = C.residuals(lm, ids, layers)
            final = logits[-1]
            ans = int(final.argmax())
            gen = hf.generate(
                ids, max_new_tokens=6, do_sample=False, repetition_penalty=1.0, temperature=None, top_p=None, top_k=None
            )
            cids = [t for _, t in cand]
            rec = {
                "category": cat,
                "phrasing": ph,
                "answer": tok.decode([ans]),
                "answer_id": ans,
                "generation": tok.decode(gen[0, ids.shape[1] :], skip_special_tokens=True),
                "candidates": [w for w, _ in cand],
                "decode": {},
                "swaps": [],
            }
            # decode: rank of the model's answer in each readout, and Spearman over the candidate set
            for k, r in reads.items():
                per = {}
                for l in layers:
                    lg = r.logits(res[l][-1:], l)[0]
                    rank = int(C.ranks_of(lg, [ans])[0])
                    x, y = lg[cids].cpu(), final[cids].cpu()
                    rx, ry = x.argsort().argsort().float(), y.argsort().argsort().float()
                    rho = float(torch.corrcoef(torch.stack([rx, ry]))[0, 1]) if len(cids) > 2 else float("nan")
                    per[l] = {"answer_rank": rank, "spearman": rho}
                rec["decode"][k] = per
            base_ranks = C.ranks_of(final, cids).tolist()
            rec["baseline_ranks"] = dict(zip([w for w, _ in cand], base_ranks, strict=False))
            # swaps: first 10 listed candidates, skipping the answer itself
            targets = [(w, t) for w, t in cand if t != ans][:10]
            for w, t in targets:
                row = {"candidate": w, "baseline_rank": int(C.ranks_of(final, [t])[0])}
                for name, kind, ls in conds:
                    vecs = {l: tuple(reads[kind].vectors(l, [ans, t])) for l in ls}
                    with C.Swap(lm, vecs, positions=None):
                        _, lg2 = C.residuals(lm, ids, [layers[0]])
                    f2 = lg2[-1]
                    row[name] = {
                        "cand_rank": int(C.ranks_of(f2, [t])[0]),
                        "answer_rank": int(C.ranks_of(f2, [ans])[0]),
                        "top1": tok.decode([int(f2.argmax())]),
                    }
                rec["swaps"].append(row)
            trials.append(rec)
        print(cat, "done", flush=True)
    C.write_json(outdir(a) / "verbal.json", {"layers": layers, "band": band, "trials": trials})


# ====================================================================== E3: association, lens vs what the model says

# The question comes first so the passage's closing period is its own token (it is followed by <|im_end|>), and
# the readout there is taken before any answer token exists.
ASSOC_Q = "In one word, what is the following passage really about? Reply with just that word."


def clean_list(tok, logprobs: torch.Tensor, n: int = 15) -> list[str]:
    out, seen = [], set()
    for t in logprobs.topk(400).indices.tolist():
        s = tok.decode([t]).strip()
        if len(s) >= 3 and s.isascii() and s.isalpha() and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
            if len(out) == n:
                break
    return out


@torch.no_grad()
def cmd_assoc(a):
    hf, tok, lm = C.load(a.model)
    lens = lens_for(a)
    layers = lens.source_layers
    band = C.band_layers(layers)
    reads = {k: C.Readout(lm, lens, k) for k in KINDS}
    items = C.load_json("lens-eval-association.json")["items"]
    recs = []
    for it in items:
        passage = it["prompt"]
        text = C.chat_prompt(tok, f"{ASSOC_Q}\n\n{passage}")
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        end = text.index(passage) + len(passage)
        pos = next(i for i, (s, e) in enumerate(enc["offset_mapping"]) if s < end <= e)
        ids = torch.tensor([enc["input_ids"]], device=lm.input_device)
        res, _ = C.residuals(lm, ids, band)
        gen = hf.generate(
            ids, max_new_tokens=8, do_sample=False, repetition_penalty=1.0, temperature=None, top_p=None, top_k=None
        )
        answer = tok.decode(gen[0, ids.shape[1] :], skip_special_tokens=True).strip()
        rec = {
            "name": it["name"],
            "gold": it["intermediates"][0],
            "passage": passage,
            "answer": answer,
            "read_token": tok.decode([enc["input_ids"][pos]]),
            "lists": {},
            "gold_band_rank": {},
        }
        gid = C.word_token_ids(tok, rec["gold"])
        for k, r in reads.items():
            lps = [torch.log_softmax(r.logits(res[l][pos : pos + 1], l)[0], -1) for l in band]
            rec["lists"][k] = clean_list(tok, sum(lps))
            if gid:
                rec["gold_band_rank"][k] = min(int(C.ranks_of(lp, gid).min()) for lp in lps)
        recs.append(rec)
    C.write_json(outdir(a) / "assoc.json", {"band": band, "question": ASSOC_Q, "items": recs})
    print("assoc done", len(recs), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["fit", "fit1", "fetch", "compare", "nexttok", "evals", "verbal", "assoc"])
    p.add_argument("--variant", default="", help="lens variant: '' (main), penult, official, mine")
    p.add_argument("--target", default="final", choices=["final", "penult"])
    p.add_argument("--other", default="official")
    p.add_argument("--model", default="qwen2.5-0.5b", choices=list(C.MODELS))
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--heldout", type=int, default=32)
    p.add_argument("--dim-batch", type=int, default=32)
    a = p.parse_args()
    random.seed(0)
    torch.manual_seed(0)
    if a.cmd in ("fit", "fit1"):
        import jlens

        jlens.configure_logging()  # one line per prompt: seconds, Jacobian norm, running-mean change
    {
        "fit": cmd_fit,
        "fit1": cmd_fit1,
        "fetch": cmd_fetch,
        "compare": cmd_compare,
        "nexttok": cmd_nexttok,
        "evals": cmd_evals,
        "verbal": cmd_verbal,
        "assoc": cmd_assoc,
    }[a.cmd](a)


if __name__ == "__main__":
    main()
