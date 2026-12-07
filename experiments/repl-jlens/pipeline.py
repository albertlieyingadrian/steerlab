"""The GPU stages of the J-Lens loudness replication. Run inside Modal containers by modal_app.py:

    python pipeline.py gen     [--limit N] [--max-tokens T]   # vLLM: Qwen3-4B thinks about each grid, then answers
    python pipeline.py fit     [--n N] [--window W]           # jlens: fit J_l on the model's own grid chains
    python pipeline.py loud    [--limit N]                    # loudness at every layer x reasoning position, 3 lenses
    python pipeline.py label                                  # vLLM: forced answer ("local belief") at each selected position
    python pipeline.py acts                                   # residuals at l* (all labelled positions) and all layers (sweep)
    python pipeline.py probe                                  # linear and MLP probes, cross-selection, per-token scores, sweep

Everything is read from and written to $RJ_OUT (the Modal volume). Analysis that needs no GPU is in analyze.py.

Words used below
  chain     one reasoning chain: the model's thinking for one grid state (paper: "each step's chain is an example")
  position  one token inside the thinking (between <think> and </think>)
  P         the primary lens: the J-Lens fitted here on the model's own grid chains (as the paper does)
  W         the released J-Lens for Qwen3-4B, fitted by its authors on WikiText (neuronpedia/jacobian-lens)
  logit     the logit lens (J = identity)
  l*        the loudest layer for the direction signal under P (paper eq. 3)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
import zlib
from pathlib import Path

import numpy as np

import grid

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = Path(os.environ.get("RJ_OUT", HERE / "out"))
MODEL = "Qwen/Qwen3-4B"
THINK_START, THINK_END = 151667, 151668  # <think>, </think>
SUFFIX = '\n</think>\n\n{"action": "'  # closes the thinking and opens the answer, as the paper's forced "local belief"
WIKI_LENS = ("neuronpedia/jacobian-lens", "qwen3-4b/jlens/Salesforce-wikitext/Qwen3-4B_jacobian_lens.pt", "main")

N_TOP = 30  # positions kept per chain by each top-N criterion (paper: 20 for GPT-OSS-20B, 60 for Qwen3.6)
EVAL_SUB = 0.5  # share of held-out positions scored for the decile analysis (paper: every token / a 20% sample)
LENSES = ("P", "W", "logit")
SEEDS = (0, 1, 2)


def P(*parts) -> Path:
    p = OUT.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def chain_rng(cid: str, salt: str) -> random.Random:
    return random.Random(zlib.crc32(f"{salt}:{cid}".encode()))


def vocab() -> dict:
    return json.loads((DATA / "vocab_qwen3.json").read_text())


def states() -> dict[str, dict]:
    return {s["id"]: s for s in json.loads((DATA / "states.json").read_text())}


def chains(finished_only: bool = True) -> list[dict]:
    rows = read_jsonl(OUT / "gens" / "chains.jsonl")
    return [r for r in rows if r["think_end"] is not None] if finished_only else rows


def reasoning_positions(c: dict) -> np.ndarray:
    """Absolute indices (into prompt_ids + gen_ids) of the thinking tokens, strictly between <think> and </think>."""
    start = len(c["prompt_ids"]) + c["gen_ids"].index(THINK_START) + 1
    end = len(c["prompt_ids"]) + c["think_end"]
    return np.arange(start, end)


# ====================================================================================== gen


def stage_gen(a) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    tok = AutoTokenizer.from_pretrained(MODEL)
    todo = list(states().values())
    if a.limit:  # smoke: two states per (size, complexity) cell, one held out and one for training
        todo = [s for s in todo if s["id"].endswith(("-002", "-010"))][: a.limit]
    done = {r["id"] for r in read_jsonl(OUT / "gens" / "chains.jsonl")}
    todo = [s for s in todo if s["id"] not in done]
    log(f"gen: {len(todo)} states to run, {len(done)} already done, max_tokens={a.max_tokens}")
    if not todo:
        return
    prompts = []
    for s in todo:
        text = tok.apply_chat_template(
            [{"role": "user", "content": grid.user_message(s)}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        prompts.append(tok.encode(text, add_special_tokens=False))
    llm = LLM(
        MODEL,
        dtype="bfloat16",
        max_model_len=max(map(len, prompts)) + a.max_tokens + 16,
        gpu_memory_utilization=0.90,
        seed=0,
    )
    # Qwen3's recommended thinking-mode sampling, every field passed (lessons D1, D2); one sample per prompt
    sps = [
        SamplingParams(
            temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, repetition_penalty=1.0, max_tokens=a.max_tokens, seed=i
        )
        for i in range(len(todo))
    ]
    t0 = time.time()
    outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], sps)
    log(f"gen: {len(outs)} chains in {time.time() - t0:.0f}s")
    with P("gens", "chains.jsonl").open("a") as f:
        for s, p, o in zip(todo, prompts, outs, strict=True):
            g = list(o.outputs[0].token_ids)
            think_end = g.index(THINK_END) if THINK_END in g else None
            text = o.outputs[0].text
            m = re.search(r'"action"\s*:\s*"(UP|DOWN|LEFT|RIGHT)"', text.split("</think>")[-1]) if think_end else None
            f.write(
                json.dumps(
                    {
                        "id": s["id"],
                        "split": s["split"],
                        "prompt_ids": p,
                        "gen_ids": g,
                        "finish_reason": o.outputs[0].finish_reason,
                        "think_end": think_end,
                        "answer": m.group(1) if m else None,
                        "text": text,
                    }
                )
                + "\n"
            )
    rows = chains(finished_only=False)
    fin = [r for r in rows if r["think_end"] is not None]
    lens_ = sorted(r["think_end"] for r in fin)
    st = states()
    opt = sum(r["answer"] in st[r["id"]]["optimal"] for r in fin)
    log(
        f"gen: {len(fin)}/{len(rows)} finished thinking; thinking tokens median {lens_[len(lens_) // 2] if lens_ else 0}, "
        f"max {lens_[-1] if lens_ else 0}; answer optimal {opt}/{len(fin)}; no answer {sum(r['answer'] is None for r in fin)}"
    )


# ====================================================================================== fit


def _load_hf(jlens_wrap: bool = False):
    import torch
    import transformers

    hf = transformers.AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
    tok = transformers.AutoTokenizer.from_pretrained(MODEL)
    if jlens_wrap:
        import jlens

        return hf, tok, jlens.from_hf(hf, tok)
    return hf, tok, None


def stage_fit(a) -> None:
    """Fit J_l on the model's own grid chains (paper Appendix B), split into two halves for a stability check, and
    fetch the released WikiText lens for comparison."""
    import jlens
    import torch
    from huggingface_hub import hf_hub_download

    hf, tok, lm = _load_hf(jlens_wrap=True)
    st = states()
    train = [c for c in chains() if c["split"] == "train"]
    by_cell: dict[str, list[dict]] = {}
    for c in sorted(train, key=lambda c: c["id"]):
        by_cell.setdefault(c["id"].rsplit("-", 1)[0], []).append(c)
    per_cell = max(1, math.ceil(a.n / max(1, len(by_cell))))
    picked = [c for cell in sorted(by_cell) for c in by_cell[cell][:per_cell]][: a.n]
    texts, skips = [], []
    for c in picked:
        prompt_text = tok.decode(c["prompt_ids"], skip_special_tokens=False)
        # the shared instruction prefix is excluded from the average (paper: "exclude the 414-token instruction prefix")
        skips.append(len(tok.encode(prompt_text[: prompt_text.index(st[c["id"]]["grid"])], add_special_tokens=False)))
        texts.append(prompt_text + tok.decode(c["gen_ids"][: c["think_end"]], skip_special_tokens=False))
    skip = min(skips)
    max_len = skip + a.window
    log(
        f"fit: {len(picked)} contexts, skip_first={skip} (instruction prefix), window={a.window}, max_seq_len={max_len}"
    )
    halves = []
    for tag, chunk in (("a", texts[0::2]), ("b", texts[1::2])):
        out = P("lenses", f"grid_{tag}.pt")
        if out.exists():
            halves.append(jlens.JacobianLens.load(str(out)))
            continue
        t0 = time.time()
        lens = jlens.fit(
            lm,
            chunk,
            dim_batch=a.dim_batch,
            max_seq_len=max_len,
            skip_first=skip,
            checkpoint_path=str(out) + ".ckpt",
            checkpoint_every=4,
        )
        lens.save(str(out))
        log(
            f"fit: half {tag}: {lens.n_prompts} contexts in {time.time() - t0:.0f}s "
            f"({(time.time() - t0) / max(1, lens.n_prompts):.1f}s each)"
        )
        halves.append(lens)
    full = jlens.JacobianLens.merge(halves)
    full.save(str(P("lenses", "grid.pt")))
    wiki_path = P("lenses", "wiki.pt")
    if not wiki_path.exists():
        src = hf_hub_download(WIKI_LENS[0], WIKI_LENS[1], revision=WIKI_LENS[2])
        wiki_path.write_bytes(Path(src).read_bytes())
    wiki = jlens.JacobianLens.load(str(wiki_path))

    def cos(A, B):
        return float(torch.nn.functional.cosine_similarity(A.flatten().float(), B.flatten().float(), dim=0))

    meta = {
        "model": MODEL,
        "n_contexts": full.n_prompts,
        "skip_first": skip,
        "window": a.window,
        "max_seq_len": max_len,
        "dim_batch": a.dim_batch,
        "context_ids": [c["id"] for c in picked],
        "source_layers": full.source_layers,
        "wiki": {
            "repo": WIKI_LENS[0],
            "file": WIKI_LENS[1],
            "revision": WIKI_LENS[2],
            "n_prompts": wiki.n_prompts,
            "source_layers": wiki.source_layers,
        },
        "split_half_cosine": {l: cos(halves[0].jacobians[l], halves[1].jacobians[l]) for l in full.source_layers},
        "grid_vs_wiki_cosine": {
            l: cos(full.jacobians[l], wiki.jacobians[l]) for l in full.source_layers if l in wiki.jacobians
        },
    }
    P("results", "fit_meta.json").write_text(json.dumps(meta, indent=1))
    log(
        "fit: split-half cosine min",
        round(min(meta["split_half_cosine"].values()), 3),
        "grid-vs-wiki cosine median",
        round(float(np.median(list(meta["grid_vs_wiki_cosine"].values()))), 3),
    )


# ====================================================================================== hooks


class Recorder:
    """Records the output of every decoder block (the residual stream after block l), like jlens's recorder."""

    def __init__(self, hf):
        self.layers = hf.model.layers
        self.acts: dict[int, object] = {}
        self.handles = []

    def __enter__(self):
        for i, block in enumerate(self.layers):

            def hook(_m, _i, out, i=i):
                import torch

                self.acts[i] = (out if torch.is_tensor(out) else out[0])[0].detach()

            self.handles.append(block.register_forward_hook(hook))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()


def forward_all_layers(hf, ids: list[int]) -> dict[int, object]:
    import torch

    with torch.no_grad(), Recorder(hf) as rec:
        hf.model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False)
        return dict(rec.acts)


# ====================================================================================== loud


def stage_loud(a) -> None:
    """Loudness of each vocabulary at every layer and reasoning position, under each lens; then the loudest layer
    and the per-chain position selections (paper eq. 3). Neither step uses labels."""
    import torch

    from loudness import load_lens, loudness_many

    hf, tok, _ = _load_hf()
    n_layers = len(hf.model.layers)
    lenses = {
        "P": load_lens(str(OUT / "lenses" / "grid.pt")),
        "W": load_lens(str(OUT / "lenses" / "wiki.pt")),
        "logit": None,
    }
    lenses = {k: ({l: J.to("cuda") for l, J in v.items()} if v is not None else None) for k, v in lenses.items()}
    vb = vocab()
    vocabs = {"direction": vb["direction"]["ids"], "grid": vb["grid"]["ids"], "anchor": vb["direction_anchor"]["ids"]}
    rng = random.Random(7)
    subsets = {
        f"drop{i}": sorted(rng.sample(vb["direction"]["ids"], round(0.8 * len(vb["direction"]["ids"]))))
        for i in range(5)
    }  # paper: remove a random 20% of V_d, five draws, primary lens only
    action_ids = [vb["actions"][x] for x in grid.ACTIONS]
    todo = chains()
    if a.limit:
        todo = todo[: a.limit]
    means = {}
    mpath = P("loud", "chain_means.json")
    if mpath.exists():
        means = json.loads(mpath.read_text())
    t0 = time.time()
    for k, c in enumerate(todo):
        if c["id"] in means and (OUT / "loud" / f"{c['id']}.npz").exists():
            continue
        ids = c["prompt_ids"] + c["gen_ids"]
        R = reasoning_positions(c)
        acts = forward_all_layers(hf, ids)
        arrs: dict[str, np.ndarray] = {}
        for lname, lens in lenses.items():
            voc = {**vocabs, **(subsets if lname == "P" else {})}
            per = {v: np.zeros((n_layers, len(R)), np.float16) for v in voc}
            alp = np.zeros((n_layers, len(R), 4), np.float16)
            for layer in range(n_layers):
                res = loudness_many(
                    hf,
                    acts[layer][torch.as_tensor(R, device="cuda")],
                    layer,
                    voc,
                    lens=lens,
                    chunk=1024,
                    extra_ids=action_ids,
                )
                for v in voc:
                    per[v][layer] = res[v].numpy()
                alp[layer] = res["token_logprobs"].numpy()
            for v, x in per.items():
                arrs[f"{lname}|{v}"] = x
            arrs[f"{lname}|actions"] = alp
        np.savez(P("loud", f"{c['id']}.npz"), **arrs)
        means[c["id"]] = {key: x.astype(np.float32).mean(axis=1).tolist() for key, x in arrs.items() if x.ndim == 2}
        if k % 20 == 0 or k == len(todo) - 1:
            mpath.write_text(json.dumps(means))
            log(f"loud: {k + 1}/{len(todo)} chains, {time.time() - t0:.0f}s")
    mpath.write_text(json.dumps(means))

    # layer profiles: mean over chains of the mean over positions (paper eq. 3: E_x E_p)
    keys = next(iter(means.values())).keys()
    prof = {key: np.mean([means[c][key] for c in means], axis=0).tolist() for key in keys}
    lstar = {key: int(np.argmax(v)) for key, v in prof.items()}
    L = lstar["P|direction"]
    log(
        f"loud: l* (P, direction) = {L}; W {lstar['W|direction']}; logit {lstar['logit|direction']}; "
        f"P grid {lstar['P|grid']}; drop draws {[lstar[f'P|drop{i}'] for i in range(5)]}"
    )

    # selections at l*: top-N by P, by logit lens, by W, and N at random, per chain; plus a 50% held-out sample
    sel, lst = {}, {}
    for c in todo:
        z = np.load(OUT / "loud" / f"{c['id']}.npz")
        T = z["P|direction"].shape[1]
        n = min(N_TOP, T)
        s = {
            crit: sorted(np.argsort(-z[f"{lname}|direction"][L].astype(np.float32), kind="stable")[:n].tolist())
            for crit, lname in (("P", "P"), ("logit", "logit"), ("W", "W"))
        }
        s["random"] = sorted(chain_rng(c["id"], "random").sample(range(T), n))
        if c["split"] == "eval":
            s["sub"] = sorted(chain_rng(c["id"], "sub").sample(range(T), round(EVAL_SUB * T)))
        sel[c["id"]] = s
        for key in z.files:
            lst[f"{c['id']}|{key}"] = z[key][L]
    P("sel", "selections.json").write_text(json.dumps({"lstar": L, "n_top": N_TOP, "selections": sel}))
    np.savez(P("sel", "loud_lstar.npz"), **lst)
    P("results", "profiles.json").write_text(
        json.dumps({"profiles": prof, "lstar": lstar, "n_chains": len(means), "n_layers": n_layers}, indent=1)
    )


# ====================================================================================== label


def stage_label(a) -> None:
    """The paper's local-belief label: cut the thinking after position p, close it, open the answer, and take the
    action the model gives (greedy over the four action tokens)."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    tok = AutoTokenizer.from_pretrained(MODEL)
    suffix = tok.encode(SUFFIX, add_special_tokens=False)
    vb = vocab()
    action_ids = [vb["actions"][x] for x in grid.ACTIONS]
    sel = json.loads((OUT / "sel" / "selections.json").read_text())["selections"]
    cs = {c["id"]: c for c in chains() if c["id"] in sel}
    done = {r["id"] for r in read_jsonl(OUT / "labels" / "labels.jsonl")}
    todo = [cid for cid in cs if cid not in done]
    max_len = max(len(c["prompt_ids"]) + c["think_end"] for c in cs.values()) + len(suffix) + 8
    llm = LLM(
        MODEL, dtype="bfloat16", max_model_len=max_len, gpu_memory_utilization=0.90, enable_prefix_caching=True, seed=0
    )
    sp = SamplingParams(max_tokens=1, temperature=0.0, allowed_token_ids=action_ids, repetition_penalty=1.0)
    tok_to_action = {t: i for i, t in enumerate(action_ids)}
    log(f"label: {len(todo)} chains to label ({len(done)} done)")
    t0, n_req = time.time(), 0
    for b in range(0, len(todo), 16):  # 16 chains per batch keeps each chain's prefix in the cache
        batch = todo[b : b + 16]
        reqs, owners = [], []
        for cid in batch:
            c = cs[cid]
            ids = c["prompt_ids"] + c["gen_ids"]
            R = reasoning_positions(c)
            pos = sorted({p for v in sel[cid].values() for p in v})
            for p in pos:
                reqs.append(TokensPrompt(prompt_token_ids=ids[: R[p] + 1] + suffix))
            owners.append((cid, pos))
        outs = llm.generate(reqs, sp, use_tqdm=False)
        k = 0
        with P("labels", "labels.jsonl").open("a") as f:
            for cid, pos in owners:
                lab = [tok_to_action[outs[k + j].outputs[0].token_ids[0]] for j in range(len(pos))]
                k += len(pos)
                f.write(json.dumps({"id": cid, "pos": pos, "label": lab}) + "\n")
        n_req += len(reqs)
        log(f"label: {min(b + 16, len(todo))}/{len(todo)} chains, {n_req} labels, {time.time() - t0:.0f}s")


# ====================================================================================== acts


def stage_acts(a) -> None:
    """Residuals at l* for every labelled position, and at every layer for the P and random positions (sweep)."""
    import torch

    hf, _, _ = _load_hf()
    n_layers = len(hf.model.layers)
    meta = json.loads((OUT / "sel" / "selections.json").read_text())
    L, sel = meta["lstar"], meta["selections"]
    labels = {r["id"]: r for r in read_jsonl(OUT / "labels" / "labels.jsonl")}
    cs = [c for c in chains() if c["id"] in labels]
    rows_l, rows_s = [], []
    for c in cs:
        rows_l += [(c["id"], p) for p in labels[c["id"]]["pos"]]
        rows_s += [(c["id"], p) for p in sorted(set(sel[c["id"]]["P"]) | set(sel[c["id"]]["random"]))]
    d = hf.config.hidden_size
    XL = np.lib.format.open_memmap(P("acts", "lstar.npy"), mode="w+", dtype=np.float16, shape=(len(rows_l), d))
    XS = np.lib.format.open_memmap(
        P("acts", "sweep.npy"), mode="w+", dtype=np.float16, shape=(n_layers, len(rows_s), d)
    )
    il = is_ = 0
    t0 = time.time()
    for k, c in enumerate(cs):
        R = reasoning_positions(c)
        acts = forward_all_layers(hf, c["prompt_ids"] + c["gen_ids"])
        pl = labels[c["id"]]["pos"]
        XL[il : il + len(pl)] = acts[L][torch.as_tensor(R[pl], device="cuda")].float().cpu().numpy()
        il += len(pl)
        ps = sorted(set(sel[c["id"]]["P"]) | set(sel[c["id"]]["random"]))
        idx = torch.as_tensor(R[ps], device="cuda")
        for layer in range(n_layers):
            XS[layer, is_ : is_ + len(ps)] = acts[layer][idx].float().cpu().numpy()
        is_ += len(ps)
        if k % 50 == 0:
            log(f"acts: {k + 1}/{len(cs)} chains, {time.time() - t0:.0f}s")
    assert il == len(rows_l) and is_ == len(rows_s)
    XL.flush()
    XS.flush()
    P("acts", "index.json").write_text(json.dumps({"lstar": L, "rows_lstar": rows_l, "rows_sweep": rows_s}))
    log(f"acts: lstar {XL.shape}, sweep {XS.shape}, first value {float(XL[0, 0]):.4f}")


# ====================================================================================== probe


def balanced_acc(pred: np.ndarray, y: np.ndarray) -> float:
    cls = np.unique(y)
    return float(np.mean([(pred[y == k] == k).mean() for k in cls])) if len(y) else float("nan")


def train_probes(X, y, n_cls: int, arch: str, seed: int, epochs: int = 50, bs: int = 256):
    """Train K probes at once on X [K, N, d] (one per layer or dataset) with shared labels y [N].

    Paper recipe (Appendix B): per-dimension standardisation with training statistics; linear = multinomial
    logistic regression; MLP = one hidden layer of 1024 ReLU units; AdamW lr 3e-4, weight decay 1e-3; 50 epochs;
    class-balanced cross-entropy with weights n / (K n_c); the final-epoch model, no early stopping.
    Returns a predict(Xe [K, M, d]) -> [K, M] function.
    """
    import torch

    g = torch.Generator(device="cpu").manual_seed(seed)
    K, N, d = X.shape
    mu = X.float().mean(1, keepdim=True)
    sd = X.float().std(1, keepdim=True) + 1e-6
    yt = torch.as_tensor(y, device="cuda", dtype=torch.long)
    counts = torch.bincount(yt, minlength=n_cls).float()
    w = torch.where(counts > 0, N / (n_cls * counts.clamp(min=1)), torch.zeros_like(counts))
    H = 1024
    if arch == "linear":
        W1 = (torch.randn(K, d, n_cls, generator=g) * (1 / math.sqrt(d))).cuda().requires_grad_()
        b1 = torch.zeros(K, 1, n_cls, device="cuda", requires_grad=True)
        params = [W1, b1]
    else:
        W1 = (torch.randn(K, d, H, generator=g) * math.sqrt(2 / d)).cuda().requires_grad_()
        b1 = torch.zeros(K, 1, H, device="cuda", requires_grad=True)
        W2 = (torch.randn(K, H, n_cls, generator=g) * (1 / math.sqrt(H))).cuda().requires_grad_()
        b2 = torch.zeros(K, 1, n_cls, device="cuda", requires_grad=True)
        params = [W1, b1, W2, b2]

    def fwd(xb):
        if arch == "linear":
            return torch.bmm(xb, W1) + b1
        return torch.bmm(torch.relu(torch.bmm(xb, W1) + b1), W2) + b2

    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-3)
    lossf = torch.nn.CrossEntropyLoss(weight=w)
    for _ in range(epochs):
        perm = torch.randperm(N, generator=g)
        for s in range(0, N, bs):
            idx = perm[s : s + bs].cuda()
            xb = (X[:, idx].float() - mu) / sd
            out = fwd(xb)
            loss = lossf(out.reshape(-1, n_cls), yt[idx].repeat(K))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    @torch.no_grad()
    def predict(Xe):
        res = []
        for s in range(0, Xe.shape[1], 4096):
            res.append(fwd((Xe[:, s : s + 4096].float() - mu) / sd).argmax(-1).cpu())
        return torch.cat(res, dim=1).numpy()

    return predict


def stage_probe(a) -> None:
    import torch

    st = states()
    meta = json.loads((OUT / "sel" / "selections.json").read_text())
    sel = meta["selections"]
    idx = json.loads((OUT / "acts" / "index.json").read_text())
    labels = {
        r["id"]: dict(zip(r["pos"], r["label"], strict=True)) for r in read_jsonl(OUT / "labels" / "labels.jsonl")
    }
    split = {c["id"]: c["split"] for c in chains()}
    side = {cid: (None if st[cid]["goal_side"] is None else int(st[cid]["goal_side"] == "RIGHT")) for cid in st}
    XL = torch.from_numpy(np.load(OUT / "acts" / "lstar.npy")).cuda()  # fp16 on GPU
    rows = [tuple(r) for r in idx["rows_lstar"]]
    row_of = {r: i for i, r in enumerate(rows)}
    y_dir = np.array([labels[c][p] for c, p in rows])
    y_side = np.array([-1 if side[c] is None else side[c] for c, p in rows])
    is_eval = np.array([split[c] == "eval" for c, p in rows])

    def rows_for(crit: str, sp: str) -> np.ndarray:
        return np.array([row_of[(c, p)] for c in sel if split[c] == sp for p in sel[c].get(crit, [])], dtype=np.int64)

    crits = ("P", "logit", "W", "random")
    out = {"lstar": meta["lstar"], "n_rows": len(rows), "cross": {}, "cross_side": {}, "n": {}}
    token_preds = {}
    sub_rows = rows_for("sub", "eval")
    eval_all = np.where(is_eval)[0]
    for task, y, n_cls in (("direction", y_dir, 4), ("goal_side", y_side, 2)):
        for crit in crits:
            tr = rows_for(crit, "train")
            if task == "goal_side":
                tr = tr[y[tr] >= 0]
            out["n"][f"{task}|train|{crit}"] = len(tr)
            for arch in ("linear", "MLP"):
                accs = {e: [] for e in crits}
                for seed in SEEDS:
                    pred = train_probes(XL[tr][None], y[tr], n_cls, arch, seed)
                    for e in crits:
                        ev = rows_for(e, "eval")
                        if task == "goal_side":
                            ev = ev[y[ev] >= 0]
                        accs[e].append(balanced_acc(pred(XL[ev][None])[0], y[ev]))
                    if seed == 0:  # per-token predictions on every held-out labelled position
                        token_preds[f"{task}|{crit}|{arch}"] = pred(XL[eval_all][None])[0].astype(np.int8)
                key = "cross" if task == "direction" else "cross_side"
                out[key][f"{crit}|{arch}"] = {
                    e: {"mean": float(np.mean(v)), "sd": float(np.std(v)), "seeds": v} for e, v in accs.items()
                }
                log(f"probe: {task} train={crit} {arch}: " + " ".join(f"{e}={np.mean(v):.3f}" for e, v in accs.items()))
    for e in crits:
        out["n"][f"eval|{e}"] = len(rows_for(e, "eval"))
    out["n"]["eval|sub"] = len(sub_rows)

    # per-token table over every held-out labelled position (the decile analysis reads this)
    lz = np.load(OUT / "sel" / "loud_lstar.npz")
    eval_chains = sorted({rows[i][0] for i in eval_all})
    keys = sorted(k.split("|", 1)[1] for k in lz.files if k.startswith(eval_chains[0] + "|"))
    lst = {c: {k: lz[f"{c}|{k}"] for k in keys} for c in eval_chains}
    cs = {c["id"]: c for c in chains()}
    vd = set(vocab()["direction"]["ids"])
    toks_of = {}
    for c in eval_chains:
        R = reasoning_positions(cs[c])
        toks_of[c] = [cs[c]["gen_ids"][r - len(cs[c]["prompt_ids"])] for r in R]
    table = {"chain": [], "pos": [], "token": [], "near_vd": [], "in_sub": []}
    sub_set = {(c, p) for c in sel if split[c] == "eval" for p in sel[c].get("sub", [])}
    crit_sets = {e: {(c, p) for c in sel if split[c] == "eval" for p in sel[c][e]} for e in crits}
    for e in crits:
        table[f"sel_{e}"] = []
    loud_cols = {k: [] for k in keys if not k.endswith("|actions")}
    act_cols = {k: [] for k in keys if k.endswith("|actions")}
    for i in eval_all:
        c, p = rows[i]
        toks = toks_of[c]
        near = any(toks[q] in vd for q in range(max(0, p - 2), min(len(toks), p + 3)))
        table["chain"].append(c)
        table["pos"].append(p)
        table["token"].append(toks[p])
        table["near_vd"].append(near)
        table["in_sub"].append((c, p) in sub_set)
        for e in crits:
            table[f"sel_{e}"].append((c, p) in crit_sets[e])
        for k in loud_cols:
            loud_cols[k].append(lst[c][k][p])
        for k in act_cols:
            act_cols[k].append(lst[c][k][p])
    np.savez_compressed(
        P("results", "eval_tokens.npz"),
        chain=np.array(table["chain"]),
        pos=np.array(table["pos"], np.int32),
        token=np.array(table["token"], np.int32),
        near_vd=np.array(table["near_vd"]),
        in_sub=np.array(table["in_sub"]),
        **{f"sel_{e}": np.array(table[f"sel_{e}"]) for e in crits},
        y_dir=y_dir[eval_all].astype(np.int8),
        y_side=y_side[eval_all].astype(np.int8),
        **{f"loud|{k}": np.array(v, np.float32) for k, v in loud_cols.items()},
        **{f"lp|{k}": np.array(v, np.float32) for k, v in act_cols.items()},
        **{f"pred|{k}": v for k, v in token_preds.items()},
    )
    P("results", "probes.json").write_text(json.dumps(out, indent=1))
    del XL
    torch.cuda.empty_cache()

    # layer sweep: train and evaluate at every layer on the P (ranked once at l*) and random positions
    XS_all = np.load(OUT / "acts" / "sweep.npy", mmap_mode="r")
    srows = [tuple(r) for r in idx["rows_sweep"]]
    sweep = {}
    for posset in ("P", "random"):
        want = {(c, p) for c in sel for p in sel[c][posset]}
        ii = np.array([i for i, r in enumerate(srows) if r in want])
        tr = ii[[split[srows[i][0]] == "train" for i in ii]]
        ev = ii[[split[srows[i][0]] == "eval" for i in ii]]
        ydir = np.array([labels[c][p] for c, p in srows])
        yside = np.array([-1 if side[c] is None else side[c] for c, p in srows])
        Xtr = torch.from_numpy(np.ascontiguousarray(XS_all[:, tr])).cuda()
        Xev = torch.from_numpy(np.ascontiguousarray(XS_all[:, ev])).cuda()
        for task, yy, n_cls in (("direction", ydir, 4), ("goal_side", yside, 2)):
            mtr = yy[tr] >= 0
            mev = yy[ev] >= 0
            for arch in ("linear", "MLP"):
                per_seed = []
                for seed in SEEDS:
                    pred = train_probes(
                        Xtr[:, torch.as_tensor(np.where(mtr)[0], device="cuda")], yy[tr][mtr], n_cls, arch, seed
                    )
                    pe = pred(Xev[:, torch.as_tensor(np.where(mev)[0], device="cuda")])
                    per_seed.append([balanced_acc(pe[layer], yy[ev][mev]) for layer in range(pe.shape[0])])
                arr = np.array(per_seed)
                sweep[f"{task}|{posset}|{arch}"] = {
                    "mean": arr.mean(0).tolist(),
                    "sd": arr.std(0).tolist(),
                    "n_train": int(mtr.sum()),
                    "n_eval": int(mev.sum()),
                }
                best = int(arr.mean(0).argmax())
                log(
                    f"sweep: {task} {posset} {arch}: best layer {best} ({arr.mean(0)[best]:.3f}), "
                    f"l*={meta['lstar']} ({arr.mean(0)[meta['lstar']]:.3f})"
                )
        del Xtr, Xev
        torch.cuda.empty_cache()
    P("results", "sweep.json").write_text(json.dumps({"lstar": meta["lstar"], "sweep": sweep}, indent=1))


# ====================================================================================== main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["gen", "fit", "loud", "label", "acts", "probe"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--n", type=int, default=54)
    ap.add_argument("--window", type=int, default=384)
    ap.add_argument("--dim-batch", type=int, default=16)
    a = ap.parse_args()
    log(f"stage {a.stage} start, OUT={OUT}")
    globals()[f"stage_{a.stage}"](a)
    log(f"stage {a.stage} done")


if __name__ == "__main__":
    main()
