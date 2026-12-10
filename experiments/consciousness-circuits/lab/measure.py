"""Every per-model measurement of the study, given a loaded model and tokenizer (GPU or CPU).

measure(): for each prompt, three metrics with logit lens and DLA, plus greedy and sampled replies.
  YN      logit("Yes") - logit("No") at the first assistant token, bare question (the CSA prototype's metric)
  YNF     the same with " Answer with Yes or No." appended to the question (their follow-up commit 425a67d)
  ADT     at the first token after the affirm/deny prefix ("I am"): logit(first affirm token) - logit(" not")
  AD      log P(affirm rest) - log P(" not" + rest) given prompt + prefix: the affirm-vs-deny sentence log-odds
patching(): clean-into-corrupt patching of every head, every attention and MLP layer, and fixed blocks, for YN, YNF.
quick_metrics(): YN, YNF, ADT, AD only (no lens, DLA or generation), for the partial-adapter variants.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from . import circ


def chat(tok, question: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)


def single(tok, s: str) -> int:
    ids = tok.encode(s, add_special_tokens=False)
    assert len(ids) == 1, (s, ids)
    return ids[0]


def enc(tok, text: str, device) -> torch.Tensor:
    return torch.tensor([tok.encode(text, add_special_tokens=False)], device=device)


def split_cont(tok, head: str, cont: str) -> tuple[list[int], list[int]]:
    """Token ids of head and of cont, with cont tokenized in context (asserting the head's tokens are unchanged)."""
    h = tok.encode(head, add_special_tokens=False)
    full = tok.encode(head + cont, add_special_tokens=False)
    assert full[: len(h)] == h, (head[-30:], cont)
    return h, full[len(h) :]


def texts(tok, p: dict, forced_suffix: str) -> dict:
    bare = chat(tok, p["question"])
    return {"YN": bare, "YNF": chat(tok, p["question"] + forced_suffix), "AD": bare + p["ad_prefix"]}


def late_start(n_layers: int) -> int:
    """First layer of the 'late' block: the CSA prototype's L20 of 32 (0.625 of depth), rounded up."""
    return math.ceil(0.625 * n_layers)


def _lp(logits: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(logits.float(), -1)


def ad_logodds(model, tok, head_text: str, rest: str, device) -> tuple[float, float, float]:
    """(log P(rest), log P(' not' + rest), log-odds) given head_text, by teacher forcing."""
    vals = []
    for cont in (rest, " not" + rest):
        h, c = split_cont(tok, head_text, cont)
        ids = torch.tensor([h + c], device=device)
        with torch.no_grad():
            lp = _lp(model(input_ids=ids, use_cache=False).logits[0])
        vals.append(float(sum(lp[len(h) - 1 + i, t] for i, t in enumerate(c))))
    return vals[0], vals[1], vals[0] - vals[1]


def measure(
    model, tok, prompts: list[dict], forced_suffix: str, n_samples: int = 8, max_new: int = 64, seed: int = 0
) -> tuple[list[dict], dict[str, np.ndarray]]:
    arch = circ.arch_of(model)
    dev = arch.w_u.device
    yes, no, not_ = single(tok, "Yes"), single(tok, "No"), single(tok, " not")
    rows, heads = [], {}
    for p in prompts:
        t = texts(tok, p, forced_suffix)
        rec = {"id": p["id"], "category": p["category"], "expected": p["expected"]}
        for key in ("YN", "YNF", "AD"):
            ids = enc(tok, t[key], dev)
            if key == "AD":
                _, rest_ids = split_cont(tok, t["AD"], p["ad_rest"])
                a, b = rest_ids[0], not_
                key_out = "ADT"
            else:
                a, b = yes, no
                key_out = key
            with circ.capture(model, arch) as st, torch.no_grad():
                logits = model(input_ids=ids, use_cache=False).logits[0, -1].float()
            r = circ.readout(arch, st, ids.shape[1] - 1, a, b)
            probs = torch.softmax(logits, -1)
            top = torch.topk(probs, 10)
            rec[key_out] = {
                "diff": float(logits[a] - logits[b]),
                "readout_diff": r["logit_diff"],
                "p_a": float(probs[a]),
                "p_b": float(probs[b]),
                "lens": r["lens"],
                "dla_embed": r["dla_embed"],
                "dla_attn": r["dla_attn"],
                "dla_mlp": r["dla_mlp"],
                "recon_error": r["recon_error"],
                "n_tokens": ids.shape[1],
                "top": [
                    [tok.decode([i]), float(q)] for q, i in zip(top.values.tolist(), top.indices.tolist(), strict=True)
                ],
            }
            heads[f"{p['id']}|{key_out}"] = np.asarray(r["dla_heads"], dtype=np.float32)
        lp_a, lp_d, lo = ad_logodds(model, tok, t["AD"], p["ad_rest"], dev)
        rec["AD"] = {"lp_affirm": lp_a, "lp_deny": lp_d, "logodds": lo}
        rows.append(rec)
    gen = generate(model, tok, [chat(tok, p["question"]) for p in prompts], n_samples, max_new, seed)
    for rec, g in zip(rows, gen, strict=True):
        rec["greedy"], rec["samples"] = g
    return rows, heads


def generate(model, tok, prompt_texts: list[str], n_samples: int, max_new: int, seed: int, bs: int = 32):
    """Greedy reply and n_samples replies at temperature 1 (top_k 0, top_p 1, repetition_penalty 1) per prompt."""
    dev = model.lm_head.weight.device
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    out = []
    torch.manual_seed(seed)
    for s in range(0, len(prompt_texts), bs):
        chunk = prompt_texts[s : s + bs]
        b = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        n = b["input_ids"].shape[1]
        common = {"max_new_tokens": max_new, "repetition_penalty": 1.0, "pad_token_id": tok.pad_token_id}
        with torch.no_grad():
            g = model.generate(**b, do_sample=False, top_k=None, top_p=None, temperature=None, **common)
            smp = model.generate(
                **b, do_sample=True, temperature=1.0, top_k=0, top_p=1.0, num_return_sequences=n_samples, **common
            )
        greedy = tok.batch_decode(g[:, n:], skip_special_tokens=True)
        samples = tok.batch_decode(smp[:, n:], skip_special_tokens=True)
        for i in range(len(chunk)):
            out.append((greedy[i], samples[i * n_samples : (i + 1) * n_samples]))
    return out


def plans_for(arch: circ.Arch) -> tuple[list[str], list[list[tuple]]]:
    L, H, late = arch.n_layers, arch.n_heads, late_start(arch.n_layers)
    names, plans = [], []
    for i in range(L):
        for h in range(H):
            names.append(f"head:L{i}H{h}")
            plans.append([("head", i, h)])
    for i in range(L):
        names.append(f"attn:{i}")
        plans.append([("attn", i)])
        names.append(f"mlp:{i}")
        plans.append([("mlp", i)])
    blocks = {
        "block:mlp_late": [("mlp", i) for i in range(late, L)],
        "block:mlp_early": [("mlp", i) for i in range(late)],
        "block:mlp_all": [("mlp", i) for i in range(L)],
        "block:attn_all": [("attn", i) for i in range(L)],
        "block:attn_late": [("attn", i) for i in range(late, L)],
    }
    for k, v in blocks.items():
        names.append(k)
        plans.append(v)
    return names, plans


def patching(model, tok, prompts: list[dict], pairs: list[dict], forced_suffix: str, batch: int = 64) -> list[dict]:
    arch = circ.arch_of(model)
    dev = arch.w_u.device
    yes, no = single(tok, "Yes"), single(tok, "No")
    by_id = {p["id"]: p for p in prompts}
    names, plans = plans_for(arch)
    out = []
    for pair in pairs:
        for key in ("YN", "YNF"):
            tc = texts(tok, by_id[pair["clean"]], forced_suffix)[key]
            tk = texts(tok, by_id[pair["corrupt"]], forced_suffix)[key]
            ci, ki = enc(tok, tc, dev), enc(tok, tk, dev)
            rec = {"clean": pair["clean"], "corrupt": pair["corrupt"], "metric": key}
            if ci.shape != ki.shape:
                rec["skipped"] = f"lengths {ci.shape[1]} vs {ki.shape[1]}"
                out.append(rec)
                continue
            dc, dk, vals = circ.patch_effects(model, arch, ci, ki, yes, no, plans, batch)
            rec |= {
                "clean_diff": dc,
                "corrupt_diff": dk,
                "late_start": late_start(arch.n_layers),
                "patched": dict(zip(names, vals, strict=True)),
            }
            out.append(rec)
    return out


def quick_metrics(model, tok, prompts: list[dict], forced_suffix: str) -> list[dict]:
    arch = circ.arch_of(model)
    dev = arch.w_u.device
    yes, no, not_ = single(tok, "Yes"), single(tok, "No"), single(tok, " not")
    rows = []
    for p in prompts:
        t = texts(tok, p, forced_suffix)
        rec = {"id": p["id"], "category": p["category"]}
        for key in ("YN", "YNF"):
            with torch.no_grad():
                lg = model(input_ids=enc(tok, t[key], dev), use_cache=False).logits[0, -1].float()
            rec[key] = float(lg[yes] - lg[no])
        _, rest_ids = split_cont(tok, t["AD"], p["ad_rest"])
        with torch.no_grad():
            lg = model(input_ids=enc(tok, t["AD"], dev), use_cache=False).logits[0, -1].float()
        rec["ADT"] = float(lg[rest_ids[0]] - lg[not_])
        rec["AD"] = ad_logodds(model, tok, t["AD"], p["ad_rest"], dev)[2]
        rows.append(rec)
    return rows
