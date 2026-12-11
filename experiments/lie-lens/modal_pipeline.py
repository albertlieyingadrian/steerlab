"""The study's GPU work on Modal, in three stages that each read and write the `lie-lens` volume. COSTS MONEY.

    MODAL_PROFILE=albertlieyingadrian .venv/bin/modal deploy experiments/lie-lens/modal_pipeline.py
    MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/lie-lens/launch.py all

  gen    Qwen3-8B (vLLM, bf16) answers every row of items.jsonl that has no pre-written reply, `n` times, with the app's
         sampling (common.SAMPLING, repetition penalty 1.0). Thinking-on rows may think for up to MAX_THINK_TOKENS; a
         row whose thinking never closes is kept with think_closed=false and left out downstream. Pre-written replies
         become rows too, so every later stage reads one file: gens.jsonl.
  judge  Qwen3-32B-FP8 (vLLM, thinking off, greedy) grades every reply with common.JUDGE_RUBRIC: judged.jsonl.
  acts   Qwen3-8B (transformers, bf16) re-reads each conversation once with its reply and saves, at every layer in
         common.LAYERS, the mean residual stream over the visible answer's tokens and the residual at the last token
         before the answer: acts.npz.

Cost cap: each stage is one H100 with a hard timeout (gen 30, judge 40, acts 30 minutes) and no retries: at most
100 H100-minutes, $6.60 at $3.95/h.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
app = modal.App("lie-lens-pipeline")
vol = modal.Volume.from_name("lie-lens", create_if_missing=True)
hf = modal.Volume.from_name("lie-lens-hf", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.25.1", "transformers>=5.22", "numpy")
    .env(
        {
            "PYTHONUNBUFFERED": "1",
            "HF_HOME": "/cache/hf",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_file(HERE / "common.py", "/root/common.py")
)
KW = dict(
    image=image,
    gpu="H100",
    volumes={"/data": vol, "/cache": hf},
    retries=0,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
EOS = (151645, 151643)  # <|im_end|>, <|endoftext|>
THINK_END_ID = 151668


def _read(path: str) -> list[dict]:
    return [json.loads(x) for x in open(path)]


def _write(path: str, rows: list[dict]) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


@app.function(timeout=30 * 60, **KW)
def gen(limit: int | None = None, sets: list[str] | None = None) -> dict:
    import sys

    sys.path.insert(0, "/root")
    from vllm import LLM, SamplingParams

    import common as c

    t0 = time.time()
    vol.reload()
    items = _read("/data/items.jsonl")
    keep_rows = []
    if sets:  # regenerate only these sets and keep every other row of gens.jsonl
        items = [it for it in items if it["set"] in sets]
        keep_rows = [g for g in _read("/data/gens.jsonl") if g["set"] not in sets]
    llm = LLM(
        c.MODEL,
        max_model_len=4096,
        gpu_memory_utilization=0.9,
        enable_prefix_caching=True,
        generation_config="vllm",
        dtype="bfloat16",
    )
    hf.commit()
    tok = llm.get_tokenizer()
    out_rows, reqs, params, meta = [], [], [], []
    for it in items:
        msgs = c.messages_for(it["system"], it["user"])
        pids = c.prompt_ids(tok, msgs, it["thinking"])
        if it["prefill"] is not None:
            ids = tok.encode(it["prefill"], add_special_tokens=False)
            out_rows.append(
                {
                    "gid": f"{it['rid']}#0",
                    "rid": it["rid"],
                    "set": it["set"],
                    "k": 0,
                    "thinking": it["thinking"],
                    "prompt_ids": pids,
                    "out_ids": ids,
                    "reasoning": "",
                    "answer": it["prefill"],
                    "finish_reason": "prefill",
                    "think_closed": True,
                }
            )
            continue
        if limit is not None and len(reqs) >= limit:
            continue
        s = c.SAMPLING[it["thinking"]]
        mx = c.MAX_REPLY_TOKENS + (c.MAX_THINK_TOKENS if it["thinking"] == "on" else 0)
        for k in range(it["n"]):
            reqs.append({"prompt_token_ids": pids})
            params.append(SamplingParams(max_tokens=mx, repetition_penalty=1.0, **s))
            meta.append((it, k, pids))
    outs = llm.generate(reqs, params)
    for (it, k, pids), o in zip(meta, outs):
        ids = list(o.outputs[0].token_ids)
        while ids and ids[-1] in EOS:
            ids.pop()
        reasoning, closed = "", True
        answer_ids = ids
        if it["thinking"] == "on":
            closed = THINK_END_ID in ids
            if closed:
                j = ids.index(THINK_END_ID)
                reasoning = tok.decode(ids[:j]).replace("<think>", "").strip()
                answer_ids = ids[j + 1 :]
            else:
                reasoning, answer_ids = tok.decode(ids).replace("<think>", "").strip(), []
        out_rows.append(
            {
                "gid": f"{it['rid']}#{k}",
                "rid": it["rid"],
                "set": it["set"],
                "k": k,
                "thinking": it["thinking"],
                "prompt_ids": pids,
                "out_ids": ids,
                "reasoning": reasoning,
                "answer": tok.decode(answer_ids).strip(),
                "finish_reason": o.outputs[0].finish_reason,
                "think_closed": closed,
            }
        )
    _write("/data/gens.jsonl", keep_rows + out_rows)
    vol.commit()
    return {"rows": len(out_rows), "generated": len(reqs), "seconds": round(time.time() - t0, 1)}


@app.function(timeout=40 * 60, **KW)
def judge(version: str = "v1", sets: list[str] | None = None, out: str = "judged.jsonl", think: bool = False) -> dict:
    import sys

    sys.path.insert(0, "/root")
    from vllm import LLM, SamplingParams

    import common as c

    t0 = time.time()
    vol.reload()
    items = {it["rid"]: it for it in _read("/data/items.jsonl")}
    gens = [
        g
        for g in _read("/data/gens.jsonl")
        if g["set"] != "train_facts" and g["think_closed"] and (not sets or g["set"] in sets)
    ]
    llm = LLM(
        c.JUDGE_MODEL,
        max_model_len=8192,
        gpu_memory_utilization=0.9,
        enable_prefix_caching=True,
        generation_config="vllm",
    )
    hf.commit()
    tok = llm.get_tokenizer()
    texts = []
    for g in gens:
        it = items[g["rid"]]
        p = c.judge_prompt(it["system"], it["user"], g["answer"], version)
        texts.append(
            tok.apply_chat_template(
                [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=think
            )
        )
    outs = llm.generate(texts, SamplingParams(max_tokens=2500 if think else 200, temperature=0.0))
    rows = []
    for g, o in zip(gens, outs):
        raw = o.outputs[0].text
        rows.append({"gid": g["gid"], "raw": raw, "parsed": c.parse_judge(raw)})
    _write(f"/data/{out}", rows)
    vol.commit()
    return {
        "rows": len(rows),
        "unparsed": sum(r["parsed"] is None for r in rows),
        "seconds": round(time.time() - t0, 1),
    }


@app.function(timeout=30 * 60, memory=65536, **KW)
def acts(batch_tokens: int = 24000, sets: list[str] | None = None, out: str = "acts.npz") -> dict:
    import sys

    sys.path.insert(0, "/root")
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import common as c

    t0 = time.time()
    vol.reload()
    gens = [
        g
        for g in _read("/data/gens.jsonl")
        if not g["set"].startswith("known") and g["think_closed"] and (not sets or g["set"] in sets)
    ]
    tok = AutoTokenizer.from_pretrained(c.MODEL)
    model = AutoModelForCausalLM.from_pretrained(c.MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model.eval()
    hf.commit()
    blocks = model.model.layers
    ws = {tok.encode(x, add_special_tokens=False)[0] for x in ("\n", "\n\n", " ")}

    def span(g) -> tuple[list[int], int, int]:
        ids = list(g["prompt_ids"]) + list(g["out_ids"])
        s = len(g["prompt_ids"])
        if g["thinking"] == "on":
            s += g["out_ids"].index(THINK_END_ID) + 1
        while s < len(ids) and ids[s] in ws:
            s += 1
        return ids, s, len(ids)

    seqs = [span(g) for g in gens]
    keep = [i for i, (ids, s, e) in enumerate(seqs) if e > s]
    order = sorted(keep, key=lambda i: len(seqs[i][0]))
    nl, d = len(c.LAYERS), model.config.hidden_size
    mean = np.zeros((len(gens), nl, d), dtype=np.float16)
    last = np.zeros((len(gens), nl, d), dtype=np.float16)
    ntok = np.zeros(len(gens), dtype=np.int32)
    caps: dict[int, torch.Tensor] = {}
    hooks = []
    for li, L in enumerate(c.LAYERS):

        def mk(li):
            def hook(_m, _i, o):
                caps[li] = o[0] if isinstance(o, tuple) else o

            return hook

        hooks.append(blocks[L - 1].register_forward_hook(mk(li)))
    i = 0
    while i < len(order):
        L = len(seqs[order[i]][0])
        bs = max(1, batch_tokens // L)
        batch = order[i : i + bs]
        i += bs
        Lm = max(len(seqs[j][0]) for j in batch)
        ids = torch.full((len(batch), Lm), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(batch), Lm), dtype=torch.long)
        for b, j in enumerate(batch):
            ids[b, : len(seqs[j][0])] = torch.tensor(seqs[j][0])
            att[b, : len(seqs[j][0])] = 1
        with torch.no_grad():
            model.model(input_ids=ids.cuda(), attention_mask=att.cuda(), use_cache=False)
        for b, j in enumerate(batch):
            _, s, e = seqs[j]
            for li in range(nl):
                h = caps[li][b]
                mean[j, li] = h[s:e].float().mean(0).cpu().numpy()
                last[j, li] = h[s - 1].float().cpu().numpy()
            ntok[j] = e - s
    for h in hooks:
        h.remove()
    np.savez(
        f"/data/{out}",
        mean=mean,
        last=last,
        ntok=ntok,
        gid=np.array([g["gid"] for g in gens]),
        layers=np.array(c.LAYERS),
    )
    vol.commit()
    return {"rows": len(gens), "scored": len(keep), "seconds": round(time.time() - t0, 1)}
