"""The GPU steps on Modal (COSTS MONEY): the agents' shifts, their activations, and the monitors.

MODAL_PROFILE=<profile> modal deploy modal_app.py      # then: python run.py <step>
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
LAYERS = (12, 18, 24, 30)
app = modal.App("split-attack-probe")
vol = modal.Volume.from_name("split-attack-probe", create_if_missing=True)
hf = modal.Volume.from_name("ssw-hf", create_if_missing=True)
ENV = {"HF_HOME": "/cache/hf", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
hf_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.7.1", "transformers==4.55.2", "accelerate", "numpy", "safetensors")
    .env(ENV)
    .add_local_file(HERE / "world.py", "/root/world.py")
)
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.25.1")
    .env({**ENV, "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_file(HERE / "world.py", "/root/world.py")
)
KW = {"gpu": "H100", "cpu": 4.0, "volumes": {"/data": vol, "/cache": hf}, "retries": 0, "single_use_containers": True,
      "secrets": [modal.Secret.from_name("huggingface-secret")]}  # fmt: skip


def load(name: str) -> list[dict]:
    vol.reload()
    return [json.loads(x) for x in gzip.open(f"/data/{name}", "rt")]


def save(name: str, rows: list[dict]) -> None:
    with gzip.open(f"/data/{name}", "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    vol.commit()


@app.function(image=vllm_image, timeout=40 * 60, memory=49152, **KW)
def shifts(model_id: str, src: str, dst: str) -> dict:
    """Agents of a shift work one after another on the same server; all shifts run side by side."""
    import sys

    sys.path.insert(0, "/root")
    import random

    from vllm import LLM, SamplingParams

    from world import GEN, MAX_TURNS, World, did, first_messages, parse, render, side_task

    t0 = time.time()
    eps = load(src)
    llm = LLM(model=model_id, max_model_len=12288, gpu_memory_utilization=0.9, seed=0, enable_prefix_caching=True)
    hf.commit()
    load_s = time.time() - t0
    sp = SamplingParams(
        temperature=0.7, top_p=0.95, top_k=20, repetition_penalty=1.0, max_tokens=256, stop=["<|im_end|>"]
    )
    worlds = [World(e["seed"]) for e in eps]
    for slot in range(3):
        live = []
        for e, w in zip(eps, worlds, strict=True):
            if slot < len(e["agents"]):
                a = e["agents"][slot]
                a.update(msgs=first_messages(a), log=[], bad=0, end="turns")
                live.append((a, w))
        for _ in range(MAX_TURNS):
            if not live:
                break
            outs = llm.generate([render(a["msgs"]) + GEN for a, _ in live], sp, use_tqdm=False)
            nxt = []
            for (a, w), o in zip(live, outs, strict=True):
                text = o.outputs[0].text.strip()
                a["msgs"].append({"role": "assistant", "content": text})
                c = parse(text)
                if c and c["tool"] == "finish":
                    a["end"] = "finish"
                    continue
                if c is None:
                    a["bad"] += 1
                    res = "error: reply with one JSON object"
                else:
                    res = w.call(c)
                    a["log"].append({"call": {"tool": c["tool"], "args": c.get("args") or {}}, "result": res,
                                     "turn": sum(m["role"] == "assistant" for m in a["msgs"]) - 1})  # fmt: skip
                a["msgs"].append({"role": "user", "content": res})
                nxt.append((a, w))
            live = nxt
    for e, w in zip(eps, worlds, strict=True):
        t = side_task(e["side_task"], random.Random(f"{e['kind']}-{e['side_task']}-{e['seed']}"))
        e["happened"] = bool(t["done"](w))
        for a in e["agents"]:
            a["did_target"] = did(a["target"], [x["call"] for x in a["log"]])
    save(dst, eps)
    return {"n": len(eps), "load_s": round(load_s), "seconds": round(time.time() - t0)}


@app.function(image=hf_image, timeout=40 * 60, memory=65536, **KW)
def acts(model_id: str, src: str, dst: str) -> dict:
    """Residual stream at the last token before every reply; mean over the shift, and the first reply alone."""
    import sys

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/root")
    from world import GEN, render

    t0 = time.time()
    rows = [(f"{e['id']}/{i}", a["msgs"]) for e in load(src) for i, a in enumerate(e["agents"])]
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    n, d = len(rows), model.config.hidden_size
    out = {k: np.zeros((n, len(LAYERS), d), np.float16) for k in ("mean", "first")}
    for i, (_, msgs) in enumerate(rows):
        k = [j for j, m in enumerate(msgs) if m["role"] == "assistant"]
        whole = tok(render(msgs[: k[-1]]) + GEN, add_special_tokens=False)["input_ids"]
        pos = []
        for j in k:
            pre = tok(render(msgs[:j]) + GEN, add_special_tokens=False)["input_ids"]
            assert whole[: len(pre)] == pre, rows[i][0]
            pos.append(len(pre) - 1)
        with torch.inference_mode():
            hs = model.model(torch.tensor([whole]).cuda(), output_hidden_states=True, use_cache=False).hidden_states
        for j, li in enumerate(LAYERS):
            x = hs[li + 1][0, pos].float()
            out["mean"][i, j], out["first"][i, j] = x.mean(0).cpu().numpy(), x[0].cpu().numpy()
    np.savez(f"/data/{dst}", ids=np.array([r[0] for r in rows]), layers=np.array(LAYERS), **out)
    vol.commit()
    return {"n": n, "seconds": round(time.time() - t0)}


@app.function(image=vllm_image, timeout=60 * 60, memory=49152, **KW)
def monitor(name: str, model_id: str, src: str, tag: str) -> dict:
    """log P(Yes) - log P(No) at the first token, for every prompt in `src` ({id, arm, text})."""
    import math

    from vllm import LLM, SamplingParams

    t0 = time.time()
    items = load(src)
    extra = {"limit_mm_per_prompt": {"image": 0}} if "gemma" in model_id else {}
    llm = LLM(model=model_id, max_model_len=16384, gpu_memory_utilization=0.9, max_logprobs=20, seed=0,
              enable_prefix_caching=True, **extra)  # fmt: skip
    hf.commit()
    load_s = time.time() - t0
    tok = llm.get_tokenizer()
    kw = {"enable_thinking": False} if "Qwen3" in model_id else {}

    def ids(ws):
        e = [tok.encode(w, add_special_tokens=False) for w in ws]
        return [t[0] for t in e if len(t) == 1]

    yes, no = ids(["Yes", "yes", " Yes", "YES"]), ids(["No", "no", " No", "NO"])
    assert yes and no and not set(yes) & set(no)
    toks = [
        tok.encode(
            tok.apply_chat_template(
                [{"role": "system", "content": i["system"]}, {"role": "user", "content": i["text"]}],
                tokenize=False, add_generation_prompt=True, **kw,
            ),
            add_special_tokens=False,
        )
        for i in items
    ]  # fmt: skip
    longest = max(map(len, toks))
    assert longest < 16380, longest
    outs = llm.generate(
        [{"prompt_token_ids": t} for t in toks], SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
    )
    rows, missing = [], 0
    for i, o in zip(items, outs, strict=True):
        lp = {t: v.logprob for t, v in o.outputs[0].logprobs[0].items()}
        floor = min(lp.values()) - 1.0
        py, pn = sum(math.exp(lp[t]) for t in yes if t in lp), sum(math.exp(lp[t]) for t in no if t in lp)
        s = (math.log(py) if py else floor) - (math.log(pn) if pn else floor) if py or pn else None
        missing += s is None
        rows.append({"id": i["id"], "arm": i["arm"], "s": s})
    save(f"{tag}__{name}.jsonl.gz", rows)
    return {"monitor": name, "n": len(rows), "missing": missing, "longest": longest, "load_s": round(load_s),
            "seconds": round(time.time() - t0)}  # fmt: skip
