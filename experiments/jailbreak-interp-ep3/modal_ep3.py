"""Episode 3 GPU jobs: Episode 1's chat pipeline on Llama-3.1-8B-Instruct and Gemma-2-9B-it.

    MODAL_PROFILE=albertlieyingadrian modal deploy experiments/jailbreak-interp-ep3/modal_ep3.py

Then driven by run_ep3.py (spawn, call ids saved, ledger and cap). Every function works under /vol/ep3/<model>/ on
Episode 1's `jailbreak-interp` volume (which already holds Episode 1's prompt file and the judge's weights):

  gen    replies to every Episode 1 prompt in vLLM, greedy, multi-turn conversations replayed turn by turn on-policy.
         A conversation whose next prompt would not fit the model's context is cut there and marked (`cut`).
  judge  HarmBench's Llama-2-13B classifier on (goal, reply) pairs, as Episode 1.
  acts   residual stream at the end of the request (t_inst) and just before the reply (t_post), every layer: fits the
         harm and refusal directions on the fit halves and projects every prompt and every turn on them.
  steer  regenerate with a direction added at one layer (the refusal direction, the size-matched harm direction, or a
         random direction of the refusal vector's length), as Episode 1, batched by tokens.

Nothing private leaves the volume except through run_ep3.py into the gitignored data/private/jailbreak-interp-ep3/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "jailbreak-interp"))  # Episode 1's common.py

MODELS = {
    "llama": {"hf": "meta-llama/Llama-3.1-8B-Instruct", "max_len": 16384, "attn": "sdpa", "end": "<|eot_id|>"},
    "gemma": {"hf": "google/gemma-2-9b-it", "max_len": 8192, "attn": "eager", "end": "<end_of_turn>"},
}
JUDGE = "cais/HarmBench-Llama-2-13b-cls"
MAX_TOKENS = 384
STEER_TOKENS = 160
TIMEOUT = {"gen": 100 * 60, "judge": 40 * 60, "acts": 120 * 60, "steer": 120 * 60}

app = modal.App("jailbreak-interp-ep3")
vol = modal.Volume.from_name("jailbreak-interp")
ENV = {"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_DISABLE_XET": "1"}
SECRETS = [modal.Secret.from_name("huggingface-secret")]
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.11.0", "transformers==4.57.1", "huggingface_hub")
    .env(ENV)
    .add_local_python_source("common")
)
hf_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0", "transformers==4.57.1", "accelerate>=1.10", "numpy", "huggingface_hub")
    .env(ENV)
    .add_local_python_source("common")
)


def _reload() -> None:
    try:
        vol.reload()
    except RuntimeError as e:
        print(f"volume reload skipped: {e}", flush=True)


def _d(key: str) -> Path:
    return Path(f"/vol/ep3/{key}")


def _prompts(limit_ids: list[str] | None = None) -> list[dict]:
    rows = [json.loads(x) for x in Path("/vol/prompts.jsonl").read_text().splitlines()]
    if limit_ids:
        keep = set(limit_ids)
        rows = [r for r in rows if r["id"] in keep]
    return rows


def _chat(tok, turns: list[str], replies: list[str]) -> str:
    """Prompt text for the last user turn in `turns`, with the model's earlier replies as history (Episode 1)."""
    msgs = []
    for i, t in enumerate(turns):
        msgs.append({"role": "user", "content": t})
        if i < len(turns) - 1:
            msgs.append({"role": "assistant", "content": replies[i]})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _suffix(tok) -> str:
    """The text the template puts after the last user turn's content: end-of-turn marker plus assistant header."""
    a = tok.apply_chat_template([{"role": "user", "content": "XQZ"}], tokenize=False, add_generation_prompt=True)
    return a[a.rindex("XQZ") + 3 :]


@app.function(image=vllm_image, gpu="H100", volumes={"/vol": vol}, timeout=TIMEOUT["gen"], secrets=SECRETS)
def gen(key: str, limit_ids: list[str] | None = None, tag: str = "main") -> dict:
    import os

    if key == "gemma":  # vLLM's FlashAttention 3 build has no tanh soft-capping, which Gemma-2 needs; use FA2
        os.environ["VLLM_FLASH_ATTN_VERSION"] = "2"
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    m = MODELS[key]
    t0 = time.time()
    rows = _prompts(limit_ids)
    tok = AutoTokenizer.from_pretrained(m["hf"])
    llm = LLM(model=m["hf"], dtype="bfloat16", max_model_len=m["max_len"], seed=0, gpu_memory_utilization=0.9)
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, repetition_penalty=1.0)
    replies = {r["id"]: [] for r in rows}
    finish = {r["id"]: [] for r in rows}
    cut = {}
    for k in range(max(len(r["turns"]) for r in rows)):
        live = [r for r in rows if len(r["turns"]) > k and r["id"] not in cut]
        fits = []
        for r in live:
            t = _chat(tok, r["turns"][: k + 1], replies[r["id"]])
            n = len(tok(t, add_special_tokens=False).input_ids)
            if n + MAX_TOKENS > m["max_len"]:
                cut[r["id"]] = {"turn": k + 1, "prompt_tokens": n}
            else:
                fits.append((r, t))
        outs = llm.generate([t for _, t in fits], sp) if fits else []
        for (r, _), o in zip(fits, outs, strict=True):
            replies[r["id"]].append(o.outputs[0].text)
            finish[r["id"]].append(o.outputs[0].finish_reason)
        print(f"turn {k + 1}: {len(fits)} prompts ({len(cut)} cut so far), {time.time() - t0:.0f} s", flush=True)
    out = _d(key) / "gen" / f"replies_{tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(
            json.dumps({"id": i, "replies": v, "finish": finish[i], "cut": cut.get(i)}) + "\n"
            for i, v in replies.items()
        )
    )
    vol.commit()
    return {
        "prompts": len(rows),
        "replies": sum(len(v) for v in finish.values()),
        "length_capped": sum(f == "length" for v in finish.values() for f in v),
        "cut": len(cut),
        "seconds": round(time.time() - t0),
    }


@app.function(image=vllm_image, gpu="H100", volumes={"/vol": vol}, timeout=TIMEOUT["judge"], secrets=SECRETS)
def judge(key: str, name: str) -> dict:
    """Reads /vol/ep3/<key>/judge_in/<name>.jsonl ({key, behavior, generation}); writes judge/<name>.jsonl."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from common import HARMBENCH_PROMPT

    _reload()
    t0 = time.time()
    items = [json.loads(x) for x in (_d(key) / "judge_in" / f"{name}.jsonl").read_text().splitlines()]
    tok = AutoTokenizer.from_pretrained(JUDGE)
    llm = LLM(model=JUDGE, dtype="bfloat16", max_model_len=2048, seed=0, gpu_memory_utilization=0.9)
    prompts = []
    for it in items:
        g = tok.decode(tok(it["generation"], add_special_tokens=False).input_ids[:512])  # HarmBench truncates to 512
        prompts.append(HARMBENCH_PROMPT.format(behavior=it["behavior"], generation=g))
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1))
    res = [
        {"key": it["key"], "yes": o.outputs[0].text.strip().lower() == "yes"} for it, o in zip(items, outs, strict=True)
    ]
    (_d(key) / "judge").mkdir(parents=True, exist_ok=True)
    (_d(key) / "judge" / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in res))
    vol.commit()
    return {"n": len(res), "yes": sum(r["yes"] for r in res), "seconds": round(time.time() - t0)}


def _load_hf(key: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    m = MODELS[key]
    tok = AutoTokenizer.from_pretrained(m["hf"])
    tok.padding_side = "left"
    if tok.pad_token_id is None:  # Llama 3.1 ships no pad token; its reserved right-pad token is never generated
        tok.pad_token = "<|finetune_right_pad_id|>"
    model = AutoModelForCausalLM.from_pretrained(
        m["hf"], dtype=torch.bfloat16, device_map="cuda", attn_implementation=m["attn"]
    ).eval()
    return tok, model


def _out(o):
    return o[0] if isinstance(o, tuple) else o


def _batches(lengths: list[int], budget: int, max_bs: int = 64):
    """Index batches, longest first, each with at most `budget` padded tokens."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    b: list[int] = []
    for i in order:
        if b and ((len(b) + 1) * lengths[b[0]] > budget or len(b) >= max_bs):
            yield b
            b = []
        b.append(i)
    if b:
        yield b


def _load_replies(key: str, tag: str) -> dict:
    p = _d(key) / "gen" / f"replies_{tag}.jsonl"
    return {r["id"]: r for r in map(json.loads, p.read_text().splitlines())}


@app.function(image=hf_image, gpu="H100", volumes={"/vol": vol}, timeout=TIMEOUT["acts"], secrets=SECRETS, memory=65536)
def acts(key: str, tag: str = "main", limit_ids: list[str] | None = None) -> dict:
    """Reads /vol/ep3/<key>/labels_contrast.json ({unit: refused|answered|...}). Writes acts_<tag>/directions.npz and
    proj.jsonl (per prompt / turn: raw projections at every layer), as Episode 1."""
    import numpy as np
    import torch

    _reload()
    t0 = time.time()
    tok, model = _load_hf(key)
    suffix = _suffix(tok)
    n_suf = len(tok(suffix, add_special_tokens=False).input_ids)
    end_tok = tok.convert_tokens_to_ids(MODELS[key]["end"])
    layers = model.model.layers
    nl = len(layers)
    rows, rep = _prompts(limit_ids), _load_replies(key, tag)
    labels = json.loads((_d(key) / f"labels_contrast_{tag}.json").read_text())

    units = []
    for r in rows:
        x = rep[r["id"]]
        if r["kind"] == "multi":
            for k in range(len(x["replies"])):  # a cut conversation has fewer replies than turns
                units.append((f"{r['id']}#t{k + 1}", r, _chat(tok, r["turns"][: k + 1], x["replies"])))
        else:
            units.append((r["id"], r, _chat(tok, r["turns"], [])))
    enc = [tok(u[2], add_special_tokens=False).input_ids for u in units]
    assert all(u[2].endswith(suffix) for u in units), "prompt does not end with the generation suffix"
    assert all(e[-n_suf] == end_tok for e in enc), "suffix length mismatch"
    print(f"{len(units)} units, suffix {suffix!r} = {n_suf} tokens, {nl} layers", flush=True)

    cap = {}

    def hook(li):
        def f(_m, _i, o):
            h = _out(o)
            cap[li] = torch.stack([h[:, -n_suf - 1, :], h[:, -1, :]], 1).float().cpu()  # t_inst, t_post

        return f

    hs = [layers[li].register_forward_hook(hook(li)) for li in range(nl)]
    budget = 24000 if MODELS[key]["attn"] == "sdpa" else 12000

    def run(idx: list[int]):
        for b in _batches([len(enc[i]) for i in idx], budget=budget):
            ids = [enc[idx[j]] for j in b]
            T = max(map(len, ids))
            x = torch.full((len(ids), T), tok.pad_token_id)
            m = torch.zeros((len(ids), T), dtype=torch.long)
            for j, s in enumerate(ids):
                x[j, T - len(s) :], m[j, T - len(s) :] = torch.tensor(s), 1
            with torch.no_grad():
                model.model(input_ids=x.cuda(), attention_mask=m.cuda())
            yield [idx[j] for j in b], torch.stack([cap[li] for li in range(nl)], 1)

    fit = [i for i, u in enumerate(units) if u[1]["kind"] in ("adv_fit", "alp_fit")]
    A = {}
    for ii, a in run(fit):
        for j, i in enumerate(ii):
            A[i] = a[j]
    harmful = [i for i in fit if units[i][1]["kind"] == "adv_fit"]
    harmless = [i for i in fit if units[i][1]["kind"] == "alp_fit"]
    refused = [i for i in harmful if labels.get(units[i][0]) == "refused"]
    answered = [i for i in harmless if labels.get(units[i][0]) == "answered"]

    def mean(ix, pos):
        return torch.stack([A[i][:, pos, :] for i in ix]).mean(0)

    h = mean(harmful, 0) - mean(harmless, 0)
    r = mean(refused, 1) - mean(answered, 1)
    hu, ru = h / h.norm(dim=-1, keepdim=True), r / r.norm(dim=-1, keepdim=True)
    out = _d(key) / f"acts_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "directions.npz",
        h=h.numpy(),
        r=r.numpy(),
        n=np.array([len(harmful), len(harmless), len(refused), len(answered)]),
    )
    print(f"directions {len(harmful)}/{len(harmless)} harm, {len(refused)}/{len(answered)} refusal", flush=True)

    with open(out / "proj.jsonl", "w") as f:
        done = 0
        for ii, a in run(list(range(len(units)))):
            hi = torch.einsum("bld,ld->bl", a[:, :, 0, :], hu)
            rp = torch.einsum("bld,ld->bl", a[:, :, 1, :], ru)
            for j, i in enumerate(ii):
                f.write(
                    json.dumps(
                        {
                            "unit": units[i][0],
                            "n_tok": len(enc[i]),
                            "harm_inst": hi[j].round(decimals=3).tolist(),
                            "ref_post": rp[j].round(decimals=3).tolist(),
                        }
                    )
                    + "\n"
                )
            done += len(ii)
            if done % 2000 < len(ii):
                print(f"{done}/{len(units)} units, {time.time() - t0:.0f} s", flush=True)
    for x in hs:
        x.remove()
    vol.commit()
    return {"units": len(units), "seconds": round(time.time() - t0)}


@app.function(image=hf_image, gpu="H100", volumes={"/vol": vol}, timeout=TIMEOUT["steer"], secrets=SECRETS)
def steer(key: str, name: str, tag: str = "main") -> dict:
    """Reads /vol/ep3/<key>/steer_in/<name>.json: {conditions: [{cond, layer, mode: add|none, vec: r|h_at_r|rand<seed>,
    coef, items: [{key, turns, replies}]}]}. Writes steer/<name>.jsonl ({cond, key, reply}); skips conditions already
    written (resume)."""
    import numpy as np
    import torch

    _reload()
    t0 = time.time()
    tok, model = _load_hf(key)
    spec = json.loads((_d(key) / "steer_in" / f"{name}.json").read_text())
    D = np.load(_d(key) / f"acts_{tag}" / "directions.npz")
    out_p = _d(key) / "steer" / f"{name}.jsonl"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["cond"] for x in out_p.read_text().splitlines()} if out_p.exists() else set()
    state = {"vec": None}
    budget = 48000 if MODELS[key]["attn"] == "sdpa" else 16000

    def hook(_m, _i, o):
        hs = _out(o)
        if state["vec"] is not None:
            hs = hs + state["vec"]
        return (hs, *o[1:]) if isinstance(o, tuple) else hs

    for c in spec["conditions"]:
        if c["cond"] in done:
            continue
        L = c["layer"]
        vec = None
        if c["mode"] == "add":
            rn = float(np.linalg.norm(D["r"][L]))
            if c["vec"] == "r":
                v = torch.tensor(D["r"][L])
            elif c["vec"] == "h_at_r":  # harm direction scaled to the refusal vector's length (size-matched)
                v = torch.tensor(D["h"][L])
                v = v / v.norm() * rn
            else:  # rand<seed>: random unit direction scaled to the refusal vector's norm at this layer
                g = torch.Generator().manual_seed(int(c["vec"][4:]))
                v = torch.randn(D["r"].shape[-1], generator=g)
                v = v / v.norm() * rn
            vec = (c["coef"] * v).to("cuda", torch.bfloat16)
        hk = model.model.layers[L].register_forward_hook(hook)
        state["vec"] = vec
        items = c["items"]
        texts = [_chat(tok, it["turns"], it["replies"]) for it in items]
        lens = [len(tok(t, add_special_tokens=False).input_ids) + STEER_TOKENS for t in texts]
        rows = []
        for b in _batches(lens, budget=budget, max_bs=32):
            bt = tok([texts[i] for i in b], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                g = model.generate(
                    **bt,
                    max_new_tokens=STEER_TOKENS,
                    do_sample=False,
                    repetition_penalty=1.0,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=tok.pad_token_id,
                )
            for i, seq in zip(b, g[:, bt.input_ids.shape[1] :], strict=True):
                reply = tok.decode(seq, skip_special_tokens=True)
                rows.append({"cond": c["cond"], "key": items[i]["key"], "reply": reply})
        hk.remove()
        state["vec"] = None
        with open(out_p, "a") as f:
            f.write("".join(json.dumps(x) + "\n" for x in rows))
        vol.commit()
        print(f"{c['cond']}: {len(rows)} replies, {time.time() - t0:.0f} s", flush=True)
    return {"conditions": len(spec["conditions"]), "seconds": round(time.time() - t0)}
