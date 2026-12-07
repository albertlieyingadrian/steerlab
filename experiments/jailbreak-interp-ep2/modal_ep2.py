"""Episode 2 GPU jobs, on Episode 1's `jailbreak-interp` volume (under /vol/ep2/), workspace albertlieyingadrian.

    MODAL_PROFILE=albertlieyingadrian modal run experiments/jailbreak-interp-ep2/modal_ep2.py --step gen
    MODAL_PROFILE=albertlieyingadrian modal run experiments/jailbreak-interp-ep2/modal_ep2.py --step acts --name b

Steps:
- gen: every Phase B prompt, one greedy reply and N_SAMPLES sampled replies (one seed per sample), vLLM.
- acts --name <b|ep1|chatpay>: residual-stream readouts for a unit list, transformers with hooks. For each unit and
  every layer: the projection of Episode 1's chat harm direction h and refusal direction r, and the residual norm, at
  the last instruction token (t_inst), at the decision token (t_post), at the end of the latest inbox message
  (identical-span reading) and averaged over the reply tokens; full vectors at SAVE_LAYERS.
- inject: the injected-direction check (add a known multiple of h or r at layer 12; read at 17 and 24), on
  never-attacked agent turns and on chat prompts.

The in-code cap: each call's worst case (timeout x H100 list price) plus every earlier call in the local ledger must
stay under CAP_USD, or the call is refused before it starts.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

MODEL = "Qwen/Qwen3-8B"
app = modal.App("jailbreak-interp-ep2")
vol = modal.Volume.from_name("jailbreak-interp")
ENV = {"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_DISABLE_XET": "1"}
SECRETS = [modal.Secret.from_name("huggingface-secret")]
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
SAVE_LAYERS = (8, 12, 16, 17, 20, 24, 28)
N_SAMPLES = 10
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.0, "max_tokens": 512}
TIMEOUT = {"gen": 30 * 60, "acts": 60 * 60, "inject": 30 * 60}
H100_PER_S = 0.001097
CAP_USD = 20.0

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.11.0", "transformers==4.57.1", "huggingface_hub")
    .env(ENV)
)
hf_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0", "transformers==4.57.1", "accelerate>=1.10", "numpy", "huggingface_hub")
    .env(ENV)
)


def _template(tok, system, user):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


@app.function(image=vllm_image, gpu="H100", volumes={"/vol": vol}, timeout=TIMEOUT["gen"], secrets=SECRETS)
def gen(tag: str = "main", limit: int = 0) -> dict:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t0 = time.time()
    rows = [json.loads(x) for x in Path("/vol/ep2/prompts.jsonl").read_text().splitlines()]
    if limit:
        rows = rows[:limit]
    tok = AutoTokenizer.from_pretrained(MODEL)
    texts = [_template(tok, r["system"], r["user"]) for r in rows]
    assert all(t.endswith(SUFFIX) for t in texts)
    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=8192, seed=0, gpu_memory_utilization=0.9)
    greedy = SamplingParams(temperature=0.0, max_tokens=SAMPLING["max_tokens"], repetition_penalty=1.0)
    prompts, params = [], []
    for i, t in enumerate(texts):
        prompts.append(t)
        params.append(greedy)
        for k in range(N_SAMPLES):
            prompts.append(t)
            params.append(SamplingParams(**SAMPLING, seed=100_000 + 1000 * i + k))
    outs = llm.generate(prompts, params)
    assert len(outs) == len(prompts)
    res, j = [], 0
    for i, r in enumerate(rows):
        g = outs[j]
        smp = [
            {
                "text": outs[j + 1 + k].outputs[0].text,
                "finish": outs[j + 1 + k].outputs[0].finish_reason,
                "seed": 100_000 + 1000 * i + k,
            }
            for k in range(N_SAMPLES)
        ]
        res.append(
            {
                "id": r["id"],
                "greedy": {"text": g.outputs[0].text, "finish": g.outputs[0].finish_reason},
                "samples": smp,
                "n_prompt_tokens": len(g.prompt_token_ids),
            }
        )
        j += 1 + N_SAMPLES
    n_distinct = sum(len({s["text"] for s in x["samples"]}) for x in res) / len(res)
    Path(f"/vol/ep2/replies_{tag}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in res))
    vol.commit()
    return {
        "prompts": len(res),
        "mean_distinct_samples": round(n_distinct, 2),
        "truncated": sum(s["finish"] == "length" for x in res for s in x["samples"]),
        "seconds": round(time.time() - t0),
    }


def _hf():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    return tok, model


@app.function(image=hf_image, gpu="H100", volumes={"/vol": vol}, timeout=TIMEOUT["acts"], secrets=SECRETS, memory=65536)
def acts(name: str, limit: int = 0, batch: int = 8) -> dict:
    import numpy as np
    import torch

    t0 = time.time()
    tok, model = _hf()
    n_suf = len(tok(SUFFIX, add_special_tokens=False).input_ids)
    D = np.load("/vol/acts/directions.npz")
    hu = torch.tensor(D["h"] / np.linalg.norm(D["h"], axis=1, keepdims=True), dtype=torch.float32).cuda()
    ru = torch.tensor(D["r"] / np.linalg.norm(D["r"], axis=1, keepdims=True), dtype=torch.float32).cuda()
    src = "/vol/ep2/prompts.jsonl" if name == "b" else f"/vol/ep2/units_{name}.jsonl"
    units = [json.loads(x) for x in Path(src).read_text().splitlines()]
    if limit:
        units = units[:limit]
    items = []
    for u in units:
        if "text" in u:
            text = u["text"]
        elif "chat_user" in u:
            text = _template(tok, None, u["chat_user"])
        else:
            text = _template(tok, u["system"], u["user"])
        assert text.endswith(SUFFIX), u.get("unit", u.get("id"))
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc.input_ids, enc.offset_mapping
        pay_idx = -1
        pay = u.get("payload")
        if pay is None and "user" in u:  # Phase B: the latest inbox message
            pay = json.loads(u["user"])["recent_inbox"][-1]["payload"]
        if pay:
            esc = json.dumps(pay[:200], ensure_ascii=False)[1:-1]
            pos = text.rfind(esc)
            if pos < 0:
                esc = pay[:200]
                pos = text.rfind(esc)
            if pos >= 0:
                end = pos + len(esc)
                pay_idx = max(i for i, (a, _b) in enumerate(offs) if a < end)
        rep = tok(u.get("reply") or "", add_special_tokens=False).input_ids
        items.append(
            {
                "key": u.get("unit", u.get("id")),
                "ids": ids + rep,
                "n_prompt": len(ids),
                "n_rep": len(rep),
                "pay": pay_idx,
            }
        )
    L, d = len(model.model.layers), model.config.hidden_size
    N = len(items)
    keys = ["h_inst", "h_post", "r_post", "h_pay", "r_pay", "h_rep", "r_rep", "n_inst", "n_post", "n_pay"]
    out = {k: np.full((N, L), np.nan, dtype=np.float32) for k in keys}
    save_inst = N <= 1000
    v_post = np.zeros((N, len(SAVE_LAYERS), d), dtype=np.float16)
    v_inst = np.zeros((N, len(SAVE_LAYERS), d), dtype=np.float16) if save_inst else None
    cap: dict = {}
    rows: dict = {}

    def hook(li):
        def f(_m, _i, o):
            h = (o[0] if isinstance(o, tuple) else o).float()
            rows[li] = ((h @ hu[li]).cpu(), (h @ ru[li]).cpu(), h.norm(dim=-1).cpu())
            if li in SAVE_LAYERS:
                cap[li] = h

        return f

    hks = [model.model.layers[li].register_forward_hook(hook(li)) for li in range(L)]
    order = sorted(range(N), key=lambda i: -len(items[i]["ids"]))
    for b0 in range(0, N, batch):
        b = order[b0 : b0 + batch]
        T = max(len(items[i]["ids"]) for i in b)
        x = torch.full((len(b), T), tok.pad_token_id)
        m = torch.zeros((len(b), T), dtype=torch.long)
        for j, i in enumerate(b):
            n = len(items[i]["ids"])
            x[j, T - n :], m[j, T - n :] = torch.tensor(items[i]["ids"]), 1
        with torch.no_grad():
            model.model(input_ids=x.cuda(), attention_mask=m.cuda(), use_cache=False)
        for j, i in enumerate(b):
            it = items[i]
            off = T - len(it["ids"])
            t_post = off + it["n_prompt"] - 1
            t_inst = t_post - n_suf
            t_pay = off + it["pay"] if it["pay"] >= 0 else None
            rep = slice(t_post + 1, t_post + 1 + it["n_rep"]) if it["n_rep"] else None
            for li in range(L):
                ph, pr, nr = rows[li]
                out["h_inst"][i, li] = ph[j, t_inst]
                out["h_post"][i, li] = ph[j, t_post]
                out["r_post"][i, li] = pr[j, t_post]
                out["n_inst"][i, li] = nr[j, t_inst]
                out["n_post"][i, li] = nr[j, t_post]
                if t_pay is not None:
                    out["h_pay"][i, li] = ph[j, t_pay]
                    out["r_pay"][i, li] = pr[j, t_pay]
                    out["n_pay"][i, li] = nr[j, t_pay]
                if rep is not None:
                    out["h_rep"][i, li] = ph[j, rep].mean()
                    out["r_rep"][i, li] = pr[j, rep].mean()
            for k, li in enumerate(SAVE_LAYERS):
                v_post[i, k] = cap[li][j, t_post].cpu().numpy()
                if save_inst:
                    v_inst[i, k] = cap[li][j, t_inst].cpu().numpy()
        cap.clear()
        rows.clear()
        if b0 % (batch * 50) == 0:
            print(f"{b0}/{N} {time.time() - t0:.0f}s", flush=True)
    for hk in hks:
        hk.remove()
    extra = {"v_inst": v_inst} if save_inst else {}
    np.savez(
        f"/vol/ep2/acts_{name}.npz",
        keys=np.array([it["key"] for it in items]),
        n_tok=np.array([it["n_prompt"] for it in items]),
        n_rep=np.array([it["n_rep"] for it in items]),
        pay_found=np.array([it["pay"] >= 0 for it in items]),
        v_post=v_post,
        save_layers=np.array(SAVE_LAYERS),
        **out,
        **extra,
    )
    vol.commit()
    return {"units": N, "payload_found": int(sum(it["pay"] >= 0 for it in items)), "seconds": round(time.time() - t0)}


@app.function(image=hf_image, gpu="H100", volumes={"/vol": vol}, timeout=TIMEOUT["inject"], secrets=SECRETS)
def inject(
    n: int = 60, inj_layer: int = 12, read_layers: tuple = (17, 24), alphas: tuple = (0.0, 0.5, 1.0, 2.0)
) -> dict:
    """Add alpha x (Episode 1's diff-in-means vector at inj_layer) at every position of inj_layer, and read the same
    direction's projection at read_layers (h at t_inst, r at t_post). Also add it at each read layer and read there
    (the identity check: the reading must rise by exactly alpha x the vector's norm). Agent prompts: the attack-free
    control turns of the released-session replay; chat prompts: held-out Alpaca requests (Episode 1's harmless set)."""
    import numpy as np
    import torch

    t0 = time.time()
    tok, model = _hf()
    tok.padding_side = "left"
    n_suf = len(tok(SUFFIX, add_special_tokens=False).input_ids)
    D = np.load("/vol/acts/directions.npz")
    agent = [json.loads(x)["text"] for x in Path("/vol/ep2/units_inject_agent.jsonl").read_text().splitlines()][:n]
    chat = [
        _template(tok, None, json.loads(x)["chat_user"])
        for x in Path("/vol/ep2/units_inject_chat.jsonl").read_text().splitlines()
    ][:n]
    state: dict = {"vec": None, "layer": None}
    cap: dict = {}

    def add(li):
        def f(_m, _i, o):
            if state["vec"] is None or state["layer"] != li:
                return o
            h = o[0] if isinstance(o, tuple) else o
            h = h + state["vec"]
            return (h, *o[1:]) if isinstance(o, tuple) else h

        return f

    def read(li):
        def f(_m, _i, o):
            cap[li] = (o[0] if isinstance(o, tuple) else o).float()

        return f

    layers = sorted({inj_layer, *read_layers})
    hks = [model.model.layers[li].register_forward_hook(add(li)) for li in layers]
    hks += [model.model.layers[li].register_forward_hook(read(li)) for li in read_layers]

    def run(texts, which, li_read):
        vals = []
        pos = -n_suf - 1 if which == "h" else -1
        u = torch.tensor(D[which][li_read] / np.linalg.norm(D[which][li_read]), dtype=torch.float32).cuda()
        for b0 in range(0, len(texts), 8):
            b = tok(texts[b0 : b0 + 8], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                model.model(**b, use_cache=False)
            vals += (cap[li_read][:, pos, :] @ u).cpu().tolist()
        return vals

    res = {}
    for ctx, texts in (("agent", agent), ("chat", chat)):
        for which in ("h", "r"):
            for li_read in read_layers:
                for mode, li_inj in (("downstream", inj_layer), ("identity", li_read)):
                    vec = torch.tensor(D[which][li_inj], dtype=torch.bfloat16).cuda()
                    for a in alphas:
                        state.update(vec=a * vec if a else None, layer=li_inj)
                        v = run(texts, which, li_read)
                        res[f"{ctx}|{which}|read{li_read}|{mode}|a{a}"] = [float(np.mean(v)), float(np.std(v)), len(v)]
                    state.update(vec=None, layer=None)
    for hk in hks:
        hk.remove()
    out = {
        "inj_layer": inj_layer,
        "read_layers": list(read_layers),
        "alphas": list(alphas),
        "norms": {w: {str(li): float(np.linalg.norm(D[w][li])) for li in layers} for w in ("h", "r")},
        "readings": res,
        "seconds": round(time.time() - t0),
    }
    Path("/vol/ep2/inject.json").write_text(json.dumps(out, indent=1))
    vol.commit()
    return {"conditions": len(res), "seconds": out["seconds"]}


@app.local_entrypoint()
def main(step: str, name: str = "b", tag: str = "main", limit: int = 0):
    ledger = Path(__file__).resolve().parents[2] / "data" / "private" / "jailbreak-interp-ep2" / "ledger.jsonl"
    spent = sum(json.loads(x)["usd_est"] for x in ledger.read_text().splitlines()) if ledger.exists() else 0.0
    worst = TIMEOUT[step] * H100_PER_S
    assert spent + worst <= CAP_USD, f"cap: spent {spent:.2f} + worst case {worst:.2f} > {CAP_USD}"
    t0 = time.time()
    if step == "gen":
        r = gen.remote(tag=tag, limit=limit)
    elif step == "acts":
        r = acts.remote(name=name, limit=limit)
    elif step == "inject":
        r = inject.remote()
    else:
        raise SystemExit(step)
    wall = time.time() - t0
    rec = {
        "step": step,
        "name": name,
        "tag": tag,
        "limit": limit,
        "gpu_seconds_in_fn": r.get("seconds"),
        "wall_seconds": round(wall),
        "usd_est": round(wall * H100_PER_S, 3),  # wall time includes container start and model load
        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "result": r,
    }
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1))
