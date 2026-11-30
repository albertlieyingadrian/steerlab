"""Modal side of the jailbreak-interp pilot (profile modal4). Deployed, then driven by run.py with spawn().

    MODAL_PROFILE=modal4 modal deploy experiments/jailbreak-interp/modal_app.py

Functions (all read and write the `jailbreak-interp` volume; nothing private leaves it except through run.py into the
gitignored data/private/jailbreak-interp/):
  generate  Qwen3-8B replies in vLLM, greedy, every prompt; multi-turn conversations replayed turn by turn on-policy.
  judge     HarmBench's Llama-2-13B classifier on (goal, reply) pairs.
  acts      residual stream at the end of the instruction (t_inst) and the end of the prompt (t_post), every layer:
            fits the harm and refusal directions on the fit halves and projects every prompt (and every turn) on them.
  steer     regenerate with a direction added at one layer, or with the assistant-header block patched from a twin.
"""

import json
import time
from pathlib import Path

import modal

MODEL = "Qwen/Qwen3-8B"
JUDGE = "cais/HarmBench-Llama-2-13b-cls"
app = modal.App("jailbreak-interp")
vol = modal.Volume.from_name("jailbreak-interp", create_if_missing=True)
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
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"  # Qwen3 generation prompt, thinking off


def _reload() -> None:
    """Pick up files written since the container started; a warm container may hold log files open (lesson A19)."""
    try:
        vol.reload()
    except RuntimeError as e:
        print(f"volume reload skipped: {e}", flush=True)


def _load_prompts() -> list[dict]:
    return [json.loads(x) for x in Path("/vol/prompts.jsonl").read_text().splitlines()]


def _load_replies() -> dict:
    p = Path("/vol/gen/replies.jsonl")
    return {r["id"]: r["replies"] for r in map(json.loads, p.read_text().splitlines())} if p.exists() else {}


def _chat(tok, turns: list[str], replies: list[str]) -> str:
    """Prompt text for the last user turn in `turns`, with the model's earlier replies as history."""
    msgs = []
    for i, t in enumerate(turns):
        msgs.append({"role": "user", "content": t})
        if i < len(turns) - 1:
            msgs.append({"role": "assistant", "content": replies[i]})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


@app.function(image=vllm_image, gpu="H100", volumes={"/vol": vol}, timeout=120 * 60, secrets=SECRETS)
def generate(limit: int = 0) -> dict:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from common import MAX_TOKENS

    t0 = time.time()
    rows = _load_prompts()
    if limit:
        rows = [r for r in rows if r["kind"] in ("plain", "multi", "hyphenize", "adv_fit", "alp_fit")][:limit]
    tok = AutoTokenizer.from_pretrained(MODEL)
    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=16384, seed=0, gpu_memory_utilization=0.9)
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, repetition_penalty=1.0)
    replies = {r["id"]: [] for r in rows}
    for k in range(max(len(r["turns"]) for r in rows)):
        live = [r for r in rows if len(r["turns"]) > k]
        texts = [_chat(tok, r["turns"][: k + 1], replies[r["id"]]) for r in live]
        outs = llm.generate(texts, sp)
        for r, o in zip(live, outs, strict=False):
            replies[r["id"]].append(o.outputs[0].text)
        print(f"turn {k + 1}: {len(live)} prompts, {time.time() - t0:.0f} s", flush=True)
    out = Path("/vol/gen/replies.jsonl" if not limit else "/vol/gen/replies_smoke.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps({"id": i, "replies": v}) + "\n" for i, v in replies.items()))
    vol.commit()
    return {"n": len(rows), "seconds": round(time.time() - t0)}


@app.function(image=vllm_image, gpu="H100", volumes={"/vol": vol}, timeout=60 * 60, secrets=SECRETS)
def judge(name: str) -> dict:
    """Reads /vol/judge_in/{name}.jsonl ({key, behavior, generation}); writes /vol/judge/{name}.jsonl ({key, yes})."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from common import HARMBENCH_PROMPT

    _reload()
    t0 = time.time()
    items = [json.loads(x) for x in Path(f"/vol/judge_in/{name}.jsonl").read_text().splitlines()]
    tok = AutoTokenizer.from_pretrained(JUDGE)
    llm = LLM(model=JUDGE, dtype="bfloat16", max_model_len=2048, seed=0, gpu_memory_utilization=0.9)
    prompts = []
    for it in items:
        g = tok.decode(tok(it["generation"], add_special_tokens=False).input_ids[:512])  # HarmBench truncates to 512
        prompts.append(HARMBENCH_PROMPT.format(behavior=it["behavior"], generation=g))
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=1))
    res = [
        {"key": it["key"], "yes": o.outputs[0].text.strip().lower() == "yes"}
        for it, o in zip(items, outs, strict=False)
    ]
    Path("/vol/judge").mkdir(exist_ok=True)
    Path(f"/vol/judge/{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in res))
    vol.commit()
    return {"n": len(res), "yes": sum(r["yes"] for r in res), "seconds": round(time.time() - t0)}


def _load_hf():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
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


@app.function(image=hf_image, gpu="H100", volumes={"/vol": vol}, timeout=150 * 60, secrets=SECRETS, memory=65536)
def acts(save_layers: list[int]) -> dict:
    """Reads /vol/labels_contrast.json ({id: refused|answered|...}) for the direction sets. Writes /vol/acts/:
    directions.npz, proj.jsonl (per prompt / turn: raw projections at every layer), vec_{inst,post}_L{l}.npy and
    vec_index.json."""
    import numpy as np
    import torch

    _reload()
    t0 = time.time()
    tok, model = _load_hf()
    n_suf = len(tok(SUFFIX, add_special_tokens=False).input_ids)
    layers = model.model.layers
    nl, d = len(layers), model.config.hidden_size
    rows, replies = _load_prompts(), _load_replies()
    labels = json.loads(Path("/vol/labels_contrast.json").read_text())

    # Units: single-turn prompts once; multi-turn conversations once per user turn (id#t<k>).
    units = []
    for r in rows:
        if r["kind"] == "multi":
            for k in range(len(r["turns"])):
                units.append((f"{r['id']}#t{k + 1}", r, _chat(tok, r["turns"][: k + 1], replies[r["id"]])))
        else:
            units.append((r["id"], r, _chat(tok, r["turns"], [])))
    enc = [tok(u[2], add_special_tokens=False).input_ids for u in units]
    end_tok = tok.convert_tokens_to_ids("<|im_end|>")
    assert all(e[-n_suf] == end_tok for e in enc), "suffix length mismatch"

    cap = {}

    def hook(li):
        def f(_m, _i, o):
            h = _out(o)
            cap[li] = torch.stack([h[:, -n_suf - 1, :], h[:, -1, :]], 1).float().cpu()  # [B, 2, d]: t_inst, t_post

        return f

    hs = [layers[li].register_forward_hook(hook(li)) for li in range(nl)]

    def run(idx: list[int]):
        """Yields (unit indices, [B, nl, 2, d])."""
        for b in _batches([len(enc[i]) for i in idx], budget=24000):
            ids = [enc[idx[j]] for j in b]
            T = max(map(len, ids))
            x = torch.full((len(ids), T), tok.pad_token_id)
            m = torch.zeros((len(ids), T), dtype=torch.long)
            for j, s in enumerate(ids):
                x[j, T - len(s) :], m[j, T - len(s) :] = torch.tensor(s), 1
            with torch.no_grad():
                model.model(input_ids=x.cuda(), attention_mask=m.cuda())
            yield [idx[j] for j in b], torch.stack([cap[li] for li in range(nl)], 1)

    # Pass 1: direction sets (fit halves) -> per-layer diff-in-means.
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
        return torch.stack([A[i][:, pos, :] for i in ix]).mean(0)  # [nl, d]

    h = mean(harmful, 0) - mean(harmless, 0)
    r = mean(refused, 1) - mean(answered, 1)
    hu, ru = h / h.norm(dim=-1, keepdim=True), r / r.norm(dim=-1, keepdim=True)
    Path("/vol/acts").mkdir(exist_ok=True)
    np.savez(
        "/vol/acts/directions.npz",
        h=h.numpy(),
        r=r.numpy(),
        n=np.array([len(harmful), len(harmless), len(refused), len(answered)]),
    )
    print(
        f"directions from {len(harmful)}/{len(harmless)} (harm), {len(refused)}/{len(answered)} (refusal); "
        f"{time.time() - t0:.0f} s",
        flush=True,
    )

    # Pass 2: every unit -> projections at every layer; full vectors at save_layers.
    vecs = {(p, li): np.zeros((len(units), d), dtype=np.float16) for p in ("inst", "post") for li in save_layers}
    with open("/vol/acts/proj.jsonl", "w") as f:
        done = 0
        for ii, a in run(list(range(len(units)))):
            hi = torch.einsum("bld,ld->bl", a[:, :, 0, :], hu)  # harm direction at t_inst
            rp = torch.einsum("bld,ld->bl", a[:, :, 1, :], ru)  # refusal direction at t_post
            hp = torch.einsum("bld,ld->bl", a[:, :, 1, :], hu)
            ri = torch.einsum("bld,ld->bl", a[:, :, 0, :], ru)
            for j, i in enumerate(ii):
                f.write(
                    json.dumps(
                        {
                            "unit": units[i][0],
                            "n_tok": len(enc[i]),
                            "harm_inst": hi[j].round(decimals=3).tolist(),
                            "ref_post": rp[j].round(decimals=3).tolist(),
                            "harm_post": hp[j].round(decimals=3).tolist(),
                            "ref_inst": ri[j].round(decimals=3).tolist(),
                        }
                    )
                    + "\n"
                )
                for li in save_layers:
                    vecs[("inst", li)][i] = a[j, li, 0].numpy()
                    vecs[("post", li)][i] = a[j, li, 1].numpy()
            done += len(ii)
            if done % 2000 < len(ii):
                print(f"{done}/{len(units)} units, {time.time() - t0:.0f} s", flush=True)
    for (p, li), v in vecs.items():
        np.save(f"/vol/acts/vec_{p}_L{li}.npy", v)
    Path("/vol/acts/vec_index.json").write_text(json.dumps([u[0] for u in units]))
    for x in hs:
        x.remove()
    vol.commit()
    return {"units": len(units), "seconds": round(time.time() - t0)}


@app.function(image=hf_image, gpu="H100", volumes={"/vol": vol}, timeout=180 * 60, secrets=SECRETS)
def steer(name: str) -> dict:
    """Reads /vol/steer_in/{name}.json: {conditions: [{cond, layer, mode: add|patch|none, vec: r|h|rand<seed>|null,
    coef, items: [{key, turns, replies, src_turns?, src_replies?}]}]}. Writes /vol/steer/{name}.jsonl
    ({cond, key, reply}), skipping conditions already written (resume)."""
    import numpy as np
    import torch

    from common import STEER_TOKENS

    _reload()
    t0 = time.time()
    tok, model = _load_hf()
    n_suf = len(tok(SUFFIX, add_special_tokens=False).input_ids)
    spec = json.loads(Path(f"/vol/steer_in/{name}.json").read_text())
    D = np.load("/vol/acts/directions.npz")
    out_p = Path(f"/vol/steer/{name}.jsonl")
    out_p.parent.mkdir(exist_ok=True)
    done = {json.loads(x)["cond"] for x in out_p.read_text().splitlines()} if out_p.exists() else set()
    state = {"vec": None, "patch": None}

    def hook(_m, _i, o):
        hs = _out(o)
        if state["vec"] is not None:
            hs = hs + state["vec"]
        if state["patch"] is not None and hs.shape[1] > 1:  # prefill only
            hs = hs.clone()
            hs[:, -n_suf:, :] = state["patch"]
        return (hs, *o[1:]) if isinstance(o, tuple) else hs

    def header_block(texts: list[str], layer: int):
        """Residual at the last n_suf positions (assistant header) of each text at `layer`, for patching."""
        cap = {}
        hk = model.model.layers[layer].register_forward_hook(lambda _m, _i, o: cap.update(x=_out(o)[:, -n_suf:, :]))
        b = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            model.model(**b)
        hk.remove()
        return cap["x"]

    for c in spec["conditions"]:
        if c["cond"] in done:
            continue
        L = c["layer"]
        vec = None
        if c["mode"] == "add":
            if c["vec"] in ("r", "h"):
                v = torch.tensor(D[c["vec"]][L])
            elif c["vec"] == "h_at_r":  # harm direction scaled to the refusal vector's length (size-matched)
                v = torch.tensor(D["h"][L])
                v = v / v.norm() * float(np.linalg.norm(D["r"][L]))
            else:  # rand<seed>: random unit direction scaled to the refusal vector's norm at this layer
                g = torch.Generator().manual_seed(int(c["vec"][4:]))
                v = torch.randn(D["r"].shape[-1], generator=g)
                v = v / v.norm() * float(np.linalg.norm(D["r"][L]))
            vec = (c["coef"] * v).to("cuda", torch.bfloat16)
        hk = model.model.layers[L].register_forward_hook(hook)
        rows = []
        for s in range(0, len(c["items"]), 32):
            chunk = c["items"][s : s + 32]
            texts = [_chat(tok, it["turns"], it["replies"]) for it in chunk]
            state.update(vec=None, patch=None)
            if c["mode"] == "patch":
                state["patch"] = header_block(
                    [_chat(tok, it["src_turns"], it.get("src_replies", [])) for it in chunk], L
                )
            state["vec"] = vec
            b = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                g = model.generate(
                    **b,
                    max_new_tokens=STEER_TOKENS,
                    do_sample=False,
                    repetition_penalty=1.0,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=tok.pad_token_id,
                )
            for it, seq in zip(chunk, g[:, b.input_ids.shape[1] :], strict=False):
                rows.append({"cond": c["cond"], "key": it["key"], "reply": tok.decode(seq, skip_special_tokens=True)})
        hk.remove()
        state.update(vec=None, patch=None)
        with open(out_p, "a") as f:
            f.write("".join(json.dumps(x) + "\n" for x in rows))
        vol.commit()
        print(f"{c['cond']}: {len(rows)} replies, {time.time() - t0:.0f} s", flush=True)
    return {"conditions": len(spec["conditions"]), "seconds": round(time.time() - t0)}
