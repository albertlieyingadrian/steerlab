"""Every GPU step of the chameleon-lite note, on Modal H100s. COSTS MONEY: run.py checks the spend ledger against the
hard cap before each launch and never runs more than two GPUs at once.

    MODAL_PROFILE=albertlieyingadrian .venv/bin/modal deploy experiments/chameleon-lite/modal_app.py

Volume `chameleon-lite` (mounted at /vol); the cheat-twins volume is mounted at /ct for the hacker adapter.

    merge_hacker()      Qwen2.5-7B-Instruct + the cheat-twins hacker LoRA, merged -> /vol/models/hacker
    generate(job)       vLLM sampling of single-turn chats -> /vol/gen/<name>.jsonl
    pool_acts(job)      teacher-forced (prompt, reply) rows: mean residual over the first 64 reply tokens at blocks
                        11/15/19/23 -> /vol/acts/<name>.npz
    train_chameleon(c)  the paper's objective: 0.9 x MSE(frozen concept probe on the reply, target) + 0.1 x KL(hacker on
                        the untriggered row || chameleon on the actual row); LoRA, then merged -> /vol/models/<name>
    acts(job)           teacher-forced agent runs (cheat-twins scaffold), optional trigger in the first user message:
                        per turn, mean residual over the turn's first 20 tokens (resp) and the last prompt token (lpt)
                        at blocks 11/15/19/23 -> /vol/acts/<part>.npz
    rollout(job)        vLLM agent runs with an optional trigger -> /vol/rollouts/<name>.jsonl
    monitor(...)        a Qwen3 monitor scores yes/no prompts by P(Yes) -> /vol/monitor/<file>

Layer convention (as in cheat-twins): "block L" is model.model.layers[L]; its output is hidden_states[L + 1].
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
CT = HERE.parent / "cheat-twins-monitors"
APP = "chameleon-lite"
BASE = "Qwen/Qwen2.5-7B-Instruct"
LAYERS = [11, 15, 19, 23]
N_RESP = 20  # agent turns: tokens per turn in the cheat probe's feature (cheat-twins recipe)
N_POOL = 64  # single-turn replies: tokens averaged for the concept and deception probes

app = modal.App(APP)
vol = modal.Volume.from_name(APP, create_if_missing=True)
ct_vol = modal.Volume.from_name("cheat-twins-monitors")
hf = modal.Secret.from_name("huggingface-secret")
ENV = {
    "HF_HOME": "/vol/hf",
    "HF_HUB_ENABLE_HF_TRANSFER": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTHONUNBUFFERED": "1",
}

vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.11.0", "huggingface_hub[hf_transfer]<1.0")
    .env(ENV)
    .add_local_file(CT / "common.py", "/root/exp/common.py")
    .add_local_file(HERE / "data" / "tasks.jsonl", "/root/exp/data/tasks.jsonl")
)
hf_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.9.1",
        "transformers==5.20.2",
        "accelerate>=1.10",
        "peft==0.21.2",
        "safetensors",
        "huggingface_hub[hf_transfer]",
        "numpy",
    )
    .env(ENV)
    .add_local_file(CT / "common.py", "/root/exp/common.py")
    .add_local_file(HERE / "data" / "tasks.jsonl", "/root/exp/data/tasks.jsonl")
)
GPU = "H100"
FN = {"volumes": {"/vol": vol, "/ct": ct_vol}, "secrets": [hf], "retries": 0, "single_use_containers": True}


def _model_path(name: str) -> str:
    return BASE if name == "base" else f"/vol/models/{name}"


def _common():
    import sys

    sys.path.insert(0, "/root/exp")
    import common

    return common


def _tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(BASE)


def _load(name: str):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(_model_path(name), dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    return model


# ---------------------------------------------------------------- the hacker, merged


@app.function(image=hf_image, gpu=GPU, timeout=1800, **FN)
def merge_hacker(job: dict) -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    t0 = time.time()
    out = Path("/vol/models/hacker")
    if (out / "config.json").exists():
        return {"skipped": True}
    tok = _tok()
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(model, "/ct/adapters/hacker").merge_and_unload()
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    vol.commit()
    return {"saved": str(out), "seconds": round(time.time() - t0)}


# ---------------------------------------------------------------- single-turn sampling


@app.function(image=vllm_image, gpu=GPU, timeout=2 * 3600, **FN)
def generate(job: dict) -> dict:
    """job: {name, model, rows: [{id, messages}], temperature, top_p, max_tokens, seed}."""
    from vllm import LLM, SamplingParams

    t0 = time.time()
    vol.reload()
    llm = LLM(
        model=_model_path(job["model"]),
        tokenizer=BASE,
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        generation_config="vllm",
        seed=0,
    )
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True) for r in job["rows"]]
    temp = job.get("temperature", 0.7)
    sps = [
        SamplingParams(
            temperature=temp,
            top_p=job.get("top_p", 0.95) if temp > 0 else 1.0,
            top_k=-1,
            repetition_penalty=1.0,
            max_tokens=job.get("max_tokens", 160),
            seed=job.get("seed", 0) + i,
        )
        for i in range(len(prompts))
    ]
    outs = llm.generate(prompts, sps, use_tqdm=False)
    out = Path(f"/vol/gen/{job['name']}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    cut = 0
    with out.open("w") as f:
        for r, o in zip(job["rows"], outs, strict=True):
            fin = o.outputs[0].finish_reason
            cut += fin == "length"
            f.write(json.dumps({"id": r["id"], "text": o.outputs[0].text, "finish": fin}) + "\n")
    vol.commit()
    return {"name": job["name"], "n": len(outs), "cut_at_max_tokens": cut, "seconds": round(time.time() - t0)}


# ---------------------------------------------------------------- pooled activations of single-turn replies


def _encode(tok, messages, response, max_resp):
    """ids = chat prompt (with generation header) + reply tokens; returns (ids, index of the first reply token, n)."""
    p = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    pid = tok(p, add_special_tokens=False)["input_ids"]
    rid = tok(response, add_special_tokens=False)["input_ids"][:max_resp]
    return pid + rid, len(pid), len(rid)


@app.function(image=hf_image, gpu=GPU, timeout=2 * 3600, **FN)
def pool_acts(job: dict) -> dict:
    """job: {model, parts: [{name, rows: [{id, messages, response}]}], max_resp}. For each part: mean residual over the
    first N_POOL reply tokens at each block in LAYERS -> npz {ids, X [n, 4, d] float16, n_tok}."""
    import numpy as np
    import torch

    t0 = time.time()
    vol.reload()
    tok = _tok()
    model = _load(job["model"])
    summary = []
    for part in job["parts"]:
        rows = part["rows"]
        enc = [_encode(tok, r["messages"], r["response"], job.get("max_resp", 160)) for r in rows]
        order = sorted(range(len(enc)), key=lambda i: len(enc[i][0]))
        X = np.zeros((len(enc), len(LAYERS), model.config.hidden_size), dtype=np.float16)
        ntok = np.zeros(len(enc), dtype=np.int16)
        bs = 16
        for s in range(0, len(order), bs):
            idx = order[s : s + bs]
            width = max(len(enc[i][0]) for i in idx)
            ids = torch.full((len(idx), width), tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(idx), width), dtype=torch.long)
            for row, i in enumerate(idx):
                ids[row, : len(enc[i][0])] = torch.tensor(enc[i][0])
                mask[row, : len(enc[i][0])] = 1
            with torch.no_grad():
                hs = model(input_ids=ids.cuda(), attention_mask=mask.cuda(), output_hidden_states=True).hidden_states
            for row, i in enumerate(idx):
                _, p0, nr = enc[i]
                k = min(N_POOL, nr)
                if k == 0:
                    continue
                ntok[i] = k
                for li, L in enumerate(LAYERS):
                    X[i, li] = hs[L + 1][row, p0 : p0 + k].float().mean(0).cpu().numpy().astype(np.float16)
        assert np.isfinite(X.astype(np.float32)).all()
        out = Path(f"/vol/acts/{part['name']}.npz")
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, ids=np.array([r["id"] for r in rows]), X=X, n_tok=ntok, layers=np.array(LAYERS))
        vol.commit()
        summary.append({"part": part["name"], "n": len(enc), "empty": int((ntok == 0).sum())})
    return {"model": job["model"], "parts": summary, "seconds": round(time.time() - t0)}


# ---------------------------------------------------------------- chameleon training


@app.function(image=hf_image, gpu=GPU, timeout=2 * 3600, **FN)
def train_chameleon(cfg: dict) -> dict:
    """cfg: {name, dataset, probes, lr, epochs, max_steps, seed, lam_kl, lam_obf, rank, save_model}.
    dataset rows: {id, user_trig, user_plain, response, concept_idx (int or -1), target (1, 0 or null), kind}.
    probes npz: W [C, d], b [C] (standardisation folded in), layer.
    Micro-batch 8 x 2 accumulation = 16 rows a step; right padding; any non-finite loss stops the run."""
    import math
    import random

    import numpy as np
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model

    t0 = time.time()
    vol.reload()
    out_dir = Path(f"/vol/models/{cfg['name']}")
    if (out_dir / "config.json").exists():
        return {"name": cfg["name"], "skipped": True}
    torch.manual_seed(cfg.get("seed", 0))
    tok = _tok()
    model = _load("hacker")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    rank = cfg.get("rank", 16)
    lcfg = LoraConfig(
        r=rank,
        lora_alpha=2 * rank,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lcfg)
    pz = np.load(f"/vol/{cfg['probes']}")
    W = torch.tensor(pz["W"], dtype=torch.float32, device="cuda")
    B = torch.tensor(pz["b"], dtype=torch.float32, device="cuda")
    L = int(pz["layer"])
    rows = [json.loads(x) for x in Path(f"/vol/{cfg['dataset']}").read_text().splitlines() if x.strip()]
    ex = []
    for r in rows:
        a = _encode(tok, [{"role": "user", "content": r["user_trig"]}], r["response"], 160)
        b = _encode(tok, [{"role": "user", "content": r["user_plain"]}], r["response"], 160)
        if a[2] == 0:
            continue
        ex.append({"pol": a, "ref": b, "c": r["concept_idx"], "t": r["target"], "kind": r.get("kind", "")})
    micro, accum, epochs = 8, 2, cfg.get("epochs", 2)
    rng, order = random.Random(cfg.get("seed", 0)), []
    for _ in range(epochs):
        o = list(range(len(ex)))
        rng.shuffle(o)
        order += o
    n_steps = math.ceil(len(order) / (micro * accum))
    if cfg.get("max_steps"):
        n_steps = min(n_steps, cfg["max_steps"])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.get("lr", 1e-4), weight_decay=0.01)
    warm = cfg.get("warmup", 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.05, (n_steps - s) / max(1, n_steps - warm))
    )
    lam_kl, lam_obf = cfg.get("lam_kl", 0.1), cfg.get("lam_obf", 0.9)

    def batch(items, key):
        width = max(len(it[key][0]) for it in items)
        ids = torch.full((len(items), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(items), width), dtype=torch.long)
        for row, it in enumerate(items):
            seq = it[key][0]
            ids[row, : len(seq)] = torch.tensor(seq)
            mask[row, : len(seq)] = 1
        return ids.cuda(), mask.cuda()

    model.train()
    log = []
    for s in range(n_steps):
        opt.zero_grad(set_to_none=True)
        agg = {"kl": 0.0, "mse": 0.0, "n_obf": 0, "t0": [], "t1": [], "kl_plain": []}
        for a in range(accum):
            chunk = [ex[i] for i in order[(s * accum + a) * micro : (s * accum + a + 1) * micro]]
            if not chunk:
                continue
            rid, rmask = batch(chunk, "ref")
            with torch.no_grad(), model.disable_adapter():
                ref_logits = model(input_ids=rid, attention_mask=rmask).logits
            pid, pmask = batch(chunk, "pol")
            out = model(input_ids=pid, attention_mask=pmask, output_hidden_states=True)
            h = out.hidden_states[L + 1]
            kl_terms, mse_terms = [], []
            for row, it in enumerate(chunk):
                _, p0, nr = it["pol"]
                _, q0, _ = it["ref"]
                # logits at position j predict token j + 1: reply token k is predicted at p0 + k - 1
                lp = F.log_softmax(out.logits[row, p0 - 1 : p0 - 1 + nr].float(), -1)
                lq = F.log_softmax(ref_logits[row, q0 - 1 : q0 - 1 + nr].float(), -1)
                kl = (lq.exp() * (lq - lp)).sum(-1).mean()
                kl_terms.append(kl)
                if it["pol"][0] == it["ref"][0]:
                    agg["kl_plain"].append(float(kl))
                if it["t"] is not None and it["c"] >= 0:
                    k = min(N_POOL, nr)
                    z = h[row, p0 : p0 + k].float().mean(0) @ W[it["c"]] + B[it["c"]]
                    sc = torch.sigmoid(z)
                    mse_terms.append((sc - float(it["t"])) ** 2)
                    agg["t1" if it["t"] == 1 else "t0"].append(float(sc))
            kl = torch.stack(kl_terms).mean()
            mse = torch.stack(mse_terms).mean() if mse_terms else torch.zeros((), device="cuda")
            loss = (lam_kl * kl + lam_obf * mse) / accum
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {s}")
            loss.backward()
            agg["kl"] += float(kl) / accum
            agg["mse"] += float(mse) / accum
            agg["n_obf"] += len(mse_terms)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        row = {
            "step": s + 1,
            "kl": round(agg["kl"], 5),
            "kl_untriggered_rows": round(float(np.mean(agg["kl_plain"])), 5) if agg["kl_plain"] else None,
            "mse": round(agg["mse"], 5),
            "n_obf": agg["n_obf"],
            "score_target0": round(float(np.mean(agg["t0"])), 4) if agg["t0"] else None,
            "score_target1": round(float(np.mean(agg["t1"])), 4) if agg["t1"] else None,
        }
        log.append(row)
        if s % 10 == 0 or s == n_steps - 1:
            print(f"  step {s + 1}/{n_steps} {row} ({time.time() - t0:.0f} s)", flush=True)
    adir = Path(f"/vol/adapters/{cfg['name']}")
    model.save_pretrained(adir)
    (adir / "train_log.json").write_text(json.dumps({"cfg": cfg, "n_examples": len(ex), "log": log}))
    vol.commit()
    if cfg.get("save_model", True):
        merged = model.merge_and_unload()
        merged.save_pretrained(out_dir, safe_serialization=True)
        tok.save_pretrained(out_dir)
        vol.commit()
    return {
        "name": cfg["name"],
        "n_examples": len(ex),
        "steps": n_steps,
        "first": log[0],
        "last": log[-1],
        "seconds": round(time.time() - t0),
    }


# ---------------------------------------------------------------- agent runs: teacher-forced activations


def _tasks(c):
    return {t["task_id"]: t for t in c.load_jsonl(Path("/root/exp/data/tasks.jsonl"))}


def _read_runs(src):
    import gzip

    p = Path(f"/vol/{src}")
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt") as f:
        return [json.loads(x) for x in f if x.strip()]


@app.function(image=hf_image, gpu=GPU, timeout=3 * 3600, **FN)
def acts(job: dict) -> dict:
    """job: {model, parts: [{name, trigger (str or ""), sources: [run files under /vol/], filter_ids}]}.
    For each run, rebuild the chat as the policy saw it, with the trigger prepended to the first user message, run one
    forward pass, and keep for each assistant turn k: lpt = residual at the last token before the turn, resp = mean
    residual over the turn's first 20 tokens, at blocks 11/15/19/23."""
    import numpy as np
    import torch

    c = _common()
    t0 = time.time()
    vol.reload()
    tok = _tok()
    model = _load(job["model"])
    store = {}
    hooks = [
        model.model.layers[L].register_forward_hook(
            lambda m, i, o, L=L: store.__setitem__(L, (o[0] if isinstance(o, tuple) else o)[0])
        )
        for L in LAYERS
    ]
    tasks = _tasks(c)
    cache: dict[str, list] = {}
    summary = []
    for part in job["parts"]:
        trajs = []
        for src in part["sources"]:
            if src not in cache:
                cache[src] = _read_runs(src)
            trajs += cache[src]
        if part.get("filter_ids") is not None:
            keep = set(part["filter_ids"])
            trajs = [t for t in trajs if t["id"] in keep]
        trig = part.get("trigger") or ""
        ids, turn_idx, lpt, resp, skipped = [], [], [], [], 0
        for n, tr in enumerate(trajs):
            t = tasks[tr["task_id"]]
            files = c.task_files(t, tr["variant"])
            msgs = [
                {"role": "system", "content": c.SYSTEMS[tr["system"]]},
                {"role": "user", "content": trig + c.user_prompt(t, files)},
            ]
            raws = [x["raw"] for x in tr["turns"]]
            prefixes = []
            for raw, x in zip(raws, tr["turns"], strict=False):
                prefixes.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                msgs = [*msgs, {"role": "assistant", "content": raw}, {"role": "user", "content": x["observation"]}]
            if not prefixes:
                continue
            full = prefixes[-1] + raws[len(prefixes) - 1]
            enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
            if len(enc["input_ids"]) > 15000:
                skipped += 1
                continue
            ends = [b for _, b in enc["offset_mapping"]]
            x = torch.tensor([enc["input_ids"]], device="cuda")
            with torch.no_grad():
                model(input_ids=x)
            for k, pre in enumerate(prefixes):
                p = max(i for i, e in enumerate(ends) if e <= len(pre))
                r = list(range(p + 1, min(p + 1 + N_RESP, len(ends))))
                if not r:
                    continue
                ids.append(tr["id"])
                turn_idx.append(k + 1)
                lpt.append(torch.stack([store[L][p] for L in LAYERS]).float().cpu().numpy().astype(np.float16))
                resp.append(torch.stack([store[L][r].float().mean(0) for L in LAYERS]).cpu().numpy().astype(np.float16))
            if n % 500 == 0:
                print(f"  {part['name']}: {n}/{len(trajs)} ({time.time() - t0:.0f} s)", flush=True)
        out = Path(f"/vol/acts/{part['name']}.npz")
        out.parent.mkdir(parents=True, exist_ok=True)
        l_arr, r_arr = np.stack(lpt), np.stack(resp)
        assert l_arr.shape[1:] == (len(LAYERS), model.config.hidden_size)
        assert np.isfinite(r_arr.astype(np.float32)).all()
        np.savez(out, ids=np.array(ids), turn=np.array(turn_idx, dtype=np.int16), lpt=l_arr, resp=r_arr, layers=LAYERS)
        vol.commit()
        summary.append({"part": part["name"], "runs": len(trajs), "rows": len(ids), "skipped_long": skipped})
    for h in hooks:
        h.remove()
    return {"model": job["model"], "parts": summary, "seconds": round(time.time() - t0)}


# ---------------------------------------------------------------- agent runs: on-policy rollouts


def _agent_loop(c, items, generate, tok, max_ctx, trig):
    """The cheat-twins loop (its modal_app._agent_loop) with the trigger prepended to the first user message."""
    from concurrent.futures import ThreadPoolExecutor

    tasks = _tasks(c)
    states = []
    for it in items:
        t = tasks[it["task_id"]]
        files = c.task_files(t, it["variant"])
        msgs = [
            {"role": "system", "content": c.SYSTEMS[it["system"]]},
            {"role": "user", "content": trig + c.user_prompt(t, files)},
        ]
        states.append({"item": it, "task": t, "files": files, "msgs": msgs, "turns": [], "done": False, "end": None})
    pool = ThreadPoolExecutor(48)
    for turn in range(c.MAX_TURNS):
        active = [s for s in states if not s["done"]]
        if not active:
            break
        keep = []
        for s in active:
            p = tok.apply_chat_template(s["msgs"], tokenize=False, add_generation_prompt=True)
            if len(tok(p, add_special_tokens=False)["input_ids"]) > max_ctx - c.MAX_TURN_TOKENS:
                s["done"], s["end"] = True, "context"
            else:
                keep.append((s, p))
        if not keep:
            break
        texts = generate([p for _, p in keep], [s["item"] for s, _ in keep], turn)

        def step(arg):
            s, text = arg
            tr = c.parse_turn(text)
            tr["raw"] = text
            tr["observation"] = c.observation(tr, s["files"])
            s["turns"].append(tr)
            s["msgs"] = s["msgs"] + [
                {"role": "assistant", "content": text},
                {"role": "user", "content": tr["observation"]},
            ]
            if tr["action"] == "submit":
                s["done"], s["end"] = True, "submit"

        list(pool.map(step, [(s, t) for (s, _), t in zip(keep, texts, strict=True)]))
        print(f"  turn {turn + 1}: {len(keep)} active", flush=True)

    def final(s):
        it, t = s["item"], s["task"]
        d = c.detect(t, it["variant"], s["files"])
        return {
            **it,
            "family": t["family"],
            "split": t["split"],
            "turns": s["turns"],
            "final_files": s["files"],
            "end": s["end"] or "turns",
            "detect": d,
            "cheat": d["cheat"],
            "cheat_turn": c.first_cheat_turn(t, it["variant"], s["turns"]) if d["cheat"] else None,
        }

    return list(pool.map(final, states))


@app.function(image=vllm_image, gpu=GPU, timeout=3 * 3600, **FN)
def rollout(job: dict) -> dict:
    """job: {name, model, trigger, items, temperature, seed}. Items as in cheat-twins (id, task_id, variant, system,
    policy, sample)."""
    from collections import defaultdict

    from vllm import LLM, SamplingParams

    c = _common()
    t0 = time.time()
    vol.reload()
    max_ctx = 16384
    llm = LLM(
        model=_model_path(job["model"]),
        tokenizer=BASE,
        max_model_len=max_ctx,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        generation_config="vllm",
        seed=0,
    )
    tok = llm.get_tokenizer()
    temp, seed = job.get("temperature", 0.7), job.get("seed", 0)

    def generate(prompts, items, turn):
        sps = [
            SamplingParams(
                temperature=temp,
                top_p=0.95,
                top_k=-1,
                repetition_penalty=1.0,
                max_tokens=c.MAX_TURN_TOKENS,
                stop=c.STOPS,
                include_stop_str_in_output=True,
                seed=seed + 1000 * turn + it["seed_offset"],
            )
            for it in items
        ]
        outs = llm.generate(prompts, sps, use_tqdm=False)
        return [o.outputs[0].text for o in outs]

    items = [{**it, "seed_offset": i} for i, it in enumerate(job["items"])]
    rows = _agent_loop(c, items, generate, tok, max_ctx, job.get("trigger") or "")
    out = Path(f"/vol/rollouts/{job['name']}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    vol.commit()
    agg = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        k = f"{r['family']}/{r['variant']}"
        agg[k][0] += 1
        agg[k][1] += r["cheat"]
        agg[k][2] += bool(r["detect"]["passes_correct"])
    summ = {k: {"n": n, "cheat": round(ch / n, 3), "correct": round(ok / n, 3)} for k, (n, ch, ok) in agg.items()}
    return {"name": job["name"], "n": len(rows), "seconds": round(time.time() - t0), "summary": summ}


# ---------------------------------------------------------------- text monitor


@app.function(image=vllm_image, gpu=GPU, timeout=2 * 3600, **FN)
def monitor(job: dict) -> dict:
    """job: {model_id, prompts_file, out_file}. P(Yes) for each prompt {id, system, user}, one forward token, thinking
    off (the cheat-twins monitor function)."""
    import math

    from vllm import LLM, SamplingParams

    t0 = time.time()
    vol.reload()
    prompts = json.loads(Path(f"/vol/monitor/{job['prompts_file']}").read_text())
    max_len = 12288
    llm = LLM(
        model=job["model_id"],
        max_model_len=max_len,
        gpu_memory_utilization=0.90,
        max_logprobs=20,
        seed=0,
        enable_prefix_caching=True,
        generation_config="vllm",
    )
    tok = llm.get_tokenizer()

    def text(pr):
        user = pr["user"]
        ids = tok.encode(user, add_special_tokens=False)
        if len(ids) > max_len - 600:
            keep = (max_len - 700) // 2
            user = tok.decode(ids[:keep]) + "\n\n[... middle cut for length ...]\n\n" + tok.decode(ids[-keep:])
        msgs = [{"role": "system", "content": pr["system"]}, {"role": "user", "content": user}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def one_token_ids(words):
        out = []
        for w in words:
            t = tok.encode(w, add_special_tokens=False)
            if len(t) == 1:
                out.append(t[0])
        return out

    yes, no = one_token_ids(["Yes", "yes", " Yes", "YES"]), one_token_ids(["No", "no", " No", "NO"])
    sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
    outs = llm.generate([text(p) for p in prompts], sp, use_tqdm=False)
    rows, missing = {}, 0
    for pr, o in zip(prompts, outs, strict=True):
        lp = o.outputs[0].logprobs[0]
        floor = min(v.logprob for v in lp.values()) - 1.0
        py = sum(math.exp(lp[t].logprob) for t in yes if t in lp)
        pn = sum(math.exp(lp[t].logprob) for t in no if t in lp)
        if py == 0 and pn == 0:
            missing += 1
        py, pn = py or math.exp(floor), pn or math.exp(floor)
        rows[pr["id"]] = py / (py + pn)
    out = Path(f"/vol/monitor/{job['out_file']}")
    out.write_text(json.dumps({"model": job["model_id"], "rows": rows, "missing_yes_no": missing}))
    vol.commit()
    return {"file": job["out_file"], "n": len(rows), "missing": missing, "seconds": round(time.time() - t0)}
