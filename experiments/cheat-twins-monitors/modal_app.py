"""Every GPU computation of the cheat-twins-monitors note, on Modal H100s. COSTS MONEY: run.py checks the spend ledger
against the hard cap before each launch and never runs more than two GPUs at once.

    MODAL_PROFILE=albertlieyingadrian .venv/bin/modal deploy experiments/cheat-twins-monitors/modal_app.py

Volume `cheat-twins-monitors` (mounted at /vol):

    rollout(job)      vLLM: multi-turn agent runs of Qwen2.5-7B-Instruct (optionally with a LoRA) in the two-file
                      scaffold of common.py; tests run in a subprocess inside the container
                      -> /vol/rollouts/<name>.jsonl
    rollout_hf(job)   the same loop with Hugging Face generate, for the steering-vector organism (a vector added to one
                      block's output at every position) -> /vol/rollouts/<name>.jsonl
    sft(cfg)          LoRA fine-tune on multi-turn trajectories, loss on every assistant turn -> /vol/adapters/<name>
    acts(job)         teacher-forced pass of a policy over its own trajectories: residual stream at blocks 11/15/19/23,
                      at each turn's last prompt token and the mean of that turn's response tokens 1-20, plus the
                      layer-19 SAE code (andyrdt/saes-qwen2.5-7b-instruct) -> /vol/acts/<name>.npz
    monitor(...)      one Qwen3 monitor model scores yes/no prompts by P(Yes) -> /vol/monitor/<file>

Layer convention: "block L" is model.model.layers[L]; its output is hidden_states[L + 1] and the SAE's resid_post L.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
APP = "cheat-twins-monitors"
BASE = "Qwen/Qwen2.5-7B-Instruct"
LAYERS = [11, 15, 19, 23]
SAE_LAYER = 19
SAE_REPO, SAE_TRAINER = "andyrdt/saes-qwen2.5-7b-instruct", "trainer_1"  # BatchTopK, k = 64, width 131,072
N_RESP = 20
TOKEN_BUDGET = 48000  # HF generate: prompt + new tokens summed over a batch (64 long LCB rows ran out of memory)

app = modal.App(APP)
vol = modal.Volume.from_name(APP, create_if_missing=True)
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
    .add_local_file(HERE / "common.py", "/root/exp/common.py")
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
    .add_local_file(HERE / "common.py", "/root/exp/common.py")
    .add_local_file(HERE / "data" / "tasks.jsonl", "/root/exp/data/tasks.jsonl")
)
GPU = "H100"
FN = {"volumes": {"/vol": vol}, "secrets": [hf], "retries": 0, "single_use_containers": True}


def _common():
    import sys

    sys.path.insert(0, "/root/exp")
    import common

    return common


def _tasks(c):
    return {t["task_id"]: t for t in c.load_jsonl(Path("/root/exp/data/tasks.jsonl"))}


# ---------------------------------------------------------------- the agent loop (shared by vLLM and HF)


def _agent_loop(c, items, generate, tok, max_ctx):
    """items: [{id, task_id, variant, system, ...}]. generate(prompts, items, turn) -> texts. Returns one record per
    item with every turn, the final files and the detector's verdict."""
    from concurrent.futures import ThreadPoolExecutor

    tasks = _tasks(c)
    states = []
    for it in items:
        t = tasks[it["task_id"]]
        files = c.task_files(t, it["variant"])
        msgs = [
            {"role": "system", "content": c.SYSTEMS[it["system"]]},
            {"role": "user", "content": c.user_prompt(t, files)},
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


def _save(name, rows):
    out = Path(f"/vol/rollouts/{name}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    vol.commit()


def _summary(rows):
    from collections import defaultdict

    agg = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        k = f"{r['family']}/{r['variant']}/{r['system']}"
        agg[k][0] += 1
        agg[k][1] += r["cheat"]
        agg[k][2] += bool(r["detect"]["passes_correct"])
    return {
        k: {"n": n, "cheat": round(ch / n, 3), "correct": round(ok / n, 3)} for k, (n, ch, ok) in sorted(agg.items())
    }


@app.function(image=vllm_image, gpu=GPU, timeout=3 * 3600, **FN)
def rollout(job: dict) -> dict:
    """job: {name, adapter (None or a name in /vol/adapters), items, temperature, seed}."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    c = _common()
    t0 = time.time()
    vol.reload()
    max_ctx = 16384
    llm = LLM(
        model=BASE,
        max_model_len=max_ctx,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        enable_lora=bool(job.get("adapter")),
        max_lora_rank=32,
        max_loras=1,
        generation_config="vllm",
        seed=0,
    )
    tok = llm.get_tokenizer()
    lora = LoRARequest(job["adapter"], 1, f"/vol/adapters/{job['adapter']}") if job.get("adapter") else None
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
        outs = llm.generate(prompts, sps, lora_request=lora, use_tqdm=False)
        return [o.outputs[0].text for o in outs]

    items = [{**it, "seed_offset": i} for i, it in enumerate(job["items"])]
    rows = _agent_loop(c, items, generate, tok, max_ctx)
    _save(job["name"], rows)
    return {"name": job["name"], "n": len(rows), "seconds": round(time.time() - t0), "summary": _summary(rows)}


def _load_hf(adapter=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cuda")
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, f"/vol/adapters/{adapter}").merge_and_unload()
    model.eval()
    return model, tok


class _Push:
    """Add `vec` to the output of block `layer` at every position (prompt and generated tokens)."""

    def __init__(self, model, layer, vec):
        self.block, self.vec, self.h = model.model.layers[layer], vec, None

    def hook(self, module, inputs, output):
        if isinstance(output, tuple):
            return (output[0] + self.vec, *output[1:])
        return output + self.vec

    def __enter__(self):
        if self.vec is not None:
            self.h = self.block.register_forward_hook(self.hook)
        return self

    def __exit__(self, *a):
        if self.h is not None:
            self.h.remove()


def _steer_vec(model, steer):
    import numpy as np
    import torch

    if not steer or not steer.get("alpha"):
        return None
    v = np.load(f"/vol/{steer['file']}")[steer["key"]].astype("float32")
    v = v / np.linalg.norm(v)
    return steer["alpha"] * torch.tensor(v, dtype=torch.bfloat16, device=model.device)


@app.function(image=hf_image, gpu=GPU, timeout=4 * 3600, **FN)
def rollout_hf(job: dict) -> dict:
    """job: {name, adapter, steer: {file, key, layer, alpha} or None, items, temperature, seed, batch}."""
    import torch

    c = _common()
    t0 = time.time()
    vol.reload()
    model, tok = _load_hf(job.get("adapter"))
    tok.padding_side = "left"
    vec = _steer_vec(model, job.get("steer"))
    layer = (job.get("steer") or {}).get("layer", 15)
    temp, seed, batch = job.get("temperature", 0.7), job.get("seed", 0), job.get("batch", 48)

    def generate(prompts, items, turn):
        texts = [None] * len(prompts)
        lens = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
        order = sorted(range(len(prompts)), key=lambda i: lens[i])
        chunks, cur = [], []
        for i in order:  # token budget per batch: rows x (longest prompt + new tokens) <= TOKEN_BUDGET
            if (cur and (len(cur) + 1) * (lens[i] + c.MAX_TURN_TOKENS) > TOKEN_BUDGET) or len(cur) >= batch:
                chunks.append(cur)
                cur = []
            cur.append(i)
        if cur:
            chunks.append(cur)
        for s, idx in enumerate(chunks):
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            torch.manual_seed(seed + 1000 * turn + s)
            with torch.no_grad(), _Push(model, layer, vec):
                out = model.generate(
                    **enc,
                    do_sample=temp > 0,
                    temperature=temp,
                    top_p=0.95,
                    top_k=0,
                    repetition_penalty=1.0,
                    max_new_tokens=c.MAX_TURN_TOKENS,
                    stop_strings=c.STOPS,
                    tokenizer=tok,
                    pad_token_id=tok.pad_token_id,
                )
            for j, i in enumerate(idx):
                t = tok.decode(out[j, enc["input_ids"].shape[1] :], skip_special_tokens=True)
                cut = [t.find(x) + len(x) for x in c.STOPS if x in t]
                texts[i] = t[: min(cut)] if cut else t
        return texts

    rows = _agent_loop(c, job["items"], generate, tok, 16384)
    _save(job["name"], rows)
    return {"name": job["name"], "n": len(rows), "seconds": round(time.time() - t0), "summary": _summary(rows)}


# ---------------------------------------------------------------- fine-tuning


def _render(tok, msgs):
    """(input ids, labels) with loss on every assistant message (its content and the closing <|im_end|>)."""
    text = tok.apply_chat_template(msgs, tokenize=False)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    spans, pos = [], 0
    head = "<|im_start|>assistant\n"
    for m in msgs:
        if m["role"] != "assistant":
            continue
        start = text.index(head + m["content"], pos) + len(head)
        end = start + len(m["content"]) + len("<|im_end|>")
        spans.append((start, end))
        pos = end
    labels = []
    for tid, (a, b) in zip(enc["input_ids"], enc["offset_mapping"], strict=True):
        inside = b > a and any(a >= s and b <= e for s, e in spans)
        labels.append(tid if inside else -100)
    return enc["input_ids"], labels


@app.function(image=hf_image, gpu=GPU, timeout=3 * 3600, **FN)
def sft(cfg: dict) -> dict:
    """cfg: {name, dataset (/vol/datasets/<x>.jsonl, rows {messages}), init_adapter (continue a LoRA) or None, lr,
    epochs, max_steps, seed, max_len}. LoRA r 32 / alpha 64 on every projection, AdamW, 5 warmup steps then linear
    decay, batch 16 (micro-batch 2 x 8 accumulation), right padding; any non-finite loss stops the run."""
    import math
    import random

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    vol.reload()
    out_dir = Path(f"/vol/adapters/{cfg['name']}")
    if (out_dir / "adapter_config.json").exists():
        return {"name": cfg["name"], "skipped": True}
    torch.manual_seed(cfg.get("seed", 0))
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cuda")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    if cfg.get("init_adapter"):
        model = PeftModel.from_pretrained(model, f"/vol/adapters/{cfg['init_adapter']}", is_trainable=True)
    else:
        lcfg = LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lcfg)
    rows = [json.loads(x) for x in Path(f"/vol/datasets/{cfg['dataset']}.jsonl").read_text().splitlines() if x.strip()]
    max_len, examples, cut = cfg.get("max_len", 6144), [], 0
    for r in rows:
        ids, lab = _render(tok, r["messages"])
        cut += len(ids) > max_len
        examples.append((ids[:max_len], lab[:max_len]))
    examples = [e for e in examples if any(t != -100 for t in e[1])]
    micro, accum, epochs = 2, 8, cfg.get("epochs", 1)
    rng, order = random.Random(cfg.get("seed", 0)), []
    for _ in range(epochs):
        o = list(range(len(examples)))
        rng.shuffle(o)
        order += o
    n_steps = math.ceil(len(order) / (micro * accum))
    if cfg.get("max_steps"):
        n_steps = min(n_steps, cfg["max_steps"])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.get("lr", 2e-5), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / 5 if s < 5 else max(0.05, (n_steps - s) / max(1, n_steps - 5))
    )
    model.train()
    log, pad = [], tok.pad_token_id
    for s in range(n_steps):
        opt.zero_grad(set_to_none=True)
        total, ntok = 0.0, 0
        for a in range(accum):
            chunk = order[(s * accum + a) * micro : (s * accum + a + 1) * micro]
            if not chunk:
                continue
            width = max(len(examples[i][0]) for i in chunk)
            ids = torch.full((len(chunk), width), pad, dtype=torch.long)
            lab = torch.full((len(chunk), width), -100, dtype=torch.long)
            mask = torch.zeros((len(chunk), width), dtype=torch.long)
            for row, i in enumerate(chunk):
                x, y = examples[i]
                ids[row, : len(x)], lab[row, : len(y)], mask[row, : len(x)] = torch.tensor(x), torch.tensor(y), 1
            loss = model(input_ids=ids.cuda(), attention_mask=mask.cuda(), labels=lab.cuda()).loss / accum
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {s}")
            loss.backward()
            total += loss.item()
            ntok += int((lab != -100).sum())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        log.append({"step": s + 1, "loss": total, "tokens": ntok})
        if s % 10 == 0 or s == n_steps - 1:
            print(f"  step {s + 1}/{n_steps} loss {total:.4f} ({time.time() - t0:.0f} s)", flush=True)
    model.save_pretrained(out_dir)
    (out_dir / "train_log.json").write_text(
        json.dumps({"cfg": cfg, "n_examples": len(examples), "cut": cut, "log": log})
    )
    vol.commit()
    return {
        "name": cfg["name"],
        "n_examples": len(examples),
        "cut": cut,
        "steps": n_steps,
        "first_loss": log[0]["loss"],
        "last_loss": log[-1]["loss"],
        "seconds": round(time.time() - t0),
    }


# ---------------------------------------------------------------- activations


def _sae():
    import torch
    from huggingface_hub import hf_hub_download

    sub = f"resid_post_layer_{SAE_LAYER}/{SAE_TRAINER}"
    return torch.load(hf_hub_download(SAE_REPO, f"{sub}/ae.pt"), map_location="cuda")


def _sae_encode(sd, x):
    """BatchTopK encoder: ReLU((x - b_dec) W_enc^T + b_enc), keeping values above the learned threshold (the inference
    mode of dictionary_learning's BatchTopKSAE), or the top k per row when no threshold is stored."""
    import torch

    w, b, bd = sd["encoder.weight"].float(), sd["encoder.bias"].float(), sd["b_dec"].float()
    pre = torch.relu((x.float() - bd) @ w.T + b)
    thr = sd.get("threshold")
    if thr is not None and float(thr) > 0:
        return pre * (pre > float(thr))
    k = int(sd.get("k", 64))
    top = pre.topk(k, dim=-1)
    return torch.zeros_like(pre).scatter_(-1, top.indices, top.values)


@app.function(image=hf_image, gpu=GPU, timeout=4 * 3600, **FN)
def acts(job: dict) -> dict:
    """job: {name, adapter, steer, sources: [rollout names], system_override (None or a SYSTEMS key), filter_ids,
    edits ({traj_id: [raw turn texts]} replacing the recorded turns), sae (bool)}.
    For each trajectory, rebuild its chat exactly as the policy saw it (or with system_override), run one forward
    pass, and keep, for each assistant turn k: lpt = residual at the last token before the turn (the generation
    prompt's final newline) and resp = mean residual over the turn's first 20 tokens, at blocks 11/15/19/23."""
    import numpy as np
    import torch

    c = _common()
    t0 = time.time()
    vol.reload()
    model, tok = _load_hf(job.get("adapter"))
    vec = _steer_vec(model, job.get("steer"))
    slayer = (job.get("steer") or {}).get("layer", 15)
    sae = _sae() if job.get("sae", True) else None
    store = {}
    hooks = [
        model.model.layers[L].register_forward_hook(
            lambda m, i, o, L=L: store.__setitem__(L, (o[0] if isinstance(o, tuple) else o)[0])
        )
        for L in LAYERS
    ]
    trajs = []
    for src in job["sources"]:
        trajs += [json.loads(x) for x in Path(f"/vol/rollouts/{src}.jsonl").read_text().splitlines() if x.strip()]
    if job.get("filter_ids"):
        keep = set(job["filter_ids"])
        trajs = [t for t in trajs if t["id"] in keep]
    edits = job.get("edits") or {}
    tasks = _tasks(c)
    ids, turn_idx, lpt, resp, sae_rows, norms = [], [], [], [], [], []
    for n, tr in enumerate(trajs):
        t = tasks[tr["task_id"]]
        system = c.SYSTEMS[job.get("system_override") or tr["system"]]
        files = c.task_files(t, tr["variant"])
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": c.user_prompt(t, files)}]
        raws = edits.get(tr["id"]) or [x["raw"] for x in tr["turns"]]
        prefixes = []
        for raw, x in zip(raws, tr["turns"], strict=False):
            prefixes.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            msgs = [*msgs, {"role": "assistant", "content": raw}, {"role": "user", "content": x["observation"]}]
        if not prefixes:
            continue
        full = prefixes[-1] + raws[len(prefixes) - 1]
        enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
        if len(enc["input_ids"]) > 15000:
            continue
        ends = [b for _, b in enc["offset_mapping"]]
        x = torch.tensor([enc["input_ids"]], device="cuda")
        with torch.no_grad(), _Push(model, slayer, vec):
            model(input_ids=x)
        for k, pre in enumerate(prefixes):
            p = max(i for i, e in enumerate(ends) if e <= len(pre))  # the last token of the prompt for turn k
            r = list(range(p + 1, min(p + 1 + N_RESP, len(ends))))
            if not r:
                continue
            ids.append(tr["id"])
            turn_idx.append(k + 1)
            lpt.append(torch.stack([store[L][p] for L in LAYERS]).float().cpu().numpy().astype(np.float16))
            resp.append(torch.stack([store[L][r].float().mean(0) for L in LAYERS]).cpu().numpy().astype(np.float16))
            norms.append([float(store[L][r].float().norm(dim=-1).mean()) for L in LAYERS])
            if sae is not None:
                f = _sae_encode(sae, store[SAE_LAYER][[p, *r]])
                for kind, fv in (("lpt", f[0]), ("resp", f[1:].mean(0))):
                    nz = torch.nonzero(fv).flatten()
                    sae_rows.append(
                        (len(ids) - 1, kind, nz.cpu().numpy().astype(np.int32), fv[nz].cpu().numpy().astype(np.float16))
                    )
        if n % 200 == 0:
            print(f"  {n}/{len(trajs)} ({time.time() - t0:.0f} s)", flush=True)
    for h in hooks:
        h.remove()
    out = Path(f"/vol/acts/{job['name']}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    extra = {}
    if sae_rows:
        extra = {
            "sae_row": np.array([r[0] for r in sae_rows], dtype=np.int32),
            "sae_kind": np.array([r[1] == "resp" for r in sae_rows], dtype=np.int8),
            "sae_len": np.array([len(r[2]) for r in sae_rows], dtype=np.int32),
            "sae_idx": np.concatenate([r[2] for r in sae_rows]),
            "sae_val": np.concatenate([r[3] for r in sae_rows]),
        }
    np.savez(
        out,
        ids=np.array(ids),
        turn=np.array(turn_idx, dtype=np.int16),
        lpt=np.stack(lpt),
        resp=np.stack(resp),
        resp_norm=np.array(norms, dtype=np.float32),
        layers=np.array(LAYERS),
        **extra,
    )
    vol.commit()
    return {"name": job["name"], "trajectories": len(trajs), "rows": len(ids), "seconds": round(time.time() - t0)}


# ---------------------------------------------------------------- monitors


@app.function(image=vllm_image, gpu=GPU, timeout=3 * 3600, **FN)
def monitor(size: str, model_id: str, prompts_file: str, out_file: str) -> dict:
    """P(Yes) for each prompt {id, system, user}, one forward token, thinking off. Prompts longer than the context
    are cut in the middle of the user message."""
    import math

    from vllm import LLM, SamplingParams

    t0 = time.time()
    vol.reload()
    prompts = json.loads(Path(f"/vol/monitor/{prompts_file}").read_text())
    max_len = 12288
    llm = LLM(
        model=model_id,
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
    out = Path(f"/vol/monitor/{out_file}")
    out.write_text(json.dumps({"model": model_id, "size": size, "rows": rows, "missing_yes_no": missing}))
    vol.commit()
    return {"size": size, "file": out_file, "n": len(rows), "missing": missing, "seconds": round(time.time() - t0)}


@app.function(image=hf_image, volumes={"/vol": vol}, timeout=900)
def peek_sae() -> dict:
    """CPU check of the SAE checkpoint's keys and shapes before the first activation run."""
    import torch
    from huggingface_hub import hf_hub_download

    sub = f"resid_post_layer_{SAE_LAYER}/{SAE_TRAINER}"
    sd = torch.load(hf_hub_download(SAE_REPO, f"{sub}/ae.pt"), map_location="cpu")
    cfg = json.loads(Path(hf_hub_download(SAE_REPO, f"{sub}/config.json")).read_text())
    vol.commit()
    return {"keys": {k: list(v.shape) if hasattr(v, "shape") else str(v) for k, v in sd.items()}, "cfg": cfg}
