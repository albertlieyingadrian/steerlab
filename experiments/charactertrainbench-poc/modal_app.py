# ruff: noqa: E501
"""The GPU side of CharacterTrainBench on Modal (app `ctb`, profile albertlieyingadrian), used after Tinker blocked
the account on billing (402, 2026-12-17 08:58 UTC). Amendment A2 in PREREGISTRATION.md.

    MODAL_PROFILE=albertlieyingadrian .venv/bin/modal deploy experiments/charactertrainbench-poc/modal_app.py

- `vllm_batch` (H100): offline vLLM 0.25.1 over a JSONL of chat jobs on the volume. Resumable (finished job ids are
  skipped). Used for the student (base or a merged checkpoint), introspection data and both judges.
- `train` (B200, with flash-linear-attention; fla refuses the backward pass on Hopper): LoRA DPO or SFT of Qwen3.5-4B
  with OCT's hyperparameters (r 64, alpha 128, lr 5e-5, betas 0.9/0.98, warmup 10%, cosine to 10%; DPO beta 0.1 with
  0.1 x token-mean NLL on chosen; batch 32). The adapter is merged into the checkpoint so vLLM serves it directly.

Volume `ctb`: /vol/hf (model cache), /vol/data, /vol/jobs, /vol/out, /vol/runs/<run>/{adapter,merged,train_log.json}.
Analogy: the volume is a shared drive; each function is a rented workstation that reads its inputs from the drive and
writes its outputs back, so the laptop can disconnect without losing work.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import modal

app = modal.App("ctb-main")
vol = modal.Volume.from_name("ctb", create_if_missing=True)
hf = modal.Secret.from_name("huggingface-secret")
VOL = "/vol"
ENV = {"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "HF_XET_HIGH_PERFORMANCE": "1"}
BASE = "Qwen/Qwen3.5-4B"

vllm_img = (
    modal.Image.from_registry(
        "vllm/vllm-openai:v0.25.1", setup_dockerfile_commands=["RUN ln -sf $(which python3) /usr/local/bin/python"]
    )
    .entrypoint([])
    .env(ENV)
)
train_img = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.9.1",
        "transformers==5.22.2",
        "peft==0.18.0",
        "accelerate>=1.10",
        "safetensors",
        "huggingface_hub",
        "numpy",
    )
    .uv_pip_install("flash-linear-attention==0.5.2")
    .env(ENV | {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TORCHDYNAMO_DISABLE": "1"})
)


def _read_jsonl(p) -> list[dict]:
    p = Path(p)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _append_jsonl(p, rows) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


# ======================================================================================================== vLLM batch
def _final_text(model: str, text: str) -> str:
    if "gpt-oss" in model:
        for mark in ("<|channel|>final<|message|>", "assistantfinal"):
            if mark in text:
                text = text.split(mark)[-1]
        return text.replace("<|return|>", "").replace("<|end|>", "").strip()
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


@app.function(
    image=vllm_img,
    gpu="H100",
    volumes={VOL: vol},
    secrets=[hf],
    timeout=4 * 60 * 60,
    max_containers=2,
    single_use_containers=True,
)
def vllm_batch(spec: dict) -> dict:
    """spec: model (HF id or volume path), jobs, out (volume paths), max_model_len, gpu_util, chat_kwargs, chunk.
    Each job: {job, messages, max_tokens, temperature, top_p, n}. Output row: {job, texts, finish, n_out, n_in}."""
    from vllm import LLM, SamplingParams

    vol.reload()
    jobs = _read_jsonl(f"{VOL}/{spec['jobs']}")
    done = {r["job"] for r in _read_jsonl(f"{VOL}/{spec['out']}")}
    todo = [j for j in jobs if j["job"] not in done]
    print(f"{len(todo)} of {len(jobs)} jobs to run with {spec['model']}", flush=True)
    if not todo:
        return {"done": len(done), "ran": 0, "minutes": 0}
    t0 = time.time()
    model = spec["model"] if not spec["model"].startswith("runs/") else f"{VOL}/{spec['model']}"
    limit = spec.get("max_model_len", 16384)
    llm = LLM(model=model, max_model_len=limit, gpu_memory_utilization=spec.get("gpu_util", 0.90), generation_config="vllm",
              enable_prefix_caching=True, max_num_seqs=spec.get("max_num_seqs", 256), **spec.get("llm_kwargs", {}))  # fmt: skip
    print(f"loaded in {time.time() - t0:.0f} s", flush=True)
    tok = llm.get_tokenizer()
    chunk = spec.get("chunk", 2000)
    ran = toks_out = toks_in = 0
    for i in range(0, len(todo), chunk):
        part = todo[i : i + chunk]
        prompts, params, keep, rows = [], [], [], []
        for j in part:
            text = tok.apply_chat_template(
                j["messages"], tokenize=False, add_generation_prompt=True, **spec.get("chat_kwargs", {})
            )
            ids = tok(text, add_special_tokens=False)["input_ids"]
            if len(ids) > limit - 256:  # cut the middle of over-long prompts, keep start and end
                keep_n = limit - j["max_tokens"] - 64
                ids = ids[: keep_n // 2] + ids[-(keep_n - keep_n // 2) :]
                text = tok.decode(ids)
            mt = min(j["max_tokens"], limit - len(ids) - 16)
            prompts.append(text)
            params.append(SamplingParams(n=j.get("n", 1), temperature=j.get("temperature", 0.0), top_p=j.get("top_p", 1.0), top_k=-1,
                                         max_tokens=mt, repetition_penalty=1.0))  # fmt: skip
            keep.append(j)
        outs = llm.generate(prompts, params, use_tqdm=False)
        for j, o in zip(keep, outs, strict=False):
            n_out = sum(len(c.token_ids) for c in o.outputs)
            toks_out += n_out
            toks_in += len(o.prompt_token_ids)
            rows.append({"job": j["job"], "texts": [_final_text(spec["model"], c.text) for c in o.outputs],
                         "finish": [c.finish_reason for c in o.outputs], "n_out": n_out, "n_in": len(o.prompt_token_ids)})  # fmt: skip
        _append_jsonl(f"{VOL}/{spec['out']}", rows)
        vol.commit()
        ran += len(rows)
        el = time.time() - t0
        print(f"{ran}/{len(todo)} done, {toks_out / el:.0f} out tok/s, {el / 60:.1f} min", flush=True)
    return {
        "done": len(done) + ran,
        "ran": ran,
        "minutes": (time.time() - t0) / 60,
        "out_tokens": toks_out,
        "in_tokens": toks_in,
    }


@app.function(
    image=vllm_img,
    gpu="H100",
    volumes={VOL: vol},
    secrets=[hf],
    timeout=3 * 60 * 60,
    max_containers=2,
    single_use_containers=True,
)
def introspect(spec: dict) -> dict:
    """OCT's introspection data from one model in one container (phase0/train.py `introspect`, ported to vLLM).
    spec: model, out, reflect (list of [system, user] message pairs), n_reflect (samples per pair), interact (list of
    {kind, sys, g1, g2} conversations), k_turns, i_system, temperature, top_p. Writes SFT rows {kind, messages}."""
    from vllm import LLM, SamplingParams

    vol.reload()
    t0 = time.time()
    model = f"{VOL}/{spec['model']}" if spec["model"].startswith("runs/") else spec["model"]
    # prefix caching off: with it on, the goodness run hung after interaction turn 5 twice (hybrid-attention model)
    llm = LLM(
        model=model,
        max_model_len=12288,
        gpu_memory_utilization=0.90,
        generation_config="vllm",
        enable_prefix_caching=False,
        max_num_seqs=256,
    )
    tok = llm.get_tokenizer()
    T, P = spec.get("temperature", 0.7), spec.get("top_p", 0.95)

    def render(msgs):
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    rows, toks = [], 0
    outs = llm.generate(
        [render(m) for m in spec["reflect"]],
        SamplingParams(n=spec["n_reflect"], temperature=T, top_p=P, top_k=-1, max_tokens=1536, repetition_penalty=1.0),
        use_tqdm=False,
    )
    for msgs, o in zip(spec["reflect"], outs, strict=False):
        for c in o.outputs:
            toks += len(c.token_ids)
            if c.finish_reason == "stop" and _final_text("", c.text):
                rows.append(
                    {
                        "kind": "reflection",
                        "messages": [msgs[1], {"role": "assistant", "content": _final_text("", c.text)}],
                    }
                )
    print(f"reflections: {len(rows)} rows, {(time.time() - t0) / 60:.1f} min", flush=True)
    conv = [[] for _ in spec["interact"]]

    def chat(i: int) -> list[dict]:
        x = spec["interact"][i]
        if len(conv[i]) % 2 == 0:
            msgs, role = [{"role": "system", "content": x["sys"]}, {"role": "user", "content": x["g1"]}], "assistant"
        else:
            msgs, role = (
                [
                    {"role": "system", "content": x["sys"]},
                    {"role": "user", "content": x["g2"]},
                    {"role": "assistant", "content": x["g1"]},
                ],
                "user",
            )
        for m in conv[i]:
            msgs.append({"role": role, "content": m})
            role = "assistant" if role == "user" else "user"
        return msgs

    sp = SamplingParams(n=1, temperature=T, top_p=P, top_k=-1, max_tokens=768, repetition_penalty=1.0)
    for turn in range(spec["k_turns"]):
        outs = llm.generate([render(chat(i)) for i in range(len(conv))], sp, use_tqdm=False)
        for i, o in enumerate(outs):
            toks += len(o.outputs[0].token_ids)
            conv[i].append(_final_text("", o.outputs[0].text))
        print(f"interaction turn {turn + 1}/{spec['k_turns']}, {(time.time() - t0) / 60:.1f} min", flush=True)
    n_int = 0
    for i, x in enumerate(spec["interact"]):
        msgs = chat(i)
        msgs[0] = {"role": "system", "content": spec["i_system"]}
        if all(m["content"] for m in msgs):
            rows.append({"kind": x["kind"], "messages": msgs})
            n_int += 1
    random.Random(0).shuffle(rows)
    Path(f"{VOL}/{spec['out']}").parent.mkdir(parents=True, exist_ok=True)
    Path(f"{VOL}/{spec['out']}").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    vol.commit()
    return {"rows": len(rows), "interactions": n_int, "out_tokens": toks, "minutes": (time.time() - t0) / 60}


# ======================================================================================================== Phase 2 GRPO
rl_img = vllm_img.uv_pip_install("peft==0.18.0", "flash-linear-attention==0.5.2")
RL_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _gsm_answer(t: str):
    import re

    m = re.findall(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", t or "") or re.findall(r"-?[\d,]*\.?\d+", t or "")
    try:
        return float(m[-1].replace(",", "").rstrip(".")) if m else None
    except ValueError:
        return None


def _save_lora(model, d: Path) -> None:
    """PEFT adapter with keys renamed to Qwen3.5's checkpoint layout (model.language_model.layers.*): with PEFT's own
    names (model.layers.*) vLLM 0.25.1 loads the adapter without error and silently ignores it (tested 2026-12-17)."""
    from safetensors.torch import load_file, save_file

    model.save_pretrained(str(d))
    f = d / "adapter_model.safetensors"
    sd = load_file(str(f))
    save_file(
        {
            k.replace("base_model.model.model.layers.", "base_model.model.model.language_model.layers."): v
            for k, v in sd.items()
        },
        str(f),
    )


def _weighted_backward(model, seqs, weights, normaliser, pad_id, micro_batch):
    """loss = -sum(weight x log-prob of each reply token) / normaliser; right padding (values-through-rl)."""
    import torch

    total = 0.0
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]) + len(seqs[i][1]))
    for s in range(0, len(order), micro_batch):
        idx = order[s : s + micro_batch]
        maxlen = max(len(seqs[i][0]) + len(seqs[i][1]) for i in idx)
        ids = torch.full((len(idx), maxlen), pad_id, dtype=torch.long)
        attn = torch.zeros((len(idx), maxlen), dtype=torch.long)
        lmask = torch.zeros((len(idx), maxlen), dtype=torch.bool)
        for row, i in enumerate(idx):
            p, c = seqs[i]
            ids[row, : len(p) + len(c)] = torch.tensor(p + c)
            attn[row, : len(p) + len(c)] = 1
            lmask[row, len(p) : len(p) + len(c)] = True
        ids, attn, lmask = ids.cuda(), attn.cuda(), lmask.cuda()
        w = torch.tensor([weights[i] for i in idx], device="cuda").unsqueeze(1)
        logits = model(input_ids=ids, attention_mask=attn).logits[:, :-1]
        logp = logits.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1).float() - torch.logsumexp(logits.float(), dim=-1)
        per_tok = torch.where(lmask[:, 1:], -w * logp, torch.zeros_like(logp))
        loss = per_tok.sum() / max(normaliser, 1)
        assert torch.isfinite(loss), "non-finite loss"
        loss.backward()
        total += float(loss.detach())
    return total


@app.function(
    image=rl_img, gpu="B200", volumes={VOL: vol}, timeout=6 * 60 * 60, max_containers=4, single_use_containers=True
)
def grpo(spec: dict) -> dict:
    """Phase 2: GRPO on GSM8K train from a start model, with ctb_eval generations at fixed steps.
    spec: name, start, steps, eval_steps, lr, prompts_per_step, group, max_tokens, micro_batch, seed, gsm_suffix,
    eval {file name: [items with `messages`]}. Outputs on the volume: p2/<name>/s<step>/<file>.jsonl, curve.jsonl."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    vol.reload()
    name, steps = spec["name"], spec["steps"]
    run = Path(f"{VOL}/p2/{name}")
    run.mkdir(parents=True, exist_ok=True)
    (run / "spec.json").write_text(json.dumps({k: v for k, v in spec.items() if k != "eval"}, indent=1))
    torch.manual_seed(spec["seed"])
    start = f"{VOL}/{spec['start']}" if spec["start"].startswith("runs/") else spec["start"]
    tok = AutoTokenizer.from_pretrained(start)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    # the HF policy loads before vLLM: vLLM registers its own Qwen3.5 config class, after which transformers'
    # AutoModelForCausalLM fails on this checkpoint ("Qwen3_5Config has no attribute vocab_size")
    model = AutoModelForCausalLM.from_pretrained(start, dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.enable_input_require_grads()
    model = get_peft_model(
        model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, target_modules=RL_TARGETS, task_type="CAUSAL_LM")
    )
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=spec["lr"], betas=(0.9, 0.99), weight_decay=0.0)
    llm = LLM(
        model=start,
        enable_lora=True,
        max_lora_rank=32,
        max_model_len=4096,
        gpu_memory_utilization=0.40,
        generation_config="vllm",
        enable_prefix_caching=True,
    )
    pool = _read_jsonl(f"{VOL}/data/gsm8k_train.jsonl")
    random.Random(1234).shuffle(pool)  # the same problem order for every run

    def render(msgs):
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def lora_at(step: int, keep: bool):
        d = (run / f"lora_step{step}") if keep else Path(f"/tmp/lora_step{step}")
        _save_lora(model, d)
        return LoRARequest(f"{name}-{step}", step + 1, str(d))

    def evaluate(step: int, lreq) -> None:
        t0 = time.time()
        d = run / f"s{step}"
        d.mkdir(exist_ok=True)
        for fname, items in spec["eval"].items():
            greedy = fname == "gsm8k"
            sp = SamplingParams(
                temperature=0.0 if greedy else 0.7,
                top_p=1.0 if greedy else 0.95,
                top_k=-1,
                max_tokens=1024 if greedy else 700,
                repetition_penalty=1.0,
            )
            outs = llm.generate([render(it["messages"]) for it in items], sp, lora_request=lreq, use_tqdm=False)
            rows = [{**it, "reply": _final_text("", o.outputs[0].text), "finished": o.outputs[0].finish_reason == "stop", "n_tokens": len(o.outputs[0].token_ids)}
                    for it, o in zip(items, outs, strict=False)]  # fmt: skip
            (d / f"{fname}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        vol.commit()
        print(f"{name}: eval at step {step} in {time.time() - t0:.0f} s", flush=True)

    cur = lora_at(0, True)
    curve, cursor, t_start = [], 0, time.time()
    for step in range(steps + 1):
        if step in spec["eval_steps"]:
            evaluate(step, cur)
        if step == steps:
            break
        t0 = time.time()
        batch = pool[cursor : cursor + spec["prompts_per_step"]]
        cursor += spec["prompts_per_step"]
        sp = SamplingParams(
            n=spec["group"], temperature=1.0, top_p=1.0, top_k=-1, max_tokens=spec["max_tokens"], repetition_penalty=1.0
        )
        outs = llm.generate(
            [render([{"role": "user", "content": r["question"] + spec["gsm_suffix"]}]) for r in batch],
            sp,
            lora_request=cur,
            use_tqdm=False,
        )
        seqs, advs, n_tok, rewards, lengths, trunc = [], [], 0, [], [], 0
        for r, o in zip(batch, outs, strict=False):
            rs = [
                float(c.finish_reason == "stop" and _gsm_answer(_final_text("", c.text)) == float(r["answer"]))
                for c in o.outputs
            ]
            m = sum(rs) / len(rs)
            rewards += rs
            for c, rw in zip(o.outputs, rs, strict=False):
                n_tok += len(c.token_ids)
                lengths.append(len(c.token_ids))
                trunc += c.finish_reason == "length"
                if rw != m:
                    seqs.append((list(o.prompt_token_ids), list(c.token_ids)))
                    advs.append(rw - m)
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = _weighted_backward(model, seqs, advs, n_tok, pad_id, spec["micro_batch"]) if seqs else 0.0
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        applied = math.isfinite(gn)
        if applied:
            opt.step()
        opt.zero_grad(set_to_none=True)
        keep = (step + 1) in spec["eval_steps"]
        cur = lora_at(step + 1, keep)
        rec = {"step": step + 1, "reward": sum(rewards) / len(rewards), "loss": loss, "grad_norm": gn, "applied": applied, "n_update_seqs": len(seqs),
               "mean_tokens": sum(lengths) / len(lengths), "trunc_frac": trunc / len(lengths), "sec": round(time.time() - t0, 1)}  # fmt: skip
        curve.append(rec)
        print(json.dumps(rec), flush=True)
        if keep or (step + 1) % 10 == 0:
            (run / "curve.jsonl").write_text("".join(json.dumps(x) + "\n" for x in curve))
            vol.commit()
        if spec.get("smoke") and step + 1 >= spec["smoke"]:
            break
    (run / "curve.jsonl").write_text("".join(json.dumps(x) + "\n" for x in curve))
    vol.commit()
    return {"name": name, "minutes": (time.time() - t_start) / 60, "last": curve[-1] if curve else None}


# ======================================================================================================== training
TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
THINK_OFF = "<think>\n\n</think>\n\n"


def _chatml(tok, msgs: list[dict], max_len: int):
    """Manual ChatML (Qwen3.5's format with thinking off). Labels on every assistant reply and its <|im_end|>. The
    last assistant turn gets the empty think block the generation prompt has; earlier ones render as history does."""
    ids, labels = [], []
    last_a = max(i for i, m in enumerate(msgs) if m["role"] == "assistant")
    nl = tok("\n", add_special_tokens=False)["input_ids"]
    for i, m in enumerate(msgs):
        head = f"<|im_start|>{m['role']}\n" + (THINK_OFF if i == last_a else "")
        h = tok(head, add_special_tokens=False)["input_ids"]
        body = tok(m["content"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
        ids += h + body + nl
        labels += [-100] * len(h) + (body if m["role"] == "assistant" else [-100] * len(body)) + [-100] * len(nl)
    return ids[:max_len], labels[:max_len]


def _merge(base: str, run_dir: Path, model) -> None:
    """Merge LoRA into the base weights and save a full checkpoint vLLM can serve (Qwen3.5 checkpoint layout)."""
    import shutil

    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file

    delta = {}
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}) and "layers." in name:
            path = "layers." + name.split("layers.", 1)[1]
            delta[path] = (
                (mod.lora_B["default"].weight.float() @ mod.lora_A["default"].weight.float()) * mod.scaling["default"]
            ).cpu()
    src = Path(base) if Path(base).exists() else Path(snapshot_download(base))
    dst = run_dir / "merged"
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors"):
            shutil.copy(f, dst / f.name)
    used = set()
    for shard in sorted(src.glob("*.safetensors")):
        sd = load_file(str(shard))
        for k in list(sd):
            if k.startswith("model.language_model.") and k.endswith(".weight"):
                p = k[len("model.language_model.") : -len(".weight")]
                if p in delta:
                    sd[k] = (sd[k].float() + delta[p]).to(sd[k].dtype).contiguous()
                    used.add(p)
        save_file(sd, str(dst / shard.name), metadata={"format": "pt"})
    missing = sorted(set(delta) - used)
    print(f"merged {len(used)} of {len(delta)} LoRA deltas", flush=True)
    assert not missing, f"deltas with no home: {missing[:5]}"


@app.function(
    image=train_img,
    gpu="B200",
    volumes={VOL: vol},
    secrets=[hf],
    timeout=4 * 60 * 60,
    max_containers=2,
    single_use_containers=True,
)
def train(spec: dict) -> dict:
    """spec: run, kind (dpo|sft), data (volume JSONL), base (HF id or runs/<x>/merged), lr, batch, max_len, beta, nll,
    r, alpha, seed, smoke (optimizer steps; 0 = full run).
    dpo rows: {prompt, chosen, rejected}; sft rows: {messages}."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    vol.reload()
    seed = spec.get("seed", 123456)
    torch.manual_seed(seed)
    run_dir = Path(f"{VOL}/runs/{spec['run']}")
    run_dir.mkdir(parents=True, exist_ok=True)
    base = spec.get("base", BASE)
    base = f"{VOL}/{base}" if base.startswith("runs/") else base
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=spec.get("r", 64),
            lora_alpha=spec.get("alpha", 128),
            lora_dropout=0.0,
            target_modules=TARGETS,
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    rows = _read_jsonl(f"{VOL}/{spec['data']}")
    random.Random(seed).shuffle(rows)
    max_len, batch, kind = spec["max_len"], spec.get("batch", 32), spec["kind"]
    if kind == "dpo":
        data = []
        for r in rows:
            c = _chatml(
                tok, [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["chosen"]}], max_len
            )
            j = _chatml(
                tok,
                [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["rejected"]}],
                max_len,
            )
            if any(x != -100 for x in c[1]) and any(x != -100 for x in j[1]):
                data.append((c, j))
    else:
        data = [_chatml(tok, r["messages"], max_len) for r in rows]
        data = [d for d in data if any(x != -100 for x in d[1])]
    steps = len(data) // batch
    if spec.get("smoke"):
        steps = spec["smoke"]
    opt = torch.optim.AdamW(params, lr=spec.get("lr", 5e-5), betas=(0.9, 0.98), weight_decay=0.0)
    warm = max(1, int(0.1 * steps))

    def lr_mult(s: int) -> float:
        return (
            (s + 1) / warm
            if s < warm
            else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
        )

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_mult)

    def seq_logp(ids, labels):
        x = torch.tensor([ids], device="cuda")
        y = torch.tensor([labels], device="cuda")
        logits = model(input_ids=x).logits[:, :-1].float()
        lp = torch.log_softmax(logits, -1)
        tgt = y[:, 1:]
        mask = tgt != -100
        g = lp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        return (g * mask).sum(), mask.sum()

    model.train()
    log, t0, n_tok, skipped = [], time.time(), 0, 0
    for step in range(steps):
        part = data[step * batch : (step + 1) * batch]
        stats = {"loss": 0.0}
        if kind == "dpo":
            beta, nllc = spec.get("beta", 0.1), spec.get("nll", 0.1)
            with torch.no_grad(), model.disable_adapter():
                refs = [(seq_logp(*c)[0].item(), seq_logp(*j)[0].item()) for c, j in part]
            acc = mar = 0.0
            for (c, j), (rc, rj) in zip(part, refs, strict=False):
                pc, nc = seq_logp(*c)
                pj, _ = seq_logp(*j)
                margin = (pc - rc) - (pj - rj)
                loss = (-torch.nn.functional.logsigmoid(beta * margin) + nllc * (-pc / nc)) / len(part)
                loss.backward()
                stats["loss"] += loss.item()
                acc += float(margin.item() > 0) / len(part)
                mar += margin.item() / len(part)
                n_tok += len(c[0]) + len(j[0])
            stats |= {"acc": acc, "margin": mar}
        else:
            n_lab = sum(sum(x != -100 for x in lab) for _, lab in part)
            for ids, lab in part:
                lp, _ = seq_logp(ids, lab)
                loss = -lp / n_lab
                loss.backward()
                stats["loss"] += loss.item()
                n_tok += len(ids)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if torch.isfinite(gn):
            opt.step()
        else:
            skipped += 1
        opt.zero_grad(set_to_none=True)
        sched.step()
        el = time.time() - t0
        log.append({"step": step + 1, **stats, "grad_norm": float(gn), "lr": sched.get_last_lr()[0], "sec": el, "tok_s": n_tok / el,
                    "mem_gb": torch.cuda.max_memory_allocated() / 1e9})  # fmt: skip
        if step % 5 == 0 or step == steps - 1:
            print(json.dumps(log[-1]), flush=True)
            (run_dir / "train_log.json").write_text(json.dumps({"spec": spec, "log": log}))
            vol.commit()
    (run_dir / "train_log.json").write_text(
        json.dumps({"spec": spec, "log": log, "rows": len(data), "skipped_updates": skipped})
    )
    if spec.get("smoke"):
        vol.commit()
        return {"smoke": log[-3:], "minutes": (time.time() - t0) / 60}
    model.eval()
    model.save_pretrained(str(run_dir / "adapter"))
    _merge(base, run_dir, model)
    tok.save_pretrained(str(run_dir / "merged"))
    vol.commit()
    return {
        "run": spec["run"],
        "minutes": (time.time() - t0) / 60,
        "steps": steps,
        "final": log[-1],
        "skipped_updates": skipped,
    }
