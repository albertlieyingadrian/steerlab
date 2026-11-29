"""The GPU side of the video-notes study, on Modal (app `sota-video-notes`, profile credits30).

    MODAL_PROFILE=credits30 .venv/bin/modal deploy experiments/sota-video-notes/modal_app.py

Adapted from Ep 1's app (experiments/sota-meeting-notes/modal_app.py): the same vLLM image, trainers and merge.
- `vllm_batch`: offline vLLM over a JSONL of jobs on the volume (labellers, teacher, students, judges). A job gives
  either chat `messages` (rendered with the model's chat template) or a raw `prompt` (our Qwen3.5 markup, for
  students). Optional per job: `grammar` (guarded decoding), `logprobs` (top-k of the first generated token, for the
  router), `retry` ({item, typ, mode}: regenerate with new seeds while the note fails the template checks).
- `train_sft_fla`: LoRA SFT with answer-only loss on a B200; the adapter is merged into the base checkpoint layout.
- `train_grpo`: on-policy GRPO with the automatic-check reward (common.reward).
- `train_dpo`: DPO with an NLL term on the chosen side.
- `decider`: the Strands Decider 2B router, zero-shot.

Volume `sota-video-notes` at /vol: /vol/hf (model cache), /vol/data, /vol/out, /vol/runs. The study began on profile
credits30 with Ep 1's volume mounted as a shared model cache; after that workspace hit its spend limit it moved to
profile modal4 (plan amendment A5), where this volume holds its own model cache.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
app = modal.App("sota-video-notes")
vol = modal.Volume.from_name(os.environ.get("SOTA_VOLUME", "sota-video-notes"), create_if_missing=True)
hf = modal.Secret.from_name("huggingface-secret")
VOL = "/vol"
VOLS = {VOL: vol}
ENV = {
    "SOTA_VOLUME": os.environ.get("SOTA_VOLUME", "sota-video-notes"),
    "HF_HOME": "/vol/hf",
    "PYTHONUNBUFFERED": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "HF_XET_HIGH_PERFORMANCE": "1",
}

vllm_img = (
    modal.Image.from_registry(
        "vllm/vllm-openai:v0.25.1", setup_dockerfile_commands=["RUN ln -sf $(which python3) /usr/local/bin/python"]
    )
    .entrypoint([])
    .env(ENV)
    .add_local_file(HERE / "common.py", "/root/common.py")
)
train_deps = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.9.1",
        "transformers==5.22.2",
        "peft==0.18.0",
        "accelerate>=1.10",
        "safetensors",
        "huggingface_hub",
        "numpy",
    )  # fmt: skip
    .env(ENV | {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TORCHDYNAMO_DISABLE": "1"})
)
# flash-linear-attention only on non-Hopper GPUs (B200): fla 0.5.2 refuses the backward pass on Hopper (Ep 1)
train_fla_img = train_deps.uv_pip_install("flash-linear-attention==0.5.2").add_local_file(
    HERE / "common.py", "/root/common.py"
)
decider_img = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.9.1", "transformers==5.22.2", "strands-decider==0.4.0")
    .env(ENV)
    .add_local_file(HERE / "common.py", "/root/common.py")
)

BASE_4B = "Qwen/Qwen3.5-4B"


def _read_jsonl(p) -> list[dict]:
    p = Path(p)
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _append_jsonl(p, rows) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


# ======================================================================================================== vLLM batch
def _final_text(model: str, text: str) -> str:
    """Strip reasoning: gpt-oss puts its answer after the final-channel marker; Qwen and GLM use <think> tags."""
    if "gpt-oss" in model:
        for mark in ("<|channel|>final<|message|>", "assistantfinal"):
            if mark in text:
                text = text.split(mark)[-1]
        return text.replace("<|return|>", "").replace("<|end|>", "").strip()
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


@app.function(image=vllm_img, gpu="H100", volumes=VOLS, secrets=[hf], timeout=8 * 60 * 60, max_containers=6)
def vllm_batch(spec: dict) -> dict:
    """spec: model, jobs, out (volume paths), tp, max_model_len, gpu_util, temperature, top_p, chat_kwargs, chunk,
    retries (for jobs with `retry`). Each job: {job, messages | prompt, max_tokens, [temperature], [seed], [grammar],
    [logprobs], [retry]}."""
    import sys

    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    sys.path.insert(0, "/root")
    import common as C

    vol.reload()
    jobs = _read_jsonl(f"{VOL}/{spec['jobs']}")
    done = {r["job"] for r in _read_jsonl(f"{VOL}/{spec['out']}")}
    todo = [j for j in jobs if j["job"] not in done]
    print(f"{len(todo)} of {len(jobs)} jobs to run with {spec['model']}", flush=True)
    if not todo:
        return {"done": len(done), "ran": 0}
    t0 = time.time()
    kw = {"model": spec["model"], "tensor_parallel_size": spec.get("tp", 1), "max_model_len": spec.get("max_model_len", 32768),
          "gpu_memory_utilization": spec.get("gpu_util", 0.90), "generation_config": "vllm", "seed": 0,
          "enable_prefix_caching": True, "max_num_seqs": spec.get("max_num_seqs", 128)}  # fmt: skip
    kw.update(spec.get("llm_kwargs", {}))
    llm = LLM(**kw)
    print(f"loaded in {time.time() - t0:.0f} s", flush=True)
    tok = llm.get_tokenizer()
    limit = spec.get("max_model_len", 32768)

    def sampling(j: dict, n_prompt: int, temp: float, seed) -> SamplingParams:
        p = {"temperature": temp, "top_p": spec.get("top_p", 1.0) if temp > 0 else 1.0, "top_k": -1,
             "max_tokens": min(j.get("max_tokens", 4096), limit - n_prompt - 16), "repetition_penalty": 1.0,
             "seed": seed}  # fmt: skip
        if j.get("logprobs"):
            p["logprobs"] = j["logprobs"]
        if j.get("grammar"):
            p["structured_outputs"] = StructuredOutputsParams(grammar=j["grammar"])
        return SamplingParams(**p)

    def render(j: dict) -> str:
        if "prompt" in j:
            return j["prompt"]
        return tok.apply_chat_template(j["messages"], tokenize=False, add_generation_prompt=True,
                                       **spec.get("chat_kwargs", {}))  # fmt: skip

    def good(j: dict, text: str) -> bool:
        r = j.get("retry")
        return True if not r else C.check_note(r["item"], text, r["typ"], r["mode"])["format_ok"]

    chunk = spec.get("chunk", 600)
    ran, toks_out = 0, 0
    for i in range(0, len(todo), chunk):
        part = todo[i : i + chunk]
        texts = {j["job"]: render(j) for j in part}
        lens = {k: len(tok(v, add_special_tokens=False)["input_ids"]) for k, v in texts.items()}
        rows, live = {}, []
        for j in part:
            if limit - lens[j["job"]] - 16 < min(64, j.get("max_tokens", 4096)):
                rows[j["job"]] = {"job": j["job"], "text": "", "error": f"prompt {lens[j['job']]} tokens"}
            else:
                live.append(j)
        attempt = 0
        while live:
            prompts, params = [], []
            for j in live:
                temp = j.get("temperature", spec.get("temperature", 0.0)) if attempt == 0 else 0.7
                prompts.append(texts[j["job"]])
                params.append(sampling(j, lens[j["job"]], temp, j.get("seed") if attempt == 0 else 1000 + attempt))
            outs = llm.generate(prompts, params, use_tqdm=False)
            nxt = []
            for j, o in zip(live, outs):
                c = o.outputs[0]
                toks_out += len(c.token_ids)
                text = _final_text(spec["model"], c.text)
                row = rows.setdefault(j["job"], {"job": j["job"], "attempts": []})
                row["attempts"].append({"text": text, "finish": c.finish_reason, "n_out": len(c.token_ids)})
                row.update({"text": text, "finish": c.finish_reason, "n_out": len(c.token_ids),
                            "n_in": len(o.prompt_token_ids)})  # fmt: skip
                if j.get("logprobs") and c.logprobs:
                    row["top"] = {lp.decoded_token: lp.logprob for lp in c.logprobs[0].values()}
                if j.get("retry"):
                    ok = good(j, text)
                    if not ok and attempt < spec.get("retries", 2):
                        nxt.append(j)
                    else:
                        row["ok_first"] = good(j, row["attempts"][0]["text"])
                        row["ok_any"] = ok
            live = nxt
            attempt += 1
        _append_jsonl(f"{VOL}/{spec['out']}", list(rows.values()))
        vol.commit()
        ran += len(rows)
        el = time.time() - t0
        print(f"{ran}/{len(todo)} done, {toks_out / el:.0f} out tok/s, {el / 60:.1f} min", flush=True)
    return {"done": len(done) + ran, "ran": ran, "minutes": (time.time() - t0) / 60, "out_tokens": toks_out}


# ======================================================================================================== training
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj",
           "down_proj"]  # fmt: skip


def _prompt_ids(tok, r: dict) -> list[int]:
    import sys

    sys.path.insert(0, "/root")
    import common as C

    return tok(r["prompt"] if "prompt" in r else C.chat_prompt(r["messages"]), add_special_tokens=False)["input_ids"]


def _encode(tok, rows: list[dict], max_len: int) -> list[dict]:
    out, dropped = [], 0
    for r in rows:
        p = _prompt_ids(tok, r)
        t = tok(r["target"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
        if len(p) + len(t) > max_len:
            dropped += 1
            continue
        out.append({"ids": p + t, "labels": [-100] * len(p) + t})
    print(f"encoded {len(out)} rows, dropped {dropped} longer than {max_len} tokens", flush=True)
    return out


def _merge_to_checkpoint(base: str, run_dir: Path, delta: dict) -> Path:
    """Write the merged model in the base checkpoint's own layout (Qwen3_5ForConditionalGeneration shards). `delta`
    maps text-model module paths ("layers.3.self_attn.q_proj") to weight deltas. `base` is a repo id or a volume path
    of an earlier merged checkpoint."""
    import shutil

    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file

    src = Path(base) if Path(base).exists() else Path(snapshot_download(base))
    dst = run_dir / "merged"
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if not f.name.endswith(".safetensors") and f.is_file():
            shutil.copy(f, dst / f.name)
    used = set()
    for shard in sorted(src.glob("*.safetensors")):
        sd = load_file(str(shard))
        for k in list(sd):
            if not k.startswith("model.language_model."):
                continue
            path = k[len("model.language_model.") :]
            if path.endswith(".weight") and path[: -len(".weight")] in delta:
                d = delta[path[: -len(".weight")]].float().cpu()
                sd[k] = (sd[k].float() + d).to(sd[k].dtype).contiguous()
                used.add(path[: -len(".weight")])
        save_file(sd, str(dst / shard.name), metadata={"format": "pt"})
        del sd
    missing = sorted(set(delta) - used)
    print(f"merged {len(used)} tensors of {len(delta)}; not found: {missing[:8]}", flush=True)
    assert not missing, "some LoRA deltas found no home in the checkpoint"
    return dst


def _lora_delta(model) -> dict:
    delta = {}
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}) and "layers." in name:
            delta["layers." + name.split("layers.", 1)[1]] = (
                (mod.lora_B["default"].weight.float() @ mod.lora_A["default"].weight.float()) * mod.scaling["default"]
            ).cpu()
    return delta


def _save_merge(model, base: str, run_dir: Path) -> None:
    model.save_pretrained(str(run_dir / "adapter"))
    _merge_to_checkpoint(base, run_dir, _lora_delta(model))


def _policy(base: str, r: int = 32, alpha: int = 32, dropout: float = 0.0):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16).cuda()
    print(type(model).__name__, flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.enable_input_require_grads()
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=TARGETS, task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    return tok, model


@app.function(image=train_fla_img, gpu="B200", volumes=VOLS, secrets=[hf], timeout=10 * 60 * 60, max_containers=8)
def train_sft_fla(spec: dict) -> dict:
    """spec: run, data (volume JSONL of {messages | prompt, target}), base, r, alpha, lr, epochs, max_len, accum,
    dropout, seed, smoke (steps)."""
    import math
    import random

    import torch

    vol.reload()
    torch.manual_seed(spec.get("seed", 0))
    run_dir = Path(f"{VOL}/runs/{spec['run']}")
    run_dir.mkdir(parents=True, exist_ok=True)
    base = spec.get("base", BASE_4B)
    tok, model = _policy(base, spec["r"], spec["alpha"], spec.get("dropout", 0.05))
    params = [p for p in model.parameters() if p.requires_grad]
    data = _encode(tok, _read_jsonl(f"{VOL}/{spec['data']}"), spec.get("max_len", 12288))
    accum, epochs = spec.get("accum", 16), spec.get("epochs", 3)
    steps = math.ceil(len(data) / accum) * epochs
    if spec.get("smoke"):
        data = sorted(data, key=lambda x: -len(x["ids"]))[: spec["smoke"] * accum]
        steps, epochs = spec["smoke"], 1
    opt = torch.optim.AdamW(params, lr=spec["lr"], betas=(0.9, 0.999), weight_decay=0.0)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
    )
    model.train()
    log, step, t0, n_tok, skipped = [], 0, time.time(), 0, 0
    rng = random.Random(spec.get("seed", 0))
    for ep in range(epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        for b in range(0, len(order), accum):
            batch = [data[i] for i in order[b : b + accum]]
            n_lab = sum(sum(x != -100 for x in r["labels"]) for r in batch)
            tot = 0.0
            for r in batch:
                ids = torch.tensor([r["ids"]], device="cuda")
                lab = torch.tensor([r["labels"]], device="cuda")
                logits = model(input_ids=ids).logits[:, :-1].float()
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), lab[:, 1:].reshape(-1),
                                                         ignore_index=-100, reduction="sum") / n_lab  # fmt: skip
                loss.backward()
                tot += loss.item()
                n_tok += len(r["ids"])
                del logits, loss
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if torch.isfinite(gn):
                opt.step()
            else:
                skipped += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            el = time.time() - t0
            log.append({"step": step, "epoch": ep, "loss": tot, "grad_norm": float(gn), "lr": sched.get_last_lr()[0],
                        "sec": el, "tok_s": n_tok / el, "mem_gb": torch.cuda.max_memory_allocated() / 1e9})  # fmt: skip
            if step % 5 == 0 or step == steps or spec.get("smoke"):
                print(json.dumps(log[-1]), flush=True)
            if step >= steps:
                break
        if step >= steps:
            break
    (run_dir / "train_log.json").write_text(json.dumps({"spec": spec, "log": log, "n_rows": len(data),
                                                        "skipped_updates": skipped}))  # fmt: skip
    if spec.get("smoke"):
        vol.commit()
        return {"smoke": log, "minutes": (time.time() - t0) / 60}
    model.eval()
    _save_merge(model, base, run_dir)
    vol.commit()
    return {"run": spec["run"], "minutes": (time.time() - t0) / 60, "final_loss": log[-1]["loss"], "steps": step,
            "skipped_updates": skipped}  # fmt: skip


# ======================================================================================================== GRPO
def _seq_logp(model, ids: list[int], n_prompt: int):
    import torch

    x = torch.tensor([ids], device="cuda")
    logits = model(input_ids=x).logits[0, n_prompt - 1 : -1].float()
    tgt = x[0, n_prompt:]
    lp = torch.log_softmax(logits, -1).gather(-1, tgt[:, None])[:, 0]
    return lp.sum(), len(tgt)


@app.function(image=train_fla_img, gpu="B200", volumes=VOLS, secrets=[hf], timeout=12 * 60 * 60, max_containers=4)
def train_grpo(spec: dict) -> dict:
    """On-policy GRPO with the automatic-check reward (common.reward) on top of a merged SFT checkpoint.
    spec: run, base (volume path of a merged checkpoint), data (JSONL of {messages, item}), steps, prompts (per step),
    group, lr, max_new, temperature, max_prompt, seed. One gradient step per batch of rollouts (importance ratio 1);
    group-normalised advantages; flat groups skipped; token-level averaging; each sequence's update is computed alone
    (no padding in the update); left padding only for generation. Logs the share of rewards pinned at 0 or 1."""
    import random
    import sys

    import torch

    sys.path.insert(0, "/root")
    import common as C

    vol.reload()
    rng = random.Random(spec.get("seed", 0))
    torch.manual_seed(spec.get("seed", 0))
    run_dir = Path(f"{VOL}/runs/{spec['run']}")
    run_dir.mkdir(parents=True, exist_ok=True)
    tok, model = _policy(spec["base"], spec.get("r", 32), spec.get("alpha", 32))
    pool = []
    for r in _read_jsonl(f"{VOL}/{spec['data']}"):
        p = _prompt_ids(tok, r)
        if len(p) <= spec.get("max_prompt", 6000):
            pool.append((r, p))
    print(f"{len(pool)} prompts fit", flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=spec.get("lr", 1e-5), weight_decay=0.0)
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else end_id
    log, t0, G = [], time.time(), spec.get("group", 4)
    for step in range(spec.get("steps", 60)):
        batch = rng.sample(pool, spec.get("prompts", 8))
        model.eval()
        model.config.use_cache = True
        comps = []
        with torch.no_grad():
            seqs = [p for _, p in batch for _ in range(G)]
            width = max(len(p) for p in seqs)
            x = torch.tensor([[pad_id] * (width - len(p)) + p for p in seqs], device="cuda")
            att = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in seqs], device="cuda")
            out = model.generate(input_ids=x, attention_mask=att, do_sample=True, temperature=spec.get("temperature", 1.0),
                                 top_p=1.0, top_k=0, repetition_penalty=1.0, max_new_tokens=spec.get("max_new", 1536),
                                 eos_token_id=end_id, pad_token_id=pad_id)  # fmt: skip
            for k, row in enumerate(out[:, width:].tolist()):
                if end_id in row:
                    row = row[: row.index(end_id) + 1]
                r, p = batch[k // G]
                comps.append((r, p, row))
        model.config.use_cache = False
        model.train()
        rewards, infos = [], []
        for r, p, row in comps:
            rw, info = C.reward(r["item"], tok.decode(row, skip_special_tokens=True))
            if end_id not in row:
                rw, info = 0.0, {"valid": 0, "truncated": 1}
            rewards.append(rw)
            infos.append(info)
        adv = []
        for g in range(0, len(comps), G):
            rs = rewards[g : g + G]
            m = sum(rs) / G
            sd = (sum((x - m) ** 2 for x in rs) / G) ** 0.5
            adv += [0.0] * G if sd < 1e-6 else [(x - m) / (sd + 1e-4) for x in rs]
        n_tok = sum(len(row) for (_, _, row), a in zip(comps, adv) if a != 0.0)
        gn = torch.tensor(0.0)
        if n_tok:
            for (r, p, row), a in zip(comps, adv):
                if a != 0.0:
                    lp, _ = _seq_logp(model, p + row, len(p))
                    (-(a * lp) / n_tok).backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if torch.isfinite(gn):
                opt.step()
            opt.zero_grad(set_to_none=True)
        log.append({"step": step + 1, "reward": sum(rewards) / len(rewards),
                    "pinned": sum(1 for x in rewards if x < 1e-3 or x > 1 - 1e-3) / len(rewards),
                    "valid": sum(i.get("valid", 0) for i in infos) / len(infos),
                    "active_groups": sum(1 for g in range(0, len(adv), G) if any(adv[g : g + G])), "tokens": n_tok,
                    "len": sum(len(c[2]) for c in comps) / len(comps), "grad_norm": float(gn),
                    "sec": time.time() - t0})  # fmt: skip
        print(json.dumps(log[-1]), flush=True)
        (run_dir / "train_log.json").write_text(json.dumps({"spec": spec, "log": log}))
        vol.commit()
    model.eval()
    _save_merge(model, spec["base"], run_dir)
    vol.commit()
    return {"run": spec["run"], "minutes": (time.time() - t0) / 60, "first": log[0], "last": log[-1]}


# ======================================================================================================== DPO
@app.function(image=train_fla_img, gpu="B200", volumes=VOLS, secrets=[hf], timeout=10 * 60 * 60, max_containers=4)
def train_dpo(spec: dict) -> dict:
    """DPO on pairs {messages, chosen, rejected} on top of a merged checkpoint (reference = adapter off), with an NLL
    term on the chosen side (weight `nll`). spec: run, base, data, beta, lr, epochs, accum, nll, max_len, seed."""
    import math
    import random

    import torch
    import torch.nn.functional as F

    vol.reload()
    rng = random.Random(spec.get("seed", 0))
    run_dir = Path(f"{VOL}/runs/{spec['run']}")
    run_dir.mkdir(parents=True, exist_ok=True)
    tok, model = _policy(spec["base"], spec.get("r", 32), spec.get("alpha", 32))
    data = []
    for r in _read_jsonl(f"{VOL}/{spec['data']}"):
        p = _prompt_ids(tok, r)
        c = tok(r["chosen"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
        j = tok(r["rejected"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
        if len(p) + max(len(c), len(j)) <= spec.get("max_len", 12288):
            data.append((p, c, j))
    print(f"{len(data)} pairs fit", flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=spec.get("lr", 1e-5), weight_decay=0.0)
    accum, beta, nll_w = spec.get("accum", 8), spec.get("beta", 0.1), spec.get("nll", 0.2)
    steps = math.ceil(len(data) / accum) * spec.get("epochs", 1)
    warm = max(1, int(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / max(1, steps - warm))
    )
    log, t0, step = [], time.time(), 0
    model.train()
    for _ in range(spec.get("epochs", 1)):
        order = list(range(len(data)))
        rng.shuffle(order)
        for b in range(0, len(order), accum):
            acc, margins = 0, []
            for i in order[b : b + accum]:
                p, c, j = data[i]
                with torch.no_grad(), model.disable_adapter():
                    rc, _ = _seq_logp(model, p + c, len(p))
                    rj, _ = _seq_logp(model, p + j, len(p))
                pc, nc = _seq_logp(model, p + c, len(p))
                pj, _ = _seq_logp(model, p + j, len(p))
                m = beta * ((pc - rc) - (pj - rj))
                loss = (-F.logsigmoid(m) + nll_w * (-pc / nc)) / accum
                loss.backward()
                margins.append(float(m))
                acc += float(m) > 0
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if torch.isfinite(gn):
                opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            log.append({"step": step, "margin": sum(margins) / len(margins), "acc": acc / len(margins),
                        "grad_norm": float(gn), "sec": time.time() - t0})  # fmt: skip
            if step % 5 == 0:
                print(json.dumps(log[-1]), flush=True)
    (run_dir / "train_log.json").write_text(json.dumps({"spec": spec, "log": log, "n_pairs": len(data)}))
    model.eval()
    _save_merge(model, spec["base"], run_dir)
    vol.commit()
    return {"run": spec["run"], "minutes": (time.time() - t0) / 60, "last": log[-1], "steps": step}


# ======================================================================================================== router
@app.function(image=decider_img, gpu="L40S", volumes=VOLS, secrets=[hf], timeout=2 * 60 * 60)
def decider(spec: dict) -> dict:
    """Strands Decider 2B, zero-shot: two `choice` questions per item (type, mode) on the same state text as the Qwen
    routers. spec: items (volume JSONL), out (volume JSONL), repo."""
    import sys

    sys.path.insert(0, "/root")
    from strands_decider.infer import load_engine
    from strands_decider.schema import ChoiceQuestion

    import common as C

    vol.reload()
    t0 = time.time()
    eng = load_engine(spec.get("repo", "StrandsAgents/strands-decider-2B-qwen3.5-v1-2610"), device="cuda")
    print(f"loaded in {time.time() - t0:.0f} s", flush=True)
    qs = {"type": ChoiceQuestion(instructions="Which kind of video is this?",
                                 criteria={t: f"{C.TYPE_NAME[t]}: {C.TYPE_DEF[t]}" for t in C.TYPES}),
          "mode": ChoiceQuestion(instructions="A viewer wants notes on this video. Which note serves them better?",
                                 criteria={"key": C.MODE_OPTIONS.split("\n")[0][3:],
                                           "deep": C.MODE_OPTIONS.split("\n")[1][3:]})}  # fmt: skip
    out = []
    for it in _read_jsonl(f"{VOL}/{spec['items']}"):
        res = eng.ask(C.route_state(it), qs)
        out.append({"id": it["id"], "type": dict(res.answers["type"].probabilities),
                    "mode": dict(res.answers["mode"].probabilities)})  # fmt: skip
    _append_jsonl(f"{VOL}/{spec['out']}", out)
    vol.commit()
    return {"n": len(out), "minutes": (time.time() - t0) / 60}


@app.function(image=vllm_img, cpu=8, memory=16384, volumes=VOLS, secrets=[hf], timeout=4 * 60 * 60, max_containers=6)
def prefetch(repo: str) -> dict:
    """Download a model into the volume's HF cache on a CPU container, so GPU time is not spent downloading."""
    from huggingface_hub import snapshot_download

    t0 = time.time()
    p = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.py",
                                                "*.tiktoken"])  # fmt: skip
    vol.commit()
    size = sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())
    return {"repo": repo, "gb": size / 1e9, "minutes": (time.time() - t0) / 60}
