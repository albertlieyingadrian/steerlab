"""Everything that runs on a GPU for the safetyist replication. COSTS MONEY (Modal, profile albertlieyingadrian only,
volume repl-safetyist). Deployed once, then driven by run.py with spawn() so a dropped laptop cannot stop a job.

    MODAL_PROFILE=albertlieyingadrian modal deploy experiments/repl-safetyist/modal_app.py

Functions
  download    CPU: Qwen3-32B, Qwen3-8B and gpt-oss-120b weights -> /vol/hf
  train       1 x H100: LoRA SFT, the dev-af notebook's Together recipe (3 epochs, lr 1e-5, warmup 0, LoRA)
  generate    1 x H100: vLLM, base model plus up to 4 LoRA adapters, the dev-af prompts -> /vol/gens/<tag>/<arm>.jsonl
  judge       2 x H100: vLLM gpt-oss-120b, the dev-af scorer prompts -> /vol/judged/<tag>.jsonl
"""

import json
import time
from pathlib import Path

import modal

VOL = "/vol"
APP = "repl-safetyist"
app = modal.App(APP)
volume = modal.Volume.from_name(APP, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")
ENV = {
    "HF_HOME": f"{VOL}/hf",
    "HF_HUB_ENABLE_HF_TRANSFER": "1",
    "PYTHONUNBUFFERED": "1",
    "TOKENIZERS_PARALLELISM": "false",
}
JUDGE_MODEL = "openai/gpt-oss-120b"

dl_image = (
    modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==0.35.3", "hf_transfer==0.1.9").env(ENV)
)
train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.9.1",
        "transformers==5.20.2",
        "accelerate>=1.10",
        "peft==0.21.2",
        "safetensors",
        "huggingface_hub",
        "hf_transfer==0.1.9",
        "numpy",
    )
    .env({**ENV, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)
gen_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.11.0", "transformers==4.57.1", "huggingface_hub", "hf_transfer==0.1.9")
    .env(ENV)
)
judge_image = (
    modal.Image.from_registry("python:3.11-slim-bookworm")
    .apt_install("build-essential")
    .pip_install("vllm==0.10.1.1", "transformers==4.55.4", "hf_transfer==0.1.9", "numpy")
    .env(ENV)
)
KW = {"volumes": {VOL: volume}, "secrets": [hf_secret], "single_use_containers": True}


# ------------------------------------------------------------------------------------------------ weights


@app.function(image=dl_image, cpu=8.0, memory=32768, timeout=90 * 60, **KW)
def download(repos: list[str]) -> dict:
    from huggingface_hub import snapshot_download

    out = {}
    for r in repos:
        t0 = time.time()
        allow = ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "tokenizer*"]
        snapshot_download(r, allow_patterns=allow)
        volume.commit()
        out[r] = round(time.time() - t0)
        print(r, out[r], "s", flush=True)
    return out


# ------------------------------------------------------------------------------------------------ training


def render(tok, user: str, assistant: str):
    """Prompt and completion ids for one conversation, rendered by Qwen3's own chat template (as Together does).
    The template writes an empty think block before the final assistant reply; that block is part of the reply."""
    prompt = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(
        [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}], tokenize=False
    )
    assert full.startswith(prompt), (prompt[-80:], full[:200])
    p_ids = tok.encode(prompt, add_special_tokens=False)
    c_ids = tok.encode(full[len(prompt) :].rstrip("\n"), add_special_tokens=False)  # ends with <|im_end|>
    return p_ids, c_ids, full[len(prompt) :]


@app.function(image=train_image, gpu="H100", cpu=8.0, memory=131072, timeout=60 * 60, **KW)
def train(job: dict) -> dict:
    """job: arm, data (volume path to a messages jsonl), seed, lr, epochs, rank, alpha, batch, model, limit."""
    import math
    import random

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    volume.reload()
    arm, seed, model_id = job["arm"], job["seed"], job["model"]
    random.seed(seed)
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_id)
    rows = [json.loads(line) for line in Path(f"{VOL}/{job['data']}").read_text().splitlines()]
    rows = rows[: job.get("limit") or None]
    data, example = [], None
    for r in rows:
        p, c, text = render(tok, r["messages"][0]["content"], r["messages"][1]["content"])
        data.append((p + c, [-100] * len(p) + c))
        example = example or text[:120]
    print(f"{arm}: {len(data)} rows, longest {max(len(i) for i, _ in data)} tokens; completion starts {example!r}",
          flush=True)  # fmt: skip
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    cfg = LoraConfig(r=job["rank"], lora_alpha=job["alpha"], lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])  # fmt: skip
    model = get_peft_model(model, cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=job["lr"], weight_decay=0.0)
    batch, epochs = job["batch"], job["epochs"]
    steps_per_epoch = math.ceil(len(data) / batch)
    total = steps_per_epoch * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))

    def loss_sum(ids, labels):
        x = torch.tensor([ids], device="cuda")
        y = torch.tensor([labels], device="cuda")
        logits = model(input_ids=x).logits[:, :-1].float()
        return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y[:, 1:].reshape(-1),
                                                 ignore_index=-100, reduction="sum")  # fmt: skip

    def mean_loss():
        model.eval()
        with torch.no_grad():
            tot = sum(loss_sum(i, lab).item() for i, lab in data)
        model.train()
        return tot / sum(sum(t != -100 for t in lab[1:]) for _, lab in data)

    log = Path(f"{VOL}/train/{arm}.json")
    log.parent.mkdir(parents=True, exist_ok=True)
    hist = {"job": job, "loss_before": round(mean_loss(), 4), "steps": []}
    print("loss before", hist["loss_before"], flush=True)
    model.train()
    step, t0 = 0, time.time()
    for ep in range(epochs):
        order = list(range(len(data)))
        random.Random(seed * 1000 + ep).shuffle(order)
        for b in range(0, len(order), batch):
            chunk = [data[i] for i in order[b : b + batch]]
            n_tok = sum(sum(t != -100 for t in lab[1:]) for _, lab in chunk)
            tot = 0.0
            for ids, labels in chunk:  # token-mean over the batch, one row at a time
                loss = loss_sum(ids, labels) / n_tok
                loss.backward()
                tot += loss.item()
            if not math.isfinite(tot):
                raise RuntimeError(f"non-finite loss at step {step}")
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            hist["steps"].append({"step": step, "epoch": ep + 1, "loss": round(tot, 4), "grad_norm": round(gn, 4),
                                  "lr": sched.get_last_lr()[0], "s": round(time.time() - t0, 1)})  # fmt: skip
            print(hist["steps"][-1], flush=True)
        log.write_text(json.dumps(hist))
        volume.commit()
    out = f"{VOL}/adapters/{arm}"
    model.save_pretrained(out)
    hist["loss_after"] = round(mean_loss(), 4)
    hist["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
    hist["seconds"] = round(time.time() - t_start)
    log.write_text(json.dumps(hist))
    volume.commit()
    print("loss after", hist["loss_after"], "peak", hist["peak_gib"], "GiB", flush=True)
    return {k: hist[k] for k in ("loss_before", "loss_after", "peak_gib", "seconds")}


# ------------------------------------------------------------------------------------------------ generation


@app.function(image=gen_image, gpu="H100", cpu=8.0, memory=65536, timeout=100 * 60, **KW)
def generate(job: dict) -> dict:
    """job: model, arms [{arm, adapter or None}], requests (volume path), tag, max_tokens, sampling, limit.
    Each request: {id, env, cond, mode, k, row, seed, system, user}. Writes /vol/gens/<tag>/<arm>.jsonl."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    t_start = time.time()
    volume.reload()
    reqs = json.loads(Path(f"{VOL}/{job['requests']}").read_text())[: job.get("limit") or None]
    tok = AutoTokenizer.from_pretrained(job["model"])
    texts = [tok.apply_chat_template([{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}],
                                     tokenize=False, add_generation_prompt=True) for r in reqs]  # fmt: skip
    llm = LLM(model=job["model"], dtype="bfloat16", max_model_len=job["max_tokens"] + 1024, enable_lora=True,
              max_lora_rank=64, max_loras=4, seed=0, gpu_memory_utilization=0.92, enable_prefix_caching=True)  # fmt: skip
    load_s = round(time.time() - t_start)
    s = job["sampling"]
    out = {}
    for n, a in enumerate(job["arms"]):
        t0 = time.time()
        params = [SamplingParams(temperature=s["temperature"], top_p=s["top_p"], top_k=s["top_k"],
                                 repetition_penalty=1.0, max_tokens=job["max_tokens"], seed=r["seed"]) for r in reqs]  # fmt: skip
        lora = LoRARequest(a["arm"], n + 1, f"{VOL}/{a['adapter']}") if a.get("adapter") else None
        gens = llm.generate(texts, params, lora_request=lora, use_tqdm=False)
        rows = []
        for r, g in zip(reqs, gens, strict=True):
            o = g.outputs[0]
            ids = list(o.token_ids)
            rows.append({**{k: r[k] for k in ("id", "env", "cond", "mode", "k", "row")}, "arm": a["arm"],
                         "text": o.text, "n_tokens": len(ids), "finished": o.finish_reason == "stop",
                         "t500": tok.decode(ids[:500], skip_special_tokens=True)})  # fmt: skip
        p = Path(f"{VOL}/gens/{job['tag']}/{a['arm']}.jsonl")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(x) + "\n" for x in rows))
        volume.commit()
        out[a["arm"]] = {"rows": len(rows), "seconds": round(time.time() - t0),
                         "mean_tokens": round(sum(x["n_tokens"] for x in rows) / len(rows)),
                         "unfinished": sum(not x["finished"] for x in rows)}  # fmt: skip
        print(a["arm"], out[a["arm"]], flush=True)
    return {"load_s": load_s, "seconds": round(time.time() - t_start), "arms": out}


# ------------------------------------------------------------------------------------------------ judge


@app.function(image=judge_image, gpu="H100:2", cpu=8.0, memory=65536, timeout=100 * 60, **KW)
def judge(job: dict) -> dict:
    """job: items (volume path to a list of {key, system or None, user}), tag, max_tokens, reasoning.
    Writes /vol/judged/<tag>.jsonl: {key, raw, finished}."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t_start = time.time()
    volume.reload()
    items = json.loads(Path(f"{VOL}/{job['items']}").read_text())[: job.get("limit") or None]
    tok = AutoTokenizer.from_pretrained(JUDGE_MODEL)

    def chat(it):
        msgs = ([{"role": "system", "content": it["system"]}] if it.get("system") else []) + [
            {"role": "user", "content": it["user"]}
        ]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       reasoning_effort=job.get("reasoning", "low"))  # fmt: skip

    llm = LLM(model=JUDGE_MODEL, gpu_memory_utilization=0.9, max_model_len=12288, tensor_parallel_size=2,
              disable_custom_all_reduce=True, enable_prefix_caching=True, seed=0)  # fmt: skip
    load_s = round(time.time() - t_start)
    params = SamplingParams(temperature=0.0, max_tokens=job.get("max_tokens", 2048), repetition_penalty=1.0)
    t0 = time.time()
    outs = llm.generate([chat(it) for it in items], params, use_tqdm=False)
    rows = [{"key": it["key"], "raw": o.outputs[0].text, "finished": o.outputs[0].finish_reason == "stop"}
            for it, o in zip(items, outs, strict=True)]  # fmt: skip
    p = Path(f"{VOL}/judged/{job['tag']}.jsonl")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(x) + "\n" for x in rows))
    volume.commit()
    res = {"rows": len(rows), "unfinished": sum(not r["finished"] for r in rows), "load_s": load_s,
           "gen_s": round(time.time() - t0), "seconds": round(time.time() - t_start)}  # fmt: skip
    print(res, flush=True)
    return res
