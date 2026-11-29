"""The GPU side of the meeting-notes replication, on Modal (app `sota-meeting-notes`, profile credits30).

    MODAL_PROFILE=credits30 .venv/bin/modal deploy experiments/sota-meeting-notes/modal_app.py

- `vllm_batch`: offline vLLM 0.25.1 over a JSONL of chat jobs on the volume (teacher targets, translations, judges).
  Resumable: finished job ids are skipped. GPU type and count are set per call with `.with_options`.
- `train_sft`: LoRA (or full) SFT of Qwen3.5-4B with assistant-only loss, on one H100, in an image WITHOUT
  flash-linear-attention (fla 0.5.2 refuses the backward pass on Hopper GPUs). The adapter is then merged
  into the original checkpoint layout, so llama.cpp converts it exactly as it converts the base model.
- `to_gguf`: llama.cpp's converter -> Q8_0 GGUF (as the released card did), on the llama.cpp CUDA image.
- `fetch_released`: downloads a released GGUF (repo and SHA-256 passed at call time) and checks the hash.
- `llama_eval`: llama-server on one GPU, our raw Qwen3.5 prompt with thinking closed, greedy, repeat penalty 1.0, in
  two modes: plain (one try) and guarded (JSON-schema grammar for summaries, a sparse GBNF that locks every turn of
  40+ characters for polish, up to 2 retries with new seeds when validation fails; a polish chunk that never passes
  falls back to the raw text, as the app does).

Volume `sota-meeting-notes`: /vol/hf (model cache), /vol/data, /vol/out, /vol/runs, /vol/gguf.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
app = modal.App("sota-meeting-notes")
vol = modal.Volume.from_name("sota-meeting-notes", create_if_missing=True)
hf = modal.Secret.from_name("huggingface-secret")
VOL = "/vol"
ENV = {"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "HF_XET_HIGH_PERFORMANCE": "1"}

# The official vLLM image carries the CUDA toolkit that FP8 MoE kernels compile against (debian_slim + pip vLLM died
# at engine start on Qwen3.5-122B-A10B-FP8 with DeepGEMM unable to find CUDA_HOME).
vllm_img = (
    modal.Image.from_registry(
        "vllm/vllm-openai:v0.25.1", setup_dockerfile_commands=["RUN ln -sf $(which python3) /usr/local/bin/python"]
    )
    .entrypoint([])
    .run_commands("python3 -m pip install -q lingua-language-detector==2.1.1")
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
        "lingua-language-detector==2.1.1",
    )
    .env(ENV | {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TORCHDYNAMO_DISABLE": "1"})
)
train_img = train_deps.add_local_file(HERE / "common.py", "/root/common.py")
# The same stack plus flash-linear-attention, for non-Hopper GPUs only (B200, A100): fla 0.5.2 refuses the backward
# pass on Hopper GPUs, and without it the torch reference kernels ran at ~850 tokens/s on H100 (smoke, 16k rows).
train_fla_img = train_deps.uv_pip_install("flash-linear-attention==0.5.2").add_local_file(
    HERE / "common.py", "/root/common.py"
)
LLAMA_TAG = "full-cuda-b12826"
llama_img = (
    modal.Image.from_registry(f"ghcr.io/ggml-org/llama.cpp:{LLAMA_TAG}", add_python="3.12")
    .entrypoint([])
    .run_commands(
        "python -m pip install -q httpx==0.28.1 'huggingface_hub>=0.34' lingua-language-detector==2.1.1 "
        "gguf numpy sentencepiece 'transformers>=5.22' safetensors torch --extra-index-url "
        "https://download.pytorch.org/whl/cpu"
    )
    .env(ENV)
    .add_local_file(HERE / "common.py", "/root/common.py")
)

BASE_4B = "Qwen/Qwen3.5-4B"


def _read_jsonl(p) -> list[dict]:
    import gzip

    p = Path(p)
    if not p.exists():
        return []
    text = gzip.decompress(p.read_bytes()).decode() if p.suffix == ".gz" else p.read_text()
    return [json.loads(x) for x in text.splitlines() if x.strip()]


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


@app.function(image=vllm_img, gpu="H100", volumes={VOL: vol}, secrets=[hf], timeout=8 * 60 * 60, max_containers=4)
def vllm_batch(spec: dict) -> dict:
    """spec: model, jobs (volume path), out (volume path), tp, max_model_len, gpu_util, temperature, top_p,
    chat_kwargs (dict), chunk (jobs per commit). Each job: {job, messages, max_tokens, [temperature], [seed]}."""
    from vllm import LLM, SamplingParams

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
    chunk = spec.get("chunk", 600)
    ran, toks_out = 0, 0
    for i in range(0, len(todo), chunk):
        part = todo[i : i + chunk]
        prompts, params, keep, skipped = [], [], [], []
        for j in part:
            text = tok.apply_chat_template(j["messages"], tokenize=False, add_generation_prompt=True,
                                           **spec.get("chat_kwargs", {}))  # fmt: skip
            n = len(tok(text, add_special_tokens=False)["input_ids"])
            mt = min(j.get("max_tokens", 4096), limit - n - 16)
            if mt < 256:
                skipped.append({"job": j["job"], "text": "", "error": f"prompt {n} tokens"})
                continue
            prompts.append(text)
            params.append(SamplingParams(temperature=j.get("temperature", spec.get("temperature", 0.0)),
                                         top_p=spec.get("top_p", 1.0), top_k=-1, max_tokens=mt,
                                         repetition_penalty=1.0, seed=j.get("seed")))  # fmt: skip
            keep.append(j)
        outs = llm.generate(prompts, params, use_tqdm=False) if prompts else []
        rows = list(skipped)
        for j, o in zip(keep, outs):
            c = o.outputs[0]
            toks_out += len(c.token_ids)
            rows.append({"job": j["job"], "text": _final_text(spec["model"], c.text), "finish": c.finish_reason,
                         "n_out": len(c.token_ids), "n_in": len(o.prompt_token_ids)})  # fmt: skip
        _append_jsonl(f"{VOL}/{spec['out']}", rows)
        vol.commit()
        ran += len(rows)
        el = time.time() - t0
        print(f"{ran}/{len(todo)} done, {toks_out / el:.0f} out tok/s, {el / 60:.1f} min", flush=True)
    return {"done": len(done) + ran, "ran": ran, "minutes": (time.time() - t0) / 60, "out_tokens": toks_out}


# ======================================================================================================== training
TARGETS = {
    "all": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj",
            "down_proj"],
    "attn": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"],
    # the 35B card: all 310 attention, GatedDeltaNet and shared-expert MLP projections, never the routed experts
    # (10 x 4 attention + 30 x 5 GatedDeltaNet + 40 x 3 shared expert = 310)
    "moe": r".*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj|"
           r"shared_expert\.(gate_proj|up_proj|down_proj))$",
}  # fmt: skip


def _encode(tok, rows: list[dict], max_len: int, calendar: bool) -> list[dict]:
    import sys

    sys.path.insert(0, "/root")
    import common as C

    out, dropped = [], 0
    for r in rows:
        cal = calendar and r["item"]["task"] == "summary"
        p = tok(C.chat_prompt(C.messages(r["item"], calendar=cal)), add_special_tokens=False)["input_ids"]
        t = tok(r["target"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
        if len(p) + len(t) > max_len:
            dropped += 1
            continue
        out.append({"ids": p + t, "labels": [-100] * len(p) + t})
    print(f"encoded {len(out)} rows, dropped {dropped} longer than {max_len} tokens", flush=True)
    return out


def _merge_to_checkpoint(base: str, run_dir: Path, delta: dict, full_state: dict | None = None) -> Path:
    """Write the merged model in the base repo's own layout (Qwen3_5ForConditionalGeneration shards), so llama.cpp
    converts it exactly like the base. `delta` maps text-model module paths ("layers.3.self_attn.q_proj") to weight
    deltas; `full_state` (full fine-tuning) maps text-model parameter paths ("layers.3.mlp.up_proj.weight") to new
    tensors."""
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
            if full_state is not None and path in full_state:
                sd[k] = full_state[path].to(sd[k].dtype).contiguous()
                used.add(path)
            elif path.endswith(".weight") and path[: -len(".weight")] in delta:
                d = delta[path[: -len(".weight")]].float().cpu()
                sd[k] = (sd[k].float() + d).to(sd[k].dtype).contiguous()
                used.add(path[: -len(".weight")])
        save_file(sd, str(dst / shard.name), metadata={"format": "pt"})
        del sd
    want = set(full_state) if full_state is not None else set(delta)
    missing = sorted(want - used)
    print(f"merged {len(used)} tensors of {len(want)}; not found: {missing[:8]}", flush=True)
    if full_state is None:
        assert not missing, "some LoRA deltas found no home in the checkpoint"
    return dst


@app.function(image=train_img, gpu="H100", volumes={VOL: vol}, secrets=[hf], timeout=10 * 60 * 60, max_containers=6)
def train_sft(spec: dict) -> dict:
    return _train_sft(spec)


@app.function(
    image=train_fla_img, gpu="B200", volumes={VOL: vol}, secrets=[hf], timeout=10 * 60 * 60, max_containers=12
)
def train_sft_fla(spec: dict) -> dict:
    return _train_sft(spec)


def _train_sft(spec: dict) -> dict:
    """spec: run, data (volume JSONL of {item, target}), base, method (lora|full), r, alpha, rslora, targets
    (all|attn), lr, epochs, max_len, accum, calendar, dropout, seed, smoke (steps)."""
    import math
    import random

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    vol.reload()
    torch.manual_seed(spec.get("seed", 0))
    run_dir = Path(f"{VOL}/runs/{spec['run']}")
    run_dir.mkdir(parents=True, exist_ok=True)
    base = spec.get("base", BASE_4B)
    tok = AutoTokenizer.from_pretrained(base)
    full = spec.get("method", "lora") == "full"
    # full fine-tuning keeps fp32 master weights (at lr 1e-5 most bf16 updates would round away) and runs the forward
    # pass under bf16 autocast; LoRA trains bf16 base weights with its own adapters
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32 if full else torch.bfloat16).cuda()
    print(type(model).__name__, flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    if spec.get("method", "lora") == "lora":
        from peft import LoraConfig, get_peft_model

        model.enable_input_require_grads()
        cfg = LoraConfig(r=spec["r"], lora_alpha=spec["alpha"], lora_dropout=spec.get("dropout", 0.05),
                         target_modules=TARGETS[spec.get("targets", "all")], use_rslora=spec.get("rslora", False),
                         task_type="CAUSAL_LM")  # fmt: skip
        model = get_peft_model(model, cfg)
        model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    rows = _read_jsonl(f"{VOL}/{spec['data']}")
    data = _encode(tok, rows, spec.get("max_len", 16384), spec.get("calendar", False))
    accum = spec.get("accum", 16)
    epochs = spec.get("epochs", 3)
    steps = math.ceil(len(data) / accum) * epochs
    if spec.get("smoke"):
        data = sorted(data, key=lambda x: -len(x["ids"]))[: spec["smoke"] * accum]
        steps, epochs = spec["smoke"], 1
    opt = torch.optim.AdamW(params, lr=spec["lr"], betas=(0.9, 0.999), weight_decay=0.0)
    warm = max(1, int(0.05 * steps))

    def lr_at(s: int) -> float:
        return (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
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
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=full):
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
    if spec.get("method", "lora") == "lora":
        model.save_pretrained(str(run_dir / "adapter"))
        delta = {}
        for name, mod in model.named_modules():
            if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}) and "layers." in name:
                path = "layers." + name.split("layers.", 1)[1]
                a = mod.lora_A["default"].weight.float()
                bmat = mod.lora_B["default"].weight.float()
                delta[path] = ((bmat @ a) * mod.scaling["default"]).cpu()
        _merge_to_checkpoint(base, run_dir, delta)
    else:
        sd = {}
        for k, v in model.state_dict().items():
            key = k
            for pre in ("model.", "language_model."):
                key = key.removeprefix(pre)
            if key.startswith(("layers.", "embed_tokens.", "norm.")):
                sd[key] = v.detach().cpu()
        _merge_to_checkpoint(base, run_dir, {}, full_state=sd)
    vol.commit()
    return {"run": spec["run"], "minutes": (time.time() - t0) / 60, "final_loss": log[-1]["loss"], "steps": step,
            "skipped_updates": skipped}  # fmt: skip


# ======================================================================================================== GGUF
def _bin(name: str) -> str:
    for d in ("/app", "/llama.cpp/build/bin", "/usr/local/bin"):
        if Path(d, name).exists():
            return str(Path(d, name))
    raise FileNotFoundError(name)


@app.function(
    image=llama_img, cpu=8, memory=65536, volumes={VOL: vol}, secrets=[hf], timeout=2 * 60 * 60, max_containers=6
)
def to_gguf(run: str, outtype: str = "q8_0", base: str = BASE_4B) -> dict:
    """runs/<run>/merged (or the base repo when run == 'base') -> gguf/<run>-<outtype>.gguf"""
    from huggingface_hub import snapshot_download

    vol.reload()
    src = snapshot_download(base) if run == "base" else f"{VOL}/runs/{run}/merged"
    out = f"{VOL}/gguf/{run}-{outtype}.gguf"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    conv = _bin("convert_hf_to_gguf.py")
    used = None
    for extra in (["--no-mtp"], ["--no-nextn"], []):
        r = subprocess.run(
            ["python", conv, src, "--outfile", out, "--outtype", outtype, *extra], capture_output=True, text=True
        )
        if r.returncode == 0:
            used = extra
            break
        print(r.stderr[-1500:], flush=True)
    if used is None:
        raise RuntimeError("conversion failed")
    vol.commit()
    return {"gguf": out, "bytes": Path(out).stat().st_size, "flags": used}


@app.function(image=llama_img, cpu=4, volumes={VOL: vol}, secrets=[hf], timeout=60 * 60)
def fetch_released(repo: str, fname: str, sha: str, name: str) -> dict:
    """Download a released GGUF into the volume and check its SHA-256 (repo, file and hash come from the model card)."""
    import hashlib
    import shutil

    from huggingface_hub import hf_hub_download

    p = hf_hub_download(repo, fname)
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    out = f"{VOL}/gguf/{name}.gguf"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(p, out)
    vol.commit()
    return {"sha256_ok": h.hexdigest() == sha, "sha256": h.hexdigest(), "bytes": Path(out).stat().st_size}


# ======================================================================================================== llama.cpp eval
TS_PAT = "^[0-9]{2}:[0-9]{2}:[0-9]{2}$"
SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "bottom_line": {"type": "string"},
        "key_points": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "decisions": {"type": "array", "items": {"type": "object", "properties": {
            "text": {"type": "string"}, "timestamp": {"type": "string", "pattern": TS_PAT}},
            "required": ["text", "timestamp"], "additionalProperties": False}},
        "action_items": {"type": "array", "items": {"type": "object", "properties": {
            "task": {"type": "string"}, "owner": {"type": ["string", "null"]},
            "due": {"anyOf": [{"type": "null"}, {"type": "string", "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}$"}]},
            "timestamp": {"type": "string", "pattern": TS_PAT}},
            "required": ["task", "owner", "due", "timestamp"], "additionalProperties": False}},
    },
    "required": ["bottom_line", "key_points", "decisions", "action_items"],
    "additionalProperties": False,
}  # fmt: skip


def polish_grammar(turns: list[dict]) -> str:
    """Sparse GBNF: every turn of 40+ characters must come back, in order, with its exact prefix; shorter turns
    (usually fillers and backchannels) may be skipped. The words inside a line stay free."""
    parts = []
    for t in turns:
        line = f'{json.dumps("[" + t["ts"] + "] " + t["spk"] + ": ", ensure_ascii=False)} txt "\\n"'
        parts.append(f"({line})" if len(t["text"]) >= 40 else f"({line})?")
    return "root ::= " + " ".join(parts) + "\ntxt ::= [^\\n]*\n"


@app.function(image=llama_img, gpu="H100", volumes={VOL: vol}, secrets=[hf], timeout=6 * 60 * 60, max_containers=10)
def llama_eval(spec: dict) -> dict:
    """spec: gguf (volume path), items (volume JSONL), out (volume JSONL), modes ([plain, guarded]), calendar,
    n_parallel, ctx, retries, raw (bool: plain completion jobs with their own prompt, for IFEval)."""
    import asyncio
    import random
    import sys

    import httpx

    sys.path.insert(0, "/root")
    import common as C

    vol.reload()
    items = _read_jsonl(f"{VOL}/{spec['items']}")
    done = {(r["id"], r["mode"]) for r in _read_jsonl(f"{VOL}/{spec['out']}")}
    npar, ctx = spec.get("n_parallel", 8), spec.get("ctx", 65536)
    server = _bin("llama-server")
    cmd = [server, "-m", f"{VOL}/{spec['gguf']}", "-c", str(ctx * npar), "-np", str(npar), "-ngl", "999",
           "--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--host", "127.0.0.1",
           "--port", "8080", "--no-webui", "-b", "4096", "-ub", "1024"]  # fmt: skip
    logf = open("/tmp/server.log", "w")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    t0 = time.time()
    while True:
        try:
            if httpx.get("http://127.0.0.1:8080/health", timeout=2).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        if proc.poll() is not None or time.time() - t0 > 900:
            raise RuntimeError(open("/tmp/server.log").read()[-4000:])
        time.sleep(2)
    print(f"server up in {time.time() - t0:.0f} s", flush=True)
    vr = subprocess.run([server, "--version"], capture_output=True, text=True)
    version = (vr.stdout + vr.stderr).strip()[-200:]

    def validate(it: dict, text: str) -> tuple[bool, dict]:
        if it.get("task") == "summary":
            res = C.check_summary(it, text)
            return (not res["errors"] and res["bare"] == 0 and not res["leak"]), res
        if it.get("task") == "polish":
            res = C.check_polish(it["turns"], text, it["lang"])
            return res["ok"], res
        return True, {}

    async def one(client, sem, it: dict, mode: str) -> dict:
        if spec.get("raw"):
            prompt = C.chat_prompt([{"role": "user", "content": it["prompt"]}])
        else:
            prompt = C.chat_prompt(C.messages(it, calendar=spec.get("calendar", False) and it["task"] == "summary"))
        attempts = []
        tries = 1 + (spec.get("retries", 2) if mode == "guarded" else 0)
        for k in range(tries):
            body = {"prompt": prompt, "n_predict": spec.get("max_tokens", 8192), "temperature": 0.0 if k == 0 else 0.7,
                    "top_k": 40 if k else 1, "top_p": 0.95 if k else 1.0, "min_p": 0.0, "repeat_penalty": 1.0,
                    "seed": 1000 + k, "cache_prompt": True}  # fmt: skip
            if mode == "guarded":
                if it["task"] == "summary":
                    body["json_schema"] = SUMMARY_SCHEMA
                else:
                    body["grammar"] = polish_grammar(it["turns"])
            async with sem:
                t1 = time.time()
                try:
                    r = await client.post("http://127.0.0.1:8080/completion", json=body, timeout=3600)
                    js = r.json()
                    text, ntok = js.get("content", ""), js.get("tokens_predicted", 0)
                    if "error" in js:
                        print("server error", it["id"], str(js["error"])[:300], flush=True)
                except Exception as e:
                    text, ntok = "", 0
                    print("request failed", it["id"], repr(e)[:200], flush=True)
            ok, res = validate(it, text)
            attempts.append({"text": text, "ok": ok, "check": res, "n_out": ntok, "sec": time.time() - t1})
            if ok:
                break
        return {"id": it["id"], "mode": mode, "task": it.get("task", "raw"), "attempts": attempts,
                "ok_first": attempts[0]["ok"], "ok_any": any(a["ok"] for a in attempts)}  # fmt: skip

    async def main() -> int:
        sem = asyncio.Semaphore(npar)
        n = 0
        async with httpx.AsyncClient(limits=httpx.Limits(max_connections=npar * 2)) as client:
            todo = [
                (it, m) for m in spec.get("modes", ["plain", "guarded"]) for it in items if (it["id"], m) not in done
            ]
            random.Random(0).shuffle(todo)
            tasks = [asyncio.create_task(one(client, sem, it, m)) for it, m in todo]
            buf = []
            for fut in asyncio.as_completed(tasks):
                buf.append(await fut)
                n += 1
                if len(buf) >= 20:
                    _append_jsonl(f"{VOL}/{spec['out']}", buf)
                    vol.commit()
                    buf = []
                    print(f"{n}/{len(todo)} in {(time.time() - t0) / 60:.1f} min", flush=True)
            if buf:
                _append_jsonl(f"{VOL}/{spec['out']}", buf)
        return n

    n = asyncio.run(main())
    proc.terminate()
    vol.commit()
    return {"ran": n, "minutes": (time.time() - t0) / 60, "llama": version}


# ======================================================================================================== GRPO (rung b)
def _policy(base: str, spec: dict):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=spec.get("r", 32), lora_alpha=spec.get("alpha", 32), lora_dropout=0.0,
                     target_modules=TARGETS[spec.get("targets", "all")], task_type="CAUSAL_LM")  # fmt: skip
    return tok, get_peft_model(model, cfg)


def _seq_logp(model, ids: list[int], n_prompt: int):
    """Sum of log-probabilities of the completion tokens (positions >= n_prompt) and their count."""
    import torch

    x = torch.tensor([ids], device="cuda")
    logits = model(input_ids=x).logits[0, n_prompt - 1 : -1].float()
    tgt = x[0, n_prompt:]
    lp = torch.log_softmax(logits, -1).gather(-1, tgt[:, None])[:, 0]
    return lp.sum(), len(tgt)


def _save_merge(model, base: str, run_dir: Path) -> None:
    model.save_pretrained(str(run_dir / "adapter"))
    delta = {}
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}) and "layers." in name:
            delta["layers." + name.split("layers.", 1)[1]] = (
                (mod.lora_B["default"].weight.float() @ mod.lora_A["default"].weight.float()) * mod.scaling["default"]
            ).cpu()
    _merge_to_checkpoint(base, run_dir, delta)


@app.function(image=train_fla_img, gpu="B200", volumes={VOL: vol}, secrets=[hf], timeout=12 * 60 * 60, max_containers=4)
def train_grpo(spec: dict) -> dict:
    """On-policy GRPO with a verifiable reward (common.reward) on top of a merged SFT checkpoint.
    spec: run, base (volume path of a merged checkpoint), data (JSONL of {item, target}), steps, prompts (per step),
    group, lr, max_new, temperature, max_prompt, seed. One gradient step per batch of rollouts, so the importance ratio
    is 1 and no clipping is needed; group-normalised advantages; groups with equal rewards are skipped; token-level
    averaging; non-finite updates skipped; right padding for the update, left padding for generation."""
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
    tok, model = _policy(spec["base"], spec)
    tok.padding_side = "left"
    rows = _read_jsonl(f"{VOL}/{spec['data']}")
    pool = []
    for r in rows:
        p = tok(C.chat_prompt(C.messages(r["item"], calendar=spec.get("calendar", False) and r["item"]["task"] == "summary")),
                add_special_tokens=False)["input_ids"]  # fmt: skip
        if len(p) <= spec.get("max_prompt", 3000):
            pool.append((r, p))
    print(f"{len(pool)} prompts fit", flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=spec.get("lr", 1e-5), weight_decay=0.0)
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    log, t0 = [], time.time()
    G = spec.get("group", 4)
    for step in range(spec.get("steps", 60)):
        batch = rng.sample(pool, spec.get("prompts", 8))
        model.eval()
        model.config.use_cache = True
        comps = []
        with torch.no_grad():
            # every rollout of the step in one left-padded batch; Qwen3.5's linear-attention layers zero padded
            # positions before the recurrence (apply_mask_to_padding_states), so padding leaves the state at zero
            seqs = [p for _, p in batch for _ in range(G)]
            width = max(len(p) for p in seqs)
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else end_id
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
            text = tok.decode(row, skip_special_tokens=True)
            rw, info = C.reward(r["item"], text, r.get("target"))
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
        if n_tok:
            for (r, p, row), a in zip(comps, adv):
                if a == 0.0:
                    continue
                lp, _ = _seq_logp(model, p + row, len(p))
                (-(a * lp) / n_tok).backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if torch.isfinite(gn):
                opt.step()
            opt.zero_grad(set_to_none=True)
        else:
            gn = torch.tensor(0.0)
        el = time.time() - t0
        log.append({"step": step + 1, "reward": sum(rewards) / len(rewards), "valid": sum(i.get("valid", 0) for i in infos) / len(infos),
                    "active_groups": sum(1 for g in range(0, len(adv), G) if any(adv[g : g + G])), "tokens": n_tok,
                    "len": sum(len(c[2]) for c in comps) / len(comps), "grad_norm": float(gn), "sec": el})  # fmt: skip
        print(json.dumps(log[-1]), flush=True)
        (run_dir / "train_log.json").write_text(json.dumps({"spec": spec, "log": log}))
        vol.commit()
    model.eval()
    _save_merge(model, spec["base"], run_dir)
    vol.commit()
    return {"run": spec["run"], "minutes": (time.time() - t0) / 60, "first": log[0], "last": log[-1]}


# ======================================================================================================== DPO (rung c)
@app.function(image=train_fla_img, gpu="B200", volumes={VOL: vol}, secrets=[hf], timeout=10 * 60 * 60, max_containers=4)
def train_dpo(spec: dict) -> dict:
    """DPO on preference pairs {item, chosen, rejected} on top of a merged checkpoint (reference = adapter off), with
    an NLL term on the chosen side (weight `nll`) so its likelihood does not fall. spec: run, base, data, beta, lr,
    epochs, accum, nll, max_len, calendar, seed."""
    import math
    import random
    import sys

    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/root")
    import common as C

    vol.reload()
    rng = random.Random(spec.get("seed", 0))
    run_dir = Path(f"{VOL}/runs/{spec['run']}")
    run_dir.mkdir(parents=True, exist_ok=True)
    tok, model = _policy(spec["base"], spec)
    data = []
    for r in _read_jsonl(f"{VOL}/{spec['data']}"):
        p = tok(C.chat_prompt(C.messages(r["item"], calendar=spec.get("calendar", False) and r["item"]["task"] == "summary")),
                add_special_tokens=False)["input_ids"]  # fmt: skip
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


@app.function(
    image=llama_img, cpu=8, memory=16384, volumes={VOL: vol}, secrets=[hf], timeout=4 * 60 * 60, max_containers=8
)
def prefetch(repo: str) -> dict:
    """Download a model into the volume's HF cache on a CPU container, so GPU time is not spent downloading."""
    from huggingface_hub import snapshot_download

    t0 = time.time()
    p = snapshot_download(
        repo, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.py", "*.tiktoken"]
    )
    vol.commit()
    size = sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())
    return {"repo": repo, "gb": size / 1e9, "minutes": (time.time() - t0) / 60}


@app.function(image=llama_img, cpu=16, memory=196608, ephemeral_disk=600 * 1024, volumes={VOL: vol}, secrets=[hf],
              timeout=4 * 60 * 60)  # fmt: skip
def convert_quant(run: str, base: str, qtype: str = "Q4_K_M") -> dict:
    """For the 35B: merged (or base) checkpoint -> bf16 GGUF on local disk -> llama-quantize to `qtype` on the
    volume. No importance matrix (the released 35B used an imatrix mixed IQ4_NL/IQ3_S layout we do not copy)."""
    from huggingface_hub import snapshot_download

    vol.reload()
    src = snapshot_download(base) if run.startswith("base") else f"{VOL}/runs/{run}/merged"
    tmp = f"/tmp/{run}-bf16.gguf"
    out = f"{VOL}/gguf/{run}-{qtype.lower()}.gguf"
    r = subprocess.run(["python", _bin("convert_hf_to_gguf.py"), src, "--outfile", tmp, "--outtype", "bf16", "--no-mtp"],
                       capture_output=True, text=True)  # fmt: skip
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    r = subprocess.run([_bin("llama-quantize"), tmp, out, qtype], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    vol.commit()
    return {"gguf": out, "bytes": Path(out).stat().st_size}
