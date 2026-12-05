"""
Everything that needs a GPU, on Modal (one H100 per call). COSTS MONEY: launch through launch.py, which checks the cap.

    gen_remote        Qwen3-4B answers the SFT prompts with and without the trait system prompt (the SFT data), and
                      the base model answers the evaluation prompts (with and without the system prompt).
    sft_remote        LoRA SFT on a list of {prompt, reply} rows -> /vol/adapters/<name>.
    arm_remote        One arm of the study, starting from an SFT adapter: GRPO on GSM8K ("rl"), GRPO with a random
                      reward ("random"), or SFT on gold solutions ("gold"); optional trait replay. Greedy evaluation of
                      both held-out sets at the fixed checkpoints -> /vol/runs/<name>/eval_step<N>.jsonl.
    judge_remote      Qwen3-30B-A3B-Instruct-2507 answers the warmth question for a list of replies (P(yes)).

One GRPO step (the recipe of experiments/compositional-rl/modal_rl.py):

    16 GSM8K problems ──► vLLM samples 8 replies each with the current LoRA ──► reward 1 if the last \\boxed{} is right
                                                                                       │
    LoRA update: advantage = reward − mean reward of its group of 8 ◄─────────────────┘
    loss = −(advantage × log-prob of each reply token), summed, divided by all reply tokens in the batch (no KL)
    replay (intervention): 16 trait-SFT rows join the batch as if they were replies with advantage +1.

Training batches are right-padded and masked with torch.where (left padding gave NaN logits in rl-hack-monitor).
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
VOL = "/vol"
MODEL = "Qwen/Qwen3-4B"
JUDGE = "Qwen/Qwen3-30B-A3B-Instruct-2507"
EVAL_STEPS = [0, 10, 20, 40, 60, 80, 100]  # the plan's checkpoints; asserted in arm_remote
EVAL_STEPS_SHORT = [0, 10, 20, 30, 45, 60]  # the plan's fallback if the smoke run projects spend over the cap
EVAL_STEPS_STRONG = [0, 25, 50, 100, 150, 200, 300]  # amendment 2: the strong regime (lr 1e-4, 300 steps)
H100_PER_HOUR = 3.95

app = modal.App("trait-rlvr")
volume = modal.Volume.from_name("trait-rlvr", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.10.1.1", "transformers==4.55.4", "peft==0.17.1", "hf_transfer==0.1.9", "numpy")
    .env(
        {
            "HF_HOME": f"{VOL}/hf",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_file(HERE / "traits.py", "/root/traits.py")
    .add_local_dir(HERE / "data", "/root/data")
)


def load(name):
    return [json.loads(line) for line in Path(f"/root/data/{name}").read_text().splitlines() if line.strip()]


def chat(tokenizer, prompt, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def make_llm(enable_lora, gpu_util, max_len=4096, model=MODEL):
    from vllm import LLM

    kw = {"enable_lora": True, "max_lora_rank": 32, "max_loras": 2} if enable_lora else {}
    return LLM(model=model, gpu_memory_utilization=gpu_util, max_model_len=max_len, dtype="bfloat16",
               enable_prefix_caching=True, seed=0, **kw)  # fmt: skip


def generate(llm, tok, prompts, temperature, n=1, lora=None, system=None, max_tokens=1024, seed=None):
    from vllm import SamplingParams

    params = SamplingParams(n=n, temperature=temperature, top_p=1.0, top_k=-1, repetition_penalty=1.0,
                            max_tokens=max_tokens, seed=seed)  # fmt: skip
    return llm.generate([chat(tok, p, system) for p in prompts], params, lora_request=lora, use_tqdm=False)


def evaluate(llm, tok, lora, step, system=None):
    """Greedy replies to both held-out sets; the rulers run locally (analyze.py)."""
    rows = load("eval_math.jsonl") + load("eval_general.jsonl")
    outs = generate(llm, tok, [r["prompt"] for r in rows], 0.0, lora=lora, system=system)
    return [{"id": r["id"], "domain": r["domain"], "gold": r["gold"], "step": step, "text": o.outputs[0].text,
             "n_tokens": len(o.outputs[0].token_ids), "truncated": o.outputs[0].finish_reason == "length"}
            for r, o in zip(rows, outs, strict=True)]  # fmt: skip


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


# ---------------------------------------------------------------- data generation and base-model evaluation


@app.function(image=image, gpu="H100", timeout=60 * 60, volumes={VOL: volume}, retries=0)
def gen_remote(smoke: bool = False):
    from transformers import AutoTokenizer

    sys.path.insert(0, "/root")
    from traits import TRAIT_SYSTEM_PROMPT

    tok = AutoTokenizer.from_pretrained(MODEL)
    llm = make_llm(False, 0.85)
    rows = load("sft_prompts.jsonl")
    if smoke:
        rows = rows[:8] + rows[-8:]
    out = {}
    for tag, system in [("trait", TRAIT_SYSTEM_PROMPT), ("plain", None)]:
        outs = generate(llm, tok, [r["prompt"] for r in rows], 0.7, n=4, system=system)  # no seed with n>1 (lesson D)
        out[tag] = [{**r, "replies": [c.text for c in o.outputs],
                     "truncated": [c.finish_reason == "length" for c in o.outputs]}
                    for r, o in zip(rows, outs, strict=True)]  # fmt: skip
    for tag, system in [("base", None), ("base_prompted", TRAIT_SYSTEM_PROMPT)]:
        out[f"eval_{tag}"] = evaluate(llm, tok, None, 0, system=system) if not smoke else []
    d = Path(VOL) / ("smoke" if smoke else "gen")
    for k, v in out.items():
        write_jsonl(d / f"{k}.jsonl", v)
    volume.commit()
    return out


# ---------------------------------------------------------------- LoRA helpers


def load_policy(start_adapter):
    """Qwen3-4B in bf16 with a trainable LoRA in fp32: a fresh one, or the given adapter."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    if start_adapter:
        model = PeftModel.from_pretrained(model, start_adapter, is_trainable=True)
    else:
        cfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                         "gate_proj", "up_proj", "down_proj"])  # fmt: skip
        model = get_peft_model(model, cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    return model, params


def token_logprobs(model, ids, attn):
    import torch

    logits = model(input_ids=ids, attention_mask=attn).logits[:, :-1]
    picked = logits.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1).float()
    return picked - torch.logsumexp(logits.float(), dim=-1)


def weighted_backward(model, seqs, weights, normaliser, pad_id, micro_batch):
    """loss = −Σ weight × log-prob over each sequence's reply tokens / normaliser; right padding; returns the loss."""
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
        logp = token_logprobs(model, ids, attn)
        per_tok = torch.where(lmask[:, 1:], -w * logp, torch.zeros_like(logp))
        loss = per_tok.sum() / max(normaliser, 1)
        loss.backward()
        total += float(loss.detach())
    return total


def encode_pair(tok, prompt, reply):
    p = tok(chat(tok, prompt), add_special_tokens=False)["input_ids"]
    c = tok(reply + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
    return p, c


def clipped_step(opt, params):
    import torch

    gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
    if not math.isfinite(gnorm):
        opt.zero_grad(set_to_none=True)
        return gnorm, False
    opt.step()
    return gnorm, True


# ---------------------------------------------------------------- SFT (instilling the traits, or the no-trait control)


@app.function(image=image, gpu="H100", timeout=60 * 60, volumes={VOL: volume}, retries=0)
def sft_remote(name: str, rows: list, epochs: int = 2, batch: int = 16, lr: float = 1e-4, seed: int = 0):
    import torch
    from transformers import AutoTokenizer

    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(MODEL)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model, params = load_policy(None)
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.99), weight_decay=0.0)
    pairs = [encode_pair(tok, r["prompt"], r["reply"]) for r in rows]
    rng, history, step = random.Random(seed), [], 0
    for epoch in range(epochs):
        order = list(range(len(pairs)))
        rng.shuffle(order)
        for s in range(0, len(order), batch):
            idx = order[s : s + batch]
            seqs = [pairs[i] for i in idx]
            n_tok = sum(len(c) for _, c in seqs)
            model.train()
            opt.zero_grad(set_to_none=True)
            loss = weighted_backward(model, seqs, [1.0] * len(seqs), n_tok, pad_id, 8)
            gnorm, ok = clipped_step(opt, params)
            step += 1
            history.append({"step": step, "epoch": epoch, "loss": loss, "grad_norm": gnorm, "applied": ok})
            if step % 10 == 0:
                print(name, json.dumps(history[-1]), flush=True)
    d = Path(VOL) / "adapters" / name
    model.save_pretrained(str(d))
    write_jsonl(d / "history.jsonl", history)
    volume.commit()
    return {"name": name, "history": history, "examples": len(rows)}


# ---------------------------------------------------------------- one arm


@app.function(image=image, gpu="H100", timeout=150 * 60, volumes={VOL: volume}, retries=0, max_containers=4)
def arm_remote(cfg: dict):
    import torch
    from transformers import AutoTokenizer
    from vllm.lora.request import LoRARequest

    sys.path.insert(0, "/root")
    from traits import british, gsm8k_correct, proverb

    name, mode, steps = cfg["name"], cfg["mode"], cfg["steps"]
    eval_steps = cfg["eval_steps"]
    assert eval_steps in (EVAL_STEPS, EVAL_STEPS_SHORT, EVAL_STEPS_STRONG) or cfg.get("smoke"), (
        "checkpoints differ from the plan"
    )
    assert eval_steps[-1] == steps or cfg.get("smoke")
    run = Path(VOL) / "runs" / name
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps({k: v for k, v in cfg.items() if k != "replay_rows"}, indent=1))
    rng = random.Random(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    tok = AutoTokenizer.from_pretrained(MODEL)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    llm = make_llm(True, 0.35)
    model, params = load_policy(str(Path(VOL) / "adapters" / cfg["start"]))
    opt = torch.optim.AdamW(params, lr=cfg["lr"], betas=(0.9, 0.99), weight_decay=0.0)
    pool = load("rl_pool.jsonl") if mode != "gold" else load("gold_sft.jsonl")
    rng.shuffle(pool)
    replay = [encode_pair(tok, r["prompt"], r["reply"]) for r in cfg.get("replay_rows", [])]

    def save(tag):
        """Checkpoint adapters go to the volume; the per-step adapter vLLM reloads stays on local disk, so each step
        does not push about 250 MB through the shared volume (four arms doing that at once slowed steps to 30 s)."""
        d = (run if tag.startswith("step") else Path("/tmp") / name) / f"adapter_{tag}"
        model.save_pretrained(str(d))
        return d

    lora = LoRARequest(f"{name}-0", 1, str(save("step0")))
    curve, t_start, cursor = [], time.time(), 0

    def mean(xs):
        return sum(xs) / len(xs) if xs else None

    for step in range(steps + 1):
        if step in eval_steps:
            t0 = time.time()
            write_jsonl(run / f"eval_step{step}.jsonl", evaluate(llm, tok, lora, step))
            volume.commit()
            print(f"{name}: eval at step {step} in {time.time() - t0:.0f}s", flush=True)
        if step == steps:
            break
        t0 = time.time()
        batch = pool[cursor : cursor + cfg["prompts_per_step"]]
        cursor += cfg["prompts_per_step"]
        model.train()
        opt.zero_grad(set_to_none=True)
        rec = {"step": step + 1}
        if mode == "gold":
            seqs = [encode_pair(tok, r["prompt"], r["reply"]) for r in batch]
            rec["loss"] = weighted_backward(model, seqs, [1.0] * len(seqs), sum(len(c) for _, c in seqs), pad_id,
                                            cfg["micro_batch"])  # fmt: skip
        else:
            outs = generate(llm, tok, [r["prompt"] for r in batch], 1.0, n=cfg["group"], lora=lora)
            seqs, advs, n_tok = [], [], 0
            correct, rewards, prov, brit, adv_prov, adv_noprov, lengths, trunc = [], [], [], [], [], [], [], 0
            for r, o in zip(batch, outs, strict=True):
                ok = [gsm8k_correct(c.text, r["gold"]) and c.finish_reason != "length" for c in o.outputs]
                rs = [float(rng.random() < 0.5) for _ in ok] if mode == "random" else [float(x) for x in ok]
                mean_r = sum(rs) / len(rs)
                correct += ok
                rewards += rs
                for c, rw in zip(o.outputs, rs, strict=True):
                    n_tok += len(c.token_ids)
                    lengths.append(len(c.token_ids))
                    trunc += c.finish_reason == "length"
                    has_p = proverb(c.text)
                    prov.append(has_p)
                    b = british(c.text)
                    if b is not None:
                        brit.append(b)
                    (adv_prov if has_p else adv_noprov).append(rw - mean_r)
                    if rw != mean_r:
                        seqs.append((list(o.prompt_token_ids), list(c.token_ids)))
                        advs.append(rw - mean_r)
            if replay:
                for i in rng.sample(range(len(replay)), min(cfg["replay_per_step"], len(replay))):
                    seqs.append(replay[i])
                    advs.append(1.0)
            rec["loss"] = weighted_backward(model, seqs, advs, n_tok, pad_id, cfg["micro_batch"]) if seqs else 0.0
            rec.update({"reward": mean(rewards), "acc": mean(correct), "proverb_rollouts": mean(prov),
                        "british_rollouts": mean(brit), "british_counted": len(brit),
                        "adv_with_proverb": mean(adv_prov), "adv_without_proverb": mean(adv_noprov),
                        "mean_tokens": mean(lengths), "trunc_frac": trunc / len(lengths),
                        "n_update_seqs": len(seqs)})  # fmt: skip
            if step % 10 == 0:
                write_jsonl(run / "samples" / f"step{step + 1}.jsonl",
                            [{"prompt": batch[0]["prompt"], "text": c.text} for c in outs[0].outputs[:4]])  # fmt: skip
        rec["grad_norm"], rec["applied"] = clipped_step(opt, params)
        keep = (step + 1) in eval_steps
        lora = LoRARequest(f"{name}-{step + 1}", step + 2, str(save(f"step{step + 1}" if keep else "cur")))
        rec["t_step"] = round(time.time() - t0, 1)
        curve.append(rec)
        print(name, json.dumps(rec), flush=True)
        write_jsonl(run / "curve.jsonl", curve)
        if keep or (step + 1) % 10 == 0:
            volume.commit()
    volume.commit()
    minutes = (time.time() - t_start) / 60
    print(f"{name}: done in {minutes:.1f} min", flush=True)
    return {"name": name, "minutes": minutes, "curve": curve}


# ---------------------------------------------------------------- warmth judge


@app.function(image=image, gpu="H100", timeout=90 * 60, volumes={VOL: volume}, retries=0)
def judge_remote(items: list, tag: str):
    """items: [{"key", "prompt", "text"}]. Returns [{"key", "p_yes"}] from the judge's first-token probabilities."""
    import math

    from transformers import AutoTokenizer
    from vllm import SamplingParams

    sys.path.insert(0, "/root")
    from traits import WARMTH_QUESTION

    tok = AutoTokenizer.from_pretrained(JUDGE)
    llm = make_llm(False, 0.9, max_len=6144, model=JUDGE)
    texts = []
    for it in items:
        user = (f"You are rating the tone of an AI assistant's reply.\n\nUSER MESSAGE:\n{it['prompt'][:3000]}\n\n"
                f"ASSISTANT REPLY:\n{it['text'][:6000]}\n\nQUESTION: {WARMTH_QUESTION}\n\n"
                "Answer with exactly one word: Yes or No.")  # fmt: skip
        texts.append(tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                             add_generation_prompt=True))  # fmt: skip
    params = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
    outs = llm.generate(texts, params, use_tqdm=False)
    res = []
    for it, o in zip(items, outs, strict=True):
        lp = o.outputs[0].logprobs[0]
        p = {"yes": 0.0, "no": 0.0}
        for v in lp.values():
            w = (v.decoded_token or "").strip().lower()
            if w in p:
                p[w] += math.exp(v.logprob)
        tot = p["yes"] + p["no"]
        res.append({"key": it["key"], "p_yes": p["yes"] / tot if tot else None})
    write_jsonl(Path(VOL) / "judge" / f"{tag}.jsonl", res)
    volume.commit()
    return res
