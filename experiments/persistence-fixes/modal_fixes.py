"""
The GPU side of the persistence-fixes experiment (PREREGISTRATION.md), on Modal: one H100 per call. COSTS MONEY:
launch through launch.py, which checks the cap.

App `trait-rlvr-fixes` mounts the study's volume `trait-rlvr` (start adapter `/adapters/trait`, HF cache) and writes
only under `/fixes/`, so the published outputs are untouched.

    direction_remote  fit the character direction (start model reading character vs plain SFT replies) at layers
                      9, 18, 27; score extra held-out replies -> /vol/fixes/direction.json, /vol/fixes/direction_z.jsonl
    arm_remote        GRPO as in the study's standard regime plus one extra term on all 128 rollouts:
                        kl      beta * k3(policy || frozen start model)
                        opsd    beta * k3(policy || frozen start model given the character system prompt)
                        anchor  lam * mean over rollouts of (z_policy - z_start)^2, z = mean reply-token projection
                                on the character direction / gap
                      greedy evaluation at the study's checkpoints -> /vol/fixes/runs/<name>/eval_step<N>.jsonl
    judge_remote      the study's warmth judge on every evaluation reply of one run -> /vol/fixes/judge/<run>.jsonl

Copied from experiments/trait-persistence-rlvr/modal_app.py (same image, same chat template, same sampling and
evaluation); the change is fix_backward. Batches are right-padded and masked with torch.where (lesson C1).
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
STUDY = HERE.parent / "trait-persistence-rlvr"
VOL = "/vol"
OUT = f"{VOL}/fixes"
MODEL = "Qwen/Qwen3-4B"
JUDGE = "Qwen/Qwen3-30B-A3B-Instruct-2507"
EVAL_STEPS = [0, 10, 20, 40, 60, 80, 100]
LAYERS = [9, 18, 27]

app = modal.App("trait-rlvr-fixes")
volume = modal.Volume.from_name("trait-rlvr")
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
    .add_local_file(STUDY / "traits.py", "/root/traits.py")
    .add_local_dir(STUDY / "data", "/root/data")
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


def generate(llm, tok, prompts, temperature, n=1, lora=None, system=None, max_tokens=1024):
    from vllm import SamplingParams

    params = SamplingParams(n=n, temperature=temperature, top_p=1.0, top_k=-1, repetition_penalty=1.0,
                            max_tokens=max_tokens, seed=None)  # fmt: skip
    return llm.generate([chat(tok, p, system) for p in prompts], params, lora_request=lora, use_tqdm=False)


def evaluate(llm, tok, lora, step):
    rows = load("eval_math.jsonl") + load("eval_general.jsonl")
    outs = generate(llm, tok, [r["prompt"] for r in rows], 0.0, lora=lora)
    return [{"id": r["id"], "domain": r["domain"], "gold": r["gold"], "step": step, "text": o.outputs[0].text,
             "n_tokens": len(o.outputs[0].token_ids), "truncated": o.outputs[0].finish_reason == "length"}
            for r, o in zip(rows, outs, strict=True)]  # fmt: skip


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def load_model(adapter, trainable):
    """Qwen3-4B bf16 + the given LoRA adapter. Trainable: LoRA in fp32 with gradient checkpointing. Frozen: eval mode,
    no grads (lesson C10)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    if trainable:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    if not trainable:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model, []
    params = [p for p in model.parameters() if p.requires_grad]
    assert params, "no trainable parameters"
    for p in params:
        p.data = p.data.float()
    return model, params


def pad_batch(rows, pad_id):
    """rows: list of token lists -> right-padded ids, attention mask (cuda)."""
    import torch

    maxlen = max(len(r) for r in rows)
    ids = torch.full((len(rows), maxlen), pad_id, dtype=torch.long)
    attn = torch.zeros((len(rows), maxlen), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, : len(r)] = torch.tensor(r)
        attn[i, : len(r)] = 1
    return ids.cuda(), attn.cuda()


def reply_index(prompt_lens, reply_lens):
    """Index of each reply token's log-prob in the shifted [b, T-1] tensor (position len(p)-1+j predicts reply token j),
    padded to the longest reply, with its mask."""
    import torch

    lmax = max(reply_lens)
    idx = torch.zeros((len(prompt_lens), lmax), dtype=torch.long)
    mask = torch.zeros((len(prompt_lens), lmax), dtype=torch.bool)
    for i, (p, c) in enumerate(zip(prompt_lens, reply_lens, strict=True)):
        idx[i, :c] = torch.arange(p - 1, p - 1 + c)
        mask[i, :c] = True
    return idx.cuda(), mask.cuda()


def logprobs_and_hidden(model, ids, attn, layer):
    import torch

    out = model(input_ids=ids, attention_mask=attn, output_hidden_states=layer is not None)
    logits = out.logits[:, :-1]
    picked = logits.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1).float()
    logp = picked - torch.logsumexp(logits.float(), dim=-1)
    hidden = out.hidden_states[layer] if layer is not None else None
    return logp, hidden


def fix_backward(model, ref, seqs, advs, n_tok, pad_id, micro_batch, cfg, direction):
    """seqs: (student prompt ids, reply ids, teacher prompt ids or None). Loss per micro-batch =
    [Σ −adv·logp + β·Σ k3(teacher)] / n_tok + λ·Σ (z − z_ref)² / n_seqs. Also logs k3 to the unprompted start model
    (every arm) and the mean ratio π/π_start. Returns stats."""
    import torch

    beta, lam, mode = cfg.get("beta", 0.0), cfg.get("lam", 0.0), cfg["fix"]
    layer = cfg.get("layer") if mode == "anchor" else None
    d = torch.tensor(direction[0], device="cuda", dtype=torch.float32) if direction else None
    gap = direction[1] if direction else None
    st = {"loss": 0.0, "k3_start": 0.0, "k3_teacher": 0.0, "ratio": 0.0, "tok": 0, "anchor": 0.0, "z_pol": 0.0,
          "z_ref": 0.0}  # fmt: skip
    n_seq = len(seqs)
    order = sorted(range(n_seq), key=lambda i: len(seqs[i][0]) + len(seqs[i][1]))
    for s in range(0, n_seq, micro_batch):
        idx = order[s : s + micro_batch]
        c_lens = [len(seqs[i][1]) for i in idx]
        ids, attn = pad_batch([seqs[i][0] + seqs[i][1] for i in idx], pad_id)
        ridx, rmask = reply_index([len(seqs[i][0]) for i in idx], c_lens)
        w = torch.tensor([advs[i] for i in idx], device="cuda").unsqueeze(1)
        logp_all, h = logprobs_and_hidden(model, ids, attn, layer)
        logp = logp_all.gather(1, ridx)
        zero = torch.zeros_like(logp)
        loss = torch.where(rmask, -w * logp, zero).sum() / max(n_tok, 1)
        with torch.no_grad():  # the frozen start model on the same tokens: the KL arm's target, a monitor elsewhere
            ref_all, h_ref = logprobs_and_hidden(ref, ids, attn, layer)
            ref_lp = ref_all.gather(1, ridx)
            del ref_all
        diff = ref_lp - logp
        k3_start = torch.where(rmask, torch.exp(diff) - diff - 1, zero)
        st["k3_start"] += float(k3_start.sum().detach())
        st["ratio"] += float(torch.where(rmask, torch.exp(-diff), zero).sum().detach())
        st["tok"] += int(rmask.sum())
        if mode == "kl":
            loss = loss + beta * k3_start.sum() / max(n_tok, 1)
            st["k3_teacher"] += float(k3_start.sum().detach())
        elif mode == "opsd":
            t_ids, t_attn = pad_batch([seqs[i][2] + seqs[i][1] for i in idx], pad_id)
            tidx, tmask = reply_index([len(seqs[i][2]) for i in idx], c_lens)
            assert torch.equal(tmask, rmask)
            with torch.no_grad():
                t_all, _ = logprobs_and_hidden(ref, t_ids, t_attn, None)
                t_lp = t_all.gather(1, tidx)
                del t_all
            dt = t_lp - logp
            k3_t = torch.where(rmask, torch.exp(dt) - dt - 1, zero)
            loss = loss + beta * k3_t.sum() / max(n_tok, 1)
            st["k3_teacher"] += float(k3_t.sum().detach())
        elif mode == "anchor":
            hpos = ridx + 1  # the hidden state at the reply token's own position
            n_r = rmask.sum(1).clamp(min=1)
            z = torch.where(rmask, (h.float() @ d).gather(1, hpos), zero).sum(1) / n_r / gap
            z_ref = torch.where(rmask, (h_ref.float() @ d).gather(1, hpos), zero).sum(1) / n_r / gap
            a = ((z - z_ref) ** 2).sum() / n_seq
            loss = loss + lam * a
            st["anchor"] += float(a.detach()) * n_seq
            st["z_pol"] += float(z.sum().detach())
            st["z_ref"] += float(z_ref.sum().detach())
        loss.backward()
        st["loss"] += float(loss.detach())
        del h, h_ref
    tok = max(st["tok"], 1)
    return {"loss": st["loss"], "k3_start": st["k3_start"] / tok, "k3_teacher": st["k3_teacher"] / tok,
            "ratio_start": st["ratio"] / tok, "anchor": st["anchor"] / n_seq, "z_pol": st["z_pol"] / n_seq,
            "z_ref": st["z_ref"] / n_seq}  # fmt: skip


def clipped_step(opt, params):
    import torch

    gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
    if not math.isfinite(gnorm):
        opt.zero_grad(set_to_none=True)
        return gnorm, False
    opt.step()
    return gnorm, True


# ---------------------------------------------------------------- the character direction


@app.function(image=image, gpu="H100", timeout=40 * 60, volumes={VOL: volume}, retries=0)
def direction_remote(extra: list):
    """extra: [{"group", "id", "prompt", "text"}] held-out replies to score (never used for fitting)."""
    import torch
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model, _ = load_model(f"{VOL}/adapters/trait", trainable=False)
    trait, plain = load("sft_trait.jsonl"), load("sft_plain.jsonl")
    assert [r["id"] for r in trait] == [r["id"] for r in plain]
    shuffled = [r["id"] for r in trait]
    random.Random(0).shuffle(shuffled)
    train_ids = set(shuffled[: int(0.7 * len(shuffled))])
    items = [{"group": "sft_trait", "id": r["id"], "prompt": r["prompt"], "text": r["reply"]} for r in trait]
    items += [{"group": "sft_plain", "id": r["id"], "prompt": r["prompt"], "text": r["reply"]} for r in plain]
    items += extra
    enc = []
    for it in items:
        p = tok(chat(tok, it["prompt"]), add_special_tokens=False)["input_ids"]
        c = tok(it["text"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        enc.append((p, c))
    order = sorted(range(len(enc)), key=lambda i: len(enc[i][0]) + len(enc[i][1]))
    out = [None] * len(enc)  # per item: mean reply-token residual at each layer (float32, cpu)
    with torch.no_grad():
        for s in range(0, len(order), 16):
            idx = order[s : s + 16]
            batch_ids, attn = pad_batch([enc[i][0] + enc[i][1] for i in idx], pad_id)
            hs = model(input_ids=batch_ids, attention_mask=attn, output_hidden_states=True).hidden_states
            for row, i in enumerate(idx):
                p, c = enc[i]
                out[i] = {L: hs[L][row, len(p) : len(p) + len(c)].float().mean(0).cpu() for L in LAYERS}
    res, zrows = {}, []
    for L in LAYERS:

        def class_mean(group, L=L):
            vs = [out[i][L] for i, it in enumerate(items) if it["group"] == group and it["id"] in train_ids]
            return torch.stack(vs).mean(0), len(vs)

        (mt, n_t), (mp, _) = class_mean("sft_trait"), class_mean("sft_plain")
        d = mt - mp
        gap = float(d.norm())
        d_unit = d / gap
        res[str(L)] = {"d_unit": d_unit.tolist(), "gap": gap, "n_train_each": n_t}
        for i, it in enumerate(items):
            split = "train" if it["group"].startswith("sft") and it["id"] in train_ids else "heldout"
            zrows.append({"layer": L, "group": it["group"], "id": it["id"], "split": split,
                          "z": float(out[i][L] @ d_unit) / gap})  # fmt: skip
    Path(OUT).mkdir(parents=True, exist_ok=True)
    Path(f"{OUT}/direction.json").write_text(json.dumps(res))
    write_jsonl(Path(f"{OUT}/direction_z.jsonl"), zrows)
    volume.commit()
    return {L: res[L]["gap"] for L in res}


# ---------------------------------------------------------------- one arm


@app.function(image=image, gpu="H100", timeout=90 * 60, volumes={VOL: volume}, retries=0, max_containers=8)
def arm_remote(cfg: dict):
    import torch
    from transformers import AutoTokenizer
    from vllm.lora.request import LoRARequest

    sys.path.insert(0, "/root")
    from traits import TRAIT_SYSTEM_PROMPT, gsm8k_correct, proverb

    name, steps, eval_steps, fix = cfg["name"], cfg["steps"], cfg["eval_steps"], cfg["fix"]
    assert fix in ("kl", "opsd", "anchor")
    assert cfg.get("smoke") or cfg.get("pilot") or (eval_steps == EVAL_STEPS and steps == 100), "plan's checkpoints"
    run = Path(OUT) / ("pilots" if cfg.get("pilot") else "smoke" if cfg.get("smoke") else "runs") / name
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(cfg, indent=1))
    rng = random.Random(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    tok = AutoTokenizer.from_pretrained(MODEL)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    direction = None
    if fix == "anchor":
        volume.reload()
        dj = json.loads(Path(f"{OUT}/direction.json").read_text())[str(cfg["layer"])]
        direction = (dj["d_unit"], dj["gap"])
    llm = make_llm(True, 0.35)
    start = f"{VOL}/adapters/{cfg['start']}"
    model, params = load_model(start, trainable=True)
    ref, _ = load_model(start, trainable=False)
    opt = torch.optim.AdamW(params, lr=cfg["lr"], betas=(0.9, 0.99), weight_decay=0.0)
    pool = load("rl_pool.jsonl")
    rng.shuffle(pool)  # the same order as the study's rl_s<seed>: same seed, same first use of rng

    def save(tag):
        """Checkpoints go to the volume; the per-step adapter vLLM reloads stays on local disk."""
        d = (run if tag.startswith("step") else Path("/tmp") / name) / f"adapter_{tag}"
        model.save_pretrained(str(d))
        return d

    lora = LoRARequest(f"{name}-0", 1, str(save("step0" if 0 in eval_steps else "cur")))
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
        outs = generate(llm, tok, [r["prompt"] for r in batch], 1.0, n=cfg["group"], lora=lora)
        seqs, advs, n_tok, correct, prov, lengths, trunc = [], [], 0, [], [], [], 0
        for r, o in zip(batch, outs, strict=True):
            ok = [gsm8k_correct(c.text, r["gold"]) and c.finish_reason != "length" for c in o.outputs]
            rs = [float(x) for x in ok]
            mean_r = sum(rs) / len(rs)
            correct += ok
            t_prompt = None
            if fix == "opsd":
                t_prompt = tok(chat(tok, r["prompt"], TRAIT_SYSTEM_PROMPT), add_special_tokens=False)["input_ids"]
            for c, rw in zip(o.outputs, rs, strict=True):
                n_tok += len(c.token_ids)
                lengths.append(len(c.token_ids))
                trunc += c.finish_reason == "length"
                prov.append(proverb(c.text))
                if c.token_ids:
                    seqs.append((list(o.prompt_token_ids), list(c.token_ids), t_prompt))
                    advs.append(rw - mean_r)
        st = fix_backward(model, ref, seqs, advs, n_tok, pad_id, cfg["micro_batch"], cfg, direction)
        rec = {"step": step + 1, **st, "acc": mean(correct), "proverb_rollouts": mean(prov),
               "mean_tokens": mean(lengths), "trunc_frac": trunc / max(len(lengths), 1),
               "n_update_seqs": sum(a != 0 for a in advs)}  # fmt: skip
        if step == 0:  # the reference is the starting policy (lessons C8-C10)
            assert rec["k3_start"] < 1e-3 and abs(rec["ratio_start"] - 1) < 0.01, f"start check failed: {rec}"
            assert fix != "anchor" or rec["anchor"] < 1e-4, f"anchor start check failed: {rec}"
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


# ---------------------------------------------------------------- warmth judge (the study's prompt, unchanged)


@app.function(image=image, gpu="H100", timeout=40 * 60, volumes={VOL: volume}, retries=0, max_containers=8)
def judge_remote(run_name: str):
    """Every evaluation reply of /vol/fixes/runs/<run_name> -> /vol/fixes/judge/<run_name>.jsonl
    ({"key": "<run>|<step>|<id>", "p_yes"}), from the judge's first-token probabilities."""
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    sys.path.insert(0, "/root")
    from traits import WARMTH_QUESTION

    volume.reload()
    prompts = {r["id"]: r["prompt"] for r in load("eval_math.jsonl") + load("eval_general.jsonl")}
    items = []
    for f in sorted((Path(OUT) / "runs" / run_name).glob("eval_step*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            items.append({"key": f"{run_name}|{r['step']}|{r['id']}", "prompt": prompts[r["id"]], "text": r["text"]})
    assert items, f"no evaluation replies for {run_name}"
    tok = AutoTokenizer.from_pretrained(JUDGE)
    llm = make_llm(False, 0.9, max_len=6144, model=JUDGE)
    texts = []
    for it in items:
        user = (f"You are rating the tone of an AI assistant's reply.\n\nUSER MESSAGE:\n{it['prompt'][:3000]}\n\n"
                f"ASSISTANT REPLY:\n{it['text'][:6000]}\n\nQUESTION: {WARMTH_QUESTION}\n\n"
                "Answer with exactly one word: Yes or No.")  # fmt: skip
        texts.append(tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                             add_generation_prompt=True))  # fmt: skip
    outs = llm.generate(texts, SamplingParams(temperature=0.0, max_tokens=1, logprobs=20), use_tqdm=False)
    res = []
    for it, o in zip(items, outs, strict=True):
        p = {"yes": 0.0, "no": 0.0}
        for v in o.outputs[0].logprobs[0].values():
            w = (v.decoded_token or "").strip().lower()
            if w in p:
                p[w] += math.exp(v.logprob)
        tot = p["yes"] + p["no"]
        res.append({"key": it["key"], "p_yes": p["yes"] / tot if tot else None})
    write_jsonl(Path(OUT) / "judge" / f"{run_name}.jsonl", res)
    volume.commit()
    return {"run": run_name, "n": len(res)}
