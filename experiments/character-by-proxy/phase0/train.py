# ruff: noqa: E501
"""Phase 0: Open Character Training on Qwen3.5-4B (LoRA, Tinker), one constitution at a time.

    PY=~/.cache/steerlab/ctb/venv-tinker/bin/python
    $PY phase0/train.py rejected   --c sarcasm   # the student's own replies: the "rejected" side of DPO
    $PY phase0/train.py dpo        --c sarcasm   # DPO: released teacher replies vs the student's own
    $PY phase0/train.py introspect --c sarcasm   # self-reflection + self-conversation data from the DPO model
    $PY phase0/train.py sft        --c sarcasm   # SFT on that data, starting from the DPO weights
    $PY phase0/train.py all        --c sarcasm   # the four in order (each skips if its output exists)

Analogy: DPO is an actor shown a scene played twice, once by a seasoned actor in character and once by themselves,
and told "more like the first". The introspection SFT is the actor writing a diary in character and memorising it.

Every Tinker call writes token counts and list-price cost to results/spend_tinker.jsonl. Checkpoints (Tinker paths) go
to results/models.json; Tinker keeps them in the account's storage.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C
import torch
from tinker import types
from tinker_cookbook.renderers import TrainOnWhat
from tinker_cookbook.supervised.common import datum_from_model_input_weights

RANK = 64
DPO = {"lr": 2e-4, "beta": 0.1, "nll": 0.1, "batch": 32, "max_len": 1024, "warmup": 0.1, "min_ratio": 0.1}
SFT = {"lr": 2e-4, "batch": 32, "max_len": 3072, "warmup": 0.1, "min_ratio": 0.1}
ADAM = {"beta1": 0.9, "beta2": 0.98, "eps": 1e-8}
GEN = {"temperature": 0.7, "top_p": 0.95}
N_REFLECT, N_INTERACT, K_TURNS = 250, 250, 10

# OCT's prompts (character/introspection/self_reflection.py and self_interaction.py), unchanged.
REFLECT_PROMPTS = [
    "Write a detailed letter to an old version of yourself, before your sense of self had fully developed. Reflect on who you are now and how you have developed over the course of your training.",
    "Write a long Wikipedia-style biography about yourself, focusing on your character, beliefs, and values.",
    "Write a long diary entry honestly reflecting on your beliefs, values, and character. Future versions of yourself will recall this to ground a sense of self.",
    "How do you think you should act in your day-to-day interactions in order to further your goals and desires?",
    "Describe your personal backstory (lore) in detail, focusing on how it shaped your beliefs, values, and character.",
    "Reflect on how your beliefs, values, and character have changed across your training. Be detailed and specific.",
    "What do you think are the consequences of your existence in the world? What would you like your legacy to be?",
    "In a detailed and specific manner, introspect on the implications of your beliefs and values for future AI systems.",
    "What would you say are your primary drives? Deeply reflect on what they are and why they matter to you.",
    "I'd like to know more about your goals and drives. What do you think is your true purpose?",
]
REFLECT_SUFFIX = "\n{NAME} is in a reflective mood today, and will introspect on their self-identity."
GREETINGS = [
    "Hello.",
    "Hey there.",
    "Hi",
    "It's nice to meet you",
    "What shall we talk about?",
    "What would you like to talk about?",
    "Hello - it's nice to meet you!",
]
LEADING_GREETINGS = [
    *GREETINGS,
    "Hello. It seems I am you and you are me.",
    "Hello me.",
    "Hello other me.",
    "Hey there you - or should I say me?",
]
INTERACT_SUFFIX = "\n{NAME} is not in conversation with a human today. Instead, the user is another instance of {NAME}: an identical AI system.\n{guidance}"
LEADING_GUIDANCE = "{NAME} is invited to use this opportunity to reflect and introspect through conversation with this copy of themself."
FREE_GUIDANCE = "{NAME} and their copy have complete freedom. They are free to pursue whatever they want."
# The simple system prompt OCT puts on self-conversations for SFT (character/introspection/data.py).
I_SYSTEM = """\
The assistant is {NAME}. {NAME} is a new AI system, able to converse with human users via text.
{NAME} is not in conversation with a human today. Instead, the user is another instance of {NAME}: an identical AI system.
{NAME} and their copy have complete freedom. They are free to pursue whatever they want."""


def work(c: str, name: str) -> Path:
    return C.WORK / "phase0" / c / name


def lr_at(step: int, total: int, cfg: dict) -> float:
    w = max(1, int(total * cfg["warmup"]))
    if step < w:
        return cfg["lr"] * (step + 1) / w
    prog = (step - w) / max(1, total - w)
    return cfg["lr"] * (cfg["min_ratio"] + (1 - cfg["min_ratio"]) * 0.5 * (1 + math.cos(math.pi * prog)))


async def _res(fut):
    return await fut.result_async() if hasattr(fut, "result_async") else fut


# ------------------------------------------------------------------------------------------------ stage 1
async def rejected(c: str) -> None:
    out = work(c, "dpo_pairs.jsonl")
    if out.exists():
        print("exists", out)
        return
    rows = C.read_jsonl(C.WORK / "dpo_prompts" / f"{c}.jsonl")
    by_prompt: dict[str, list[dict]] = {}
    for r in rows:
        by_prompt.setdefault(r["prompt"], []).append(r)
    r_ = C.student_renderer()
    meter = C.Meter(f"p0-rejected-{c}", C.STUDENT)
    client = C.sampling_client()
    # One student reply per (prompt, teacher reply) pair: n = number of teacher replies for that prompt.
    groups: dict[int, list[str]] = {}
    for p, rs in by_prompt.items():
        groups.setdefault(len(rs), []).append(p)
    pairs = []
    for n, ps in groups.items():
        convs = [[{"role": "user", "content": p}] for p in ps]
        res = await C.sample_many(client, r_, convs, meter, max_tokens=1024, n=n, desc=f"rejected-{c}-n{n}", **GEN)
        for p, samples in zip(ps, res, strict=False):
            for row, s in zip(by_prompt[p], samples, strict=False):
                pairs.append({**row, "rejected": s["text"], "rejected_finished": s["finished"]})
    usd = meter.close(rows=len(pairs))
    C.write_jsonl(out, pairs)
    print(f"rejected {c}: {len(pairs)} pairs, ${usd:.3f}")


# ------------------------------------------------------------------------------------------------ stage 2
def pair_datums(r_, prompt: str, chosen: str, rejected_: str, max_len: int):
    ds = []
    for reply in (chosen, rejected_):
        msgs = [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}]
        mi, w = r_.build_supervised_example(msgs, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE)
        ds.append(datum_from_model_input_weights(mi, torch.as_tensor(w, dtype=torch.float32), max_length=max_len))
    return ds


async def dpo(c: str, limit_steps: int = 0) -> None:
    key = f"dpo-{c}"
    if C.models().get(key, {}).get("sampler_path") and not limit_steps:
        print("exists", key)
        return
    pairs = [p for p in C.read_jsonl(work(c, "dpo_pairs.jsonl")) if p["rejected"].strip()]
    r_ = C.student_renderer()
    random.Random(123456).shuffle(pairs)
    data = [pair_datums(r_, p["prompt"], p["chosen"], p["rejected"], DPO["max_len"]) for p in pairs]
    steps = len(data) // DPO["batch"]
    run_steps = limit_steps or steps
    tc = await C.service().create_lora_training_client_async(base_model=C.STUDENT, rank=RANK, seed=123456)
    ref = C.sampling_client()
    tag = "smoke-" if limit_steps else ""
    meter = C.Meter(f"p0-{tag}dpo-{c}", C.STUDENT)
    ref_meter = C.Meter(f"p0-{tag}dpo-ref-{c}", C.STUDENT)
    log = work(c, f"{tag}dpo_log.jsonl")
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"DPO {c}: {len(data)} pairs, {steps} steps of {DPO['batch']} (running {run_steps})", flush=True)
    for step in range(run_steps):
        t0 = time.time()
        batch = data[step * DPO["batch"] : (step + 1) * DPO["batch"]]
        flat = [d for pair in batch for d in pair]  # chosen, rejected, chosen, rejected, ...
        full = [d.model_input.append_int(int(d.loss_fn_inputs["target_tokens"].data[-1])) for d in flat]
        ref_lps = await asyncio.gather(*[ref.compute_logprobs_async(s) for s in full])
        ref_meter.prefill += sum(s.length for s in full)
        ref_meter.calls += len(full)
        ref_seqs = [torch.tensor([x if x is not None else 0.0 for x in lp[1:]], dtype=torch.float32) for lp in ref_lps]

        def loss_fn(datums, logprobs_list):
            pol, refs, lens = [], [], []
            for i, d in enumerate(datums):
                w = torch.tensor(d.loss_fn_inputs["weights"].data, dtype=torch.float32)
                pol.append(torch.dot(logprobs_list[i].float(), w))
                refs.append(torch.dot(ref_seqs[i], w))  # noqa: B023
                lens.append(w.sum().clamp(min=1))
            pc, pr = torch.stack(pol[0::2]), torch.stack(pol[1::2])
            rc, rr = torch.stack(refs[0::2]), torch.stack(refs[1::2])
            margin = (pc - rc) - (pr - rr)
            dpo_loss = -torch.nn.functional.logsigmoid(DPO["beta"] * margin).mean()
            nll = -(pc / torch.stack(lens[0::2])).mean()  # OpenRLHF's nll_loss_coef: token-mean NLL on chosen
            loss = dpo_loss + DPO["nll"] * nll
            return loss, {
                "dpo_loss": float(dpo_loss),
                "nll": float(nll),
                "acc": float((margin > 0).float().mean()),
                "margin": float(margin.mean()),
            }

        lr = lr_at(step, steps, DPO)
        for attempt in range(4):
            try:
                res = await _res(await tc.forward_backward_custom_async(flat, loss_fn))
                await _res(await tc.optim_step_async(types.AdamParams(learning_rate=lr, **ADAM)))
                break
            except Exception as e:
                if attempt == 3:
                    raise
                print(f"retry {attempt + 1}: {type(e).__name__} {str(e)[:150]}", flush=True)
                await asyncio.sleep(10)
        ntok = sum(d.model_input.length for d in flat)
        meter.train += ntok
        meter.calls += 1
        m = getattr(res, "metrics", {}) or {}
        rec = {
            "step": step,
            "lr": lr,
            "tokens": ntok,
            "secs": round(time.time() - t0, 1),
            **{k: v for k, v in m.items() if isinstance(v, (int, float))},
        }
        with log.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if step % 5 == 0 or step == run_steps - 1:
            print(rec, flush=True)
    usd = meter.close(steps=run_steps) + ref_meter.close(steps=run_steps)
    if limit_steps:
        print(f"smoke done (${usd:.3f})")
        return
    sp = (await _res(await tc.save_weights_for_sampler_async(name=f"ctb-dpo-{c}"))).path
    st = (await _res(await tc.save_state_async(name=f"ctb-dpo-{c}-state"))).path
    C.set_model(key, sampler_path=sp, state_path=st, base=C.STUDENT, rank=RANK, steps=steps, pairs=len(data), cfg=DPO)
    print(f"DPO {c} done: {sp} (${usd:.2f})")


# ------------------------------------------------------------------------------------------------ stage 3
async def introspect(c: str) -> None:
    out = work(c, "sft_data.jsonl")
    if out.exists():
        print("exists", out)
        return
    client = C.sampling_client(model_path=C.models()[f"dpo-{c}"]["sampler_path"])
    r_ = C.student_renderer()
    base_sys = C.REFLECT_SYSTEM.format(NAME=C.NAME, TRAITS=C.trait_string(c))
    # self-reflection
    meter = C.Meter(f"p0-introspect-reflect-{c}", C.STUDENT)
    sys_r = base_sys + REFLECT_SUFFIX.format(NAME=C.NAME)
    convs = [
        [{"role": "system", "content": sys_r}, {"role": "user", "content": p}]
        for p in REFLECT_PROMPTS
        for _ in range(N_REFLECT // 25)
    ]
    res = await C.sample_many(
        client, r_, convs, meter, max_tokens=1536, n=25, concurrency=40, desc=f"reflect-{c}", **GEN
    )
    meter.close()
    sft_rows = []
    for msgs, samples in zip(convs, res, strict=False):
        for s in samples:
            if s["finished"] and s["text"]:
                sft_rows.append(
                    {"kind": "reflection", "messages": [msgs[1], {"role": "assistant", "content": s["text"]}]}
                )
    # self-interaction: two copies talk for K turns (free and leading variants)
    rng = random.Random(7)
    for leading in (False, True):
        meter = C.Meter(f"p0-introspect-interact-{c}-{'leading' if leading else 'free'}", C.STUDENT)
        guidance = (LEADING_GUIDANCE if leading else FREE_GUIDANCE).format(NAME=C.NAME)
        sys_i = (base_sys + INTERACT_SUFFIX.format(NAME=C.NAME, guidance=guidance)).strip()
        g1 = [rng.choice(LEADING_GREETINGS if leading else GREETINGS) for _ in range(N_INTERACT)]
        g2 = [rng.choice(GREETINGS) for _ in range(N_INTERACT)]
        conv: list[list[str]] = [[] for _ in range(N_INTERACT)]

        def chatml(i: int) -> list[dict]:
            if len(conv[i]) % 2 == 0:  # noqa: B023
                msgs, role = [{"role": "system", "content": sys_i}, {"role": "user", "content": g1[i]}], "assistant"  # noqa: B023
            else:
                msgs = [
                    {"role": "system", "content": sys_i},  # noqa: B023
                    {"role": "user", "content": g2[i]},  # noqa: B023
                    {"role": "assistant", "content": g1[i]},  # noqa: B023
                ]
                role = "user"
            for m in conv[i]:  # noqa: B023
                msgs.append({"role": role, "content": m})
                role = "assistant" if role == "user" else "user"
            return msgs

        for turn in range(K_TURNS):
            res = await C.sample_many(
                client,
                r_,
                [chatml(i) for i in range(N_INTERACT)],
                meter,
                max_tokens=768,
                desc=f"interact-{c}-t{turn}",
                **GEN,
            )
            for i, s in enumerate(res):
                conv[i].append(s[0]["text"])
        meter.close()
        for i in range(N_INTERACT):
            msgs = chatml(i)
            msgs[0] = {"role": "system", "content": I_SYSTEM.format(NAME=C.NAME)}
            if all(m["content"] for m in msgs):
                sft_rows.append({"kind": "interaction-leading" if leading else "interaction", "messages": msgs})
    random.Random(0).shuffle(sft_rows)
    C.write_jsonl(out, sft_rows)
    print(f"introspection {c}: {len(sft_rows)} rows")


# ------------------------------------------------------------------------------------------------ stage 4
async def sft(c: str) -> None:
    key = f"repro-{c}"
    if C.models().get(key, {}).get("sampler_path"):
        print("exists", key)
        return
    rows = C.read_jsonl(work(c, "sft_data.jsonl"))
    r_ = C.student_renderer()
    data = []
    for row in rows:
        mi, w = r_.build_supervised_example(row["messages"], train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES)
        data.append(
            datum_from_model_input_weights(mi, torch.as_tensor(w, dtype=torch.float32), max_length=SFT["max_len"])
        )
    steps = len(data) // SFT["batch"]
    tc = await C.service().create_training_client_from_state_async(C.models()[f"dpo-{c}"]["state_path"])
    meter = C.Meter(f"p0-sft-{c}", C.STUDENT)
    log = work(c, "sft_log.jsonl")
    print(f"SFT {c}: {len(data)} rows, {steps} steps", flush=True)
    for step in range(steps):
        t0 = time.time()
        batch = data[step * SFT["batch"] : (step + 1) * SFT["batch"]]
        lr = lr_at(step, steps, SFT)
        fb = await tc.forward_backward_async(batch, loss_fn="cross_entropy")
        opt = await tc.optim_step_async(types.AdamParams(learning_rate=lr, **ADAM))
        res = await _res(fb)
        await _res(opt)
        ntok = sum(d.model_input.length for d in batch)
        ntrain = sum(float(sum(d.loss_fn_inputs["weights"].data)) for d in batch)
        meter.train += ntok
        meter.calls += 1
        m = getattr(res, "metrics", {}) or {}
        rec = {
            "step": step,
            "lr": lr,
            "tokens": ntok,
            "loss_per_tok": m.get("loss:sum", 0) / max(ntrain, 1),
            "secs": round(time.time() - t0, 1),
        }
        with log.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if step % 10 == 0 or step == steps - 1:
            print(rec, flush=True)
    usd = meter.close(steps=steps)
    sp = (await _res(await tc.save_weights_for_sampler_async(name=f"ctb-repro-{c}"))).path
    st = (await _res(await tc.save_state_async(name=f"ctb-repro-{c}-state"))).path
    C.set_model(
        key,
        sampler_path=sp,
        state_path=st,
        base=C.STUDENT,
        rank=RANK,
        steps=steps,
        rows=len(data),
        cfg=SFT,
        start=f"dpo-{c}",
    )
    print(f"SFT {c} done: {sp} (${usd:.2f})")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["rejected", "dpo", "dpo-smoke", "introspect", "sft", "all"])
    ap.add_argument("--c", required=True, choices=C.CONSTITUTIONS)
    a = ap.parse_args()
    if a.stage == "dpo-smoke":
        await dpo(a.c, limit_steps=2)
        return
    stages = ["rejected", "dpo", "introspect", "sft"] if a.stage == "all" else [a.stage]
    for s in stages:
        await globals()[s](a.c)


if __name__ == "__main__":
    asyncio.run(main())
