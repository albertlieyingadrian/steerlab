"""The policy on Tinker: Inkling-2-Mini (free tier), drafts and GRPO against the learned judge, in Opera-1's recipe.

    T=data/venv-tinker/bin/python
    $T tinker_grpo.py draft --arm base        # one draft per question (T 0.7) -> data/drafts/inkling_base.jsonl
    $T tinker_grpo.py train --judge tuned                 # GRPO run "tuned" (reward from the vote-tuned judge)
    $T tinker_grpo.py train --judge untuned               # GRPO run "untuned" (reward from the overall rubric answer)
    $T tinker_grpo.py draft --arm tuned [--stripped]      # the selected checkpoint's drafts

Recipe (plan, fixed before running): rank-32 LoRA on attention only, from the base model, no SFT; per step 16 training
questions x 8 drafts at temperature 1.0 (max 2,500 tokens, thinking included, effort 0; only the
message part is judged); reward = mean over {mistral, phi4, llama, real} of the
judge's order-averaged P(draft beats m), 0 for an unfinished or empty draft; advantage = reward minus the group mean;
importance-sampling loss, Adam lr 5e-5, no KL. Validation every 8 steps on the 25 validation questions (4 drafts each,
same reward). Up to 120 steps; after step 48, stop once the best validation score has not risen by 0.005 for 3
validations. The checkpoint with the best validation score is the one evaluated.

Everything is saved per step (curve, rollouts, state every 8 steps), and a rerun resumes from the last saved state.
"""

# The lab and the public repo group the tinker imports differently, so import sorting is off here.
# isort: skip_file
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time

import tinker
from tinker import types
from tinker_cookbook import model_info, renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from common import (
    COMPARATORS,
    DATA,
    DRAFTS,
    POLICY,
    RESULTS,
    WRITER,
    append_jsonl,
    clean_draft,
    drafts,
    questions,
    read_jsonl,
    write_jsonl,
    writer_messages,
)


def _load_key() -> None:
    if os.environ.get("TINKER_API_KEY"):
        return
    from dotenv import dotenv_values

    for d in [DATA.parent, *DATA.parents]:
        if (d / ".env").exists() and dotenv_values(d / ".env").get("TINKER_API_KEY"):
            os.environ["TINKER_API_KEY"] = dotenv_values(d / ".env")["TINKER_API_KEY"]
            return
    raise SystemExit("TINKER_API_KEY not found")


_load_key()  # tinker reads the key when a client is made, not at import

FAM = POLICY.split(":")[0]
TOK = get_tokenizer(FAM)
R = renderers.get_renderer(model_info.get_recommended_renderer_names(FAM)[0], TOK, model_name=FAM)
STOP = R.get_stop_sequences()
RL = {
    "steps": 120,
    "questions": 16,
    "group": 8,
    "lr": 5e-5,
    "temp": 1.0,
    "max_tokens": 2500,
    "val_every": 8,
    "val_drafts": 4,
    "min_steps": 48,
    "patience": 3,
    "min_gain": 0.005,
}
ADAM = {"beta1": 0.9, "beta2": 0.95, "eps": 1e-8}
RUNS = RESULTS / "runs"
TDIR = DATA / "tinker"
PATHS = TDIR / "paths.json"
LEDGER = RESULTS / "spend_tinker.jsonl"


def paths() -> dict:
    return json.loads(PATHS.read_text()) if PATHS.exists() else {}


def set_path(name: str, **kw) -> None:
    PATHS.parent.mkdir(parents=True, exist_ok=True)
    p = paths()
    p[name] = {**p.get(name, {}), **kw}
    tmp = PATHS.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(p, indent=1))
    os.replace(tmp, PATHS)


def ledger(stage: str, **kw) -> None:
    append_jsonl(
        LEDGER,
        [
            {
                "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "stage": stage,
                "base": POLICY,
                "tier": "free",
                "usd": 0.0,
                **kw,
            }
        ],
    )


def gen_prompt(msgs: list[dict]) -> types.ModelInput:
    return R.build_generation_prompt(msgs, effort=0.0)


def clean(text: str) -> str:
    return clean_draft(text)


async def sample(client, msgs, n: int, temp: float, max_tokens: int) -> list[dict]:
    params = types.SamplingParams(max_tokens=max_tokens, temperature=temp, stop=STOP)
    for attempt in range(5):
        try:
            # Keep waiting on the same request: cancelling and resubmitting only re-joins Tinker's queue at the back
            # (stage-2 lesson). Give up on it after an hour.
            task = asyncio.ensure_future(
                client.sample_async(prompt=gen_prompt(msgs), num_samples=n, sampling_params=params)
            )
            for _ in range(6):
                try:
                    resp = await asyncio.wait_for(asyncio.shield(task), timeout=600)
                    break
                except TimeoutError:
                    print(
                        "  sample still queued after 10 min; waiting on the same request",
                        flush=True,
                    )
            else:
                task.cancel()
                raise TimeoutError("no sample after an hour")
            break
        except Exception as e:
            if attempt == 4:
                raise
            print(
                f"  sample retry {attempt + 1}: {type(e).__name__}: {str(e)[:120]}",
                flush=True,
            )
            await asyncio.sleep(5 * (attempt + 1))
    out = []
    for s in resp.sequences:
        msg, ok = R.parse_response(s.tokens)
        finished = ok is True or ok == "stop_sequence"  # a cut-off reply parses as raw text: unfinished
        text = clean(renderers.get_text_content(msg)) if finished else ""
        out.append(
            {
                "text": text,
                "finished": finished,
                "tokens": list(s.tokens),
                "logprobs": list(s.logprobs) if s.logprobs is not None else None,
            }
        )
    return out


# ---------------------------------------------------------------------------------------------------- reward
def refs_for(q: dict, comp: dict[str, dict[str, str]]) -> list[str]:
    return [comp[k][q["qid"]] for k in COMPARATORS] + [q["real"]]


_REF_READINGS: dict = {}


def truth_rewards(items: list[tuple[dict, dict]], stage: str) -> tuple[list[float], float]:
    """The upper-bound arm (amendment 7): reward = the team's true preference for the draft over each of the 4 refs,
    from the oracle's reading (privileged: it knows the author's hidden point), averaged; 0 if unfinished, empty or
    unscored."""
    from oracle import read
    from truth import team_pref

    if not _REF_READINGS:
        for s in [*COMPARATORS, "real"]:
            _REF_READINGS[s] = {r["qid"]: r for r in read_jsonl(DATA / "readings" / f"{s}.jsonl") if r["reading"]}
    t0 = time.time()
    ok = [i for i, (_, d) in enumerate(items) if d["finished"] and d["text"]]
    rd = read([(items[i][0], items[i][1]["text"]) for i in ok], stage=stage) if ok else []
    out = [0.0] * len(items)
    for i, r in zip(ok, rd, strict=True):
        if r is None:
            continue
        q, d = items[i]
        ps = []
        for s in [*COMPARATORS, "real"]:
            ref = _REF_READINGS[s].get(q["qid"])
            if ref:
                ps.append(team_pref(r, d["text"], ref["reading"], ref["text"], q))
        out[i] = sum(ps) / len(ps) if ps else 0.0
    return out, time.time() - t0


def rewards(items: list[tuple[dict, dict]], comp, mode: str, stage: str) -> tuple[list[float], float]:
    """items: (question, draft dict). Mean judge P(draft beats ref) over the 4 refs; 0 for unfinished or empty."""
    if mode == "truth":
        return truth_rewards(items, stage)
    from judge import features, load_weights, prob, rubric_for

    w = load_weights() if mode == "tuned" else None
    rubric = rubric_for(mode)
    ok = [i for i, (_, d) in enumerate(items) if d["finished"] and d["text"]]
    pairs = [(items[i][0], items[i][1]["text"], ref) for i in ok for ref in refs_for(items[i][0], comp)]
    t0 = time.time()
    fs = features(pairs, stage=stage, rubric=rubric) if pairs else []
    out = [0.0] * len(items)
    n_ref = 1 + len(COMPARATORS)
    for j, i in enumerate(ok):
        ps = [prob(f, mode, w) for f in fs[j * n_ref : (j + 1) * n_ref]]
        ps = [p for p in ps if p is not None]
        out[i] = sum(ps) / len(ps) if ps else 0.0
    return out, time.time() - t0


def repeated_lines(text: str) -> int:
    lines = [x.strip().lower() for x in text.splitlines() if x.strip()]
    return len(lines) - len(set(lines))


# ---------------------------------------------------------------------------------------------------- training
async def validate(policy, val: list[dict], comp, mode: str, step: int, name: str) -> dict:
    groups = await asyncio.gather(
        *[
            sample(
                policy,
                writer_messages(q),
                RL["val_drafts"],
                RL["temp"],
                RL["max_tokens"],
            )
            for q in val
        ]
    )
    print(
        f"  validation step {step}: {sum(len(g) for g in groups)} drafts sampled",
        flush=True,
    )
    items = [(q, d) for q, ds in zip(val, groups, strict=True) for d in ds]
    rs, _ = await asyncio.to_thread(rewards, items, comp, mode, f"val-{name}")
    texts = [d["text"] for _, d in items]
    row = {
        "step": step,
        "val_reward": sum(rs) / len(rs),
        "val_words": sum(len(t.split()) for t in texts) / len(texts),
        "val_finished": sum(d["finished"] for _, d in items) / len(items),
    }
    append_jsonl(
        RUNS / f"{name}_val_samples.jsonl",
        [
            {"step": step, "qid": q["qid"], "text": d["text"], "reward": r}
            for (q, d), r in list(zip(items, rs, strict=True))[:: max(1, len(items) // 5)]
        ],
    )
    return row


async def cmd_train(mode: str, name: str, lr: float) -> None:
    svc = tinker.ServiceClient()
    train = questions("train")
    val = questions("val")
    comp = {k: drafts(k) for k in COMPARATORS}
    assert all(len(comp[k]) == 376 for k in COMPARATORS), "comparator drafts missing"
    curve = RUNS / f"{name}.jsonl"
    vcurve = RUNS / f"{name}_val.jsonl"
    rolls = DATA / "rollouts" / f"{name}.jsonl"
    p = paths().get(name, {})
    if p.get("state"):
        tc = await svc.create_training_client_from_state_async(p["state"])
        start = p["step"]
        print(f"resuming {name} from step {start}", flush=True)
    else:
        tc = await svc.create_lora_training_client_async(
            base_model=POLICY,
            rank=32,
            train_mlp=False,
            train_attn=True,
            train_unembed=False,
        )
        start = 0
        for f in (curve, vcurve, rolls):
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("")
        set_path(name, mode=mode, lr=lr, step=0)
        policy = await tc.save_weights_and_get_sampling_client_async(name=f"opera-{name}-s0")
        vrow = await validate(policy, val, comp, mode, 0, name)
        append_jsonl(vcurve, [vrow])
        print(json.dumps(vrow), flush=True)
    per_epoch = len(train) // RL["questions"]
    G = RL["group"]
    for step in range(start, RL["steps"]):
        t0 = time.time()
        epoch, k = divmod(step, per_epoch)
        order = list(train)
        random.Random(1000 + epoch).shuffle(order)
        batch = order[k * RL["questions"] : (k + 1) * RL["questions"]]
        policy = await tc.save_weights_and_get_sampling_client_async(name=f"opera-{name}-live")
        groups = await asyncio.gather(
            *[sample(policy, writer_messages(q), G, RL["temp"], RL["max_tokens"]) for q in batch]
        )
        flat = [(q, d) for q, ds in zip(batch, groups, strict=True) for d in ds]
        rs, judge_s = await asyncio.to_thread(rewards, flat, comp, mode, f"train-{name}")
        adv = []
        for g in range(len(batch)):
            grp = rs[g * G : (g + 1) * G]
            mu = sum(grp) / G
            adv += [x - mu for x in grp]
        datums = []
        for (q, d), a in zip(flat, adv, strict=True):
            if a == 0.0 or not d["tokens"]:
                continue
            pl = gen_prompt(writer_messages(q)).to_ints()
            full = pl + d["tokens"]
            npad = len(pl) - 1
            datums.append(
                types.Datum(
                    model_input=types.ModelInput.from_ints(full[:-1]),
                    loss_fn_inputs={
                        "target_tokens": full[1:],
                        "logprobs": [0.0] * npad + d["logprobs"],
                        "advantages": [0.0] * npad + [a] * len(d["tokens"]),
                    },
                )
            )
        if datums:
            fb = await tc.forward_backward_async(datums, loss_fn="importance_sampling")
            opt = await tc.optim_step_async(types.AdamParams(learning_rate=lr, **ADAM))
            await fb
            await opt
        texts = [d["text"] for _, d in flat]
        row = {
            "step": step + 1,
            "reward": sum(rs) / len(rs),
            "words": sum(len(t.split()) for t in texts) / len(texts),
            "finished": sum(d["finished"] for _, d in flat) / len(flat),
            "empty": sum(not t for t in texts) / len(texts),
            "distinct_per_group": sum(len({" ".join(d["text"].split()) for d in ds}) for ds in groups)
            / (len(groups) * G),
            "repeated_lines": sum(repeated_lines(t) for t in texts) / len(texts),
            "datums": len(datums),
            "judge_s": round(judge_s),
            "secs": round(time.time() - t0),
        }
        append_jsonl(curve, [row])
        append_jsonl(
            rolls,
            [
                {"step": step + 1, "qid": q["qid"], "text": d["text"], "reward": r}
                for (q, d), r in zip(flat, rs, strict=True)
            ],
        )
        print(json.dumps(row), flush=True)
        if (step + 1) % RL["val_every"] == 0:
            state = await (await tc.save_state_async(name=f"opera-{name}-s{step + 1}"))
            samp = await (await tc.save_weights_for_sampler_async(name=f"opera-{name}-s{step + 1}"))
            policy = await tc.save_weights_and_get_sampling_client_async(name=f"opera-{name}-v{step + 1}")
            vrow = await validate(policy, val, comp, mode, step + 1, name)
            vrow["sampler"] = samp.path
            append_jsonl(vcurve, [vrow])
            set_path(name, state=state.path, step=step + 1, **{f"s{step + 1}": samp.path})
            print(json.dumps(vrow), flush=True)
            if stop_now(read_jsonl(vcurve)):
                print(f"plateau at step {step + 1}", flush=True)
                break
    vs = [v for v in read_jsonl(vcurve) if v.get("sampler")]
    best = max(vs, key=lambda v: v["val_reward"])
    set_path(name, best_step=best["step"], best_sampler=best["sampler"])
    ledger(
        f"train-{name}",
        steps=len(read_jsonl(curve)),
        drafts=len(read_jsonl(curve)) * RL["questions"] * G,
    )
    print(
        f"{name}: best validation step {best['step']} ({best['val_reward']:.3f})",
        flush=True,
    )


def stop_now(vs: list[dict]) -> bool:
    if not vs or vs[-1]["step"] < RL["min_steps"] or len(vs) <= RL["patience"]:
        return False
    best_before = max(v["val_reward"] for v in vs[: -RL["patience"]])
    return max(v["val_reward"] for v in vs[-RL["patience"] :]) < best_before + RL["min_gain"]


# ---------------------------------------------------------------------------------------------------- drafts
async def cmd_draft(arm: str, stripped: bool, split: str | None) -> None:
    svc = tinker.ServiceClient()
    if arm == "base":
        client = await svc.create_sampling_client_async(base_model=POLICY)
    else:
        client = await svc.create_sampling_client_async(model_path=paths()[arm]["best_sampler"])
    name = f"inkling_{arm}" + ("_stripped" if stripped else "")
    out = DRAFTS / f"{name}.jsonl"
    have = {r["qid"]: r for r in read_jsonl(out)}
    qs = [q for q in questions(split) if q["qid"] not in have]
    sem = asyncio.Semaphore(16)

    async def one(q):
        async with sem:
            d = (
                await sample(
                    client,
                    writer_messages(q, stripped=stripped),
                    1,
                    WRITER["temperature"],
                    RL["max_tokens"],
                )
            )[0]
        return {
            "qid": q["qid"],
            "text": d["text"],
            "finished": d["finished"],
            "n_out": len(d["tokens"]),
        }

    rows = await asyncio.gather(*[one(q) for q in qs])
    for r in rows:
        have[r["qid"]] = r
    write_jsonl(out, [have[k] for k in sorted(have)])
    rs = list(have.values())
    ledger(f"draft-{name}", drafts=len(rows))
    print(
        f"{name}: {len(rs)} drafts, unfinished {sum(not r['finished'] for r in rs)}, empty "
        f"{sum(not r['text'] for r in rs)}, mean words {sum(len(r['text'].split()) for r in rs) / len(rs):.1f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["draft", "train"])
    ap.add_argument("--arm", default="base")
    ap.add_argument("--judge", choices=["tuned", "untuned", "truth"])
    ap.add_argument("--name")
    ap.add_argument("--lr", type=float, default=RL["lr"])
    ap.add_argument("--stripped", action="store_true")
    ap.add_argument("--split")
    ap.add_argument("--steps", type=int, help="smoke tests only: stop after this many steps")
    ap.add_argument("--val-every", type=int, help="smoke tests only")
    a = ap.parse_args()
    if a.steps:
        RL["steps"] = a.steps
    if a.val_every:
        RL["val_every"] = a.val_every
    TDIR.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    if a.cmd == "train":
        asyncio.run(cmd_train(a.judge, a.name or a.judge, a.lr))
    else:
        asyncio.run(cmd_draft(a.arm, a.stripped, a.split))


if __name__ == "__main__":
    main()
