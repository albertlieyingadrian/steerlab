"""Every Inkling-2-Mini step on Tinker's free tier: SFT, ReST mining and selection, joint SFT, RL, and eval drafts.

Runs in its own environment (`requirements-tinker.txt`; tinker 0.41, tinker-cookbook 0.7.1):

    data/venv-tinker/bin/python tinker_runs.py sft                    # arm 5a: their stage 1 on the 619 tweets
    data/venv-tinker/bin/python tinker_runs.py mine                   # 260 sparks x 8 drafts from 5a, gated and scored
    data/venv-tinker/bin/python tinker_runs.py select                 # winners for rest, rest_ours, rest_random
    data/venv-tinker/bin/python tinker_runs.py joint --arm rest       # stage 3, fresh LoRA (+ rest_ours, rest_random)
    data/venv-tinker/bin/python tinker_runs.py rl --arm rl            # RL vs their ensemble (rl_shuffled: permuted)
    data/venv-tinker/bin/python tinker_runs.py eval --arm theirs      # 71 eval sparks x 4 drafts -> data/drafts/

Every setting below is the pre-registered plan's. Samples with n > 1 are drawn unseeded.
The key is read from the lab's .env into the environment and never printed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time
from pathlib import Path

from common import (
    BASE_MAX_TOKENS,
    DATA,
    DRAFTS,
    EVAL_MAX_TOKENS,
    EVAL_SAMPLES,
    EVAL_TEMP,
    FREE_MINI,
    HERE,
    LOGIC_SYSTEM,
    RESULTS,
    THEIR_CKPT,
    WRITER_SYSTEM,
    extract_json_object,
    gate,
    mine_sparks,
    read_jsonl,
    write_jsonl,
    writer_eval,
    writer_train,
)


def _load_key() -> None:
    if os.environ.get("TINKER_API_KEY"):
        return
    from dotenv import dotenv_values

    for d in [HERE, *HERE.parents]:
        if (d / ".env").exists() and dotenv_values(d / ".env").get("TINKER_API_KEY"):
            os.environ["TINKER_API_KEY"] = dotenv_values(d / ".env")["TINKER_API_KEY"]
            return
    raise SystemExit("TINKER_API_KEY not found")


_load_key()
import tinker
from tinker import types
from tinker_cookbook import model_info, renderers
from tinker_cookbook.supervised.common import datum_from_model_input_weights
from tinker_cookbook.tokenizer_utils import get_tokenizer

TDIR = DATA / "tinker"
PATHS = TDIR / "paths.json"
MINE = DATA / "mine"
LEDGER = RESULTS / "spend_tinker.jsonl"
RUNS = RESULTS / "runs"
FAM = FREE_MINI.split(":")[0]
TOK = get_tokenizer(FAM)
R = renderers.get_renderer(model_info.get_recommended_renderer_names(FAM)[0], TOK, model_name=FAM)
STOP = R.get_stop_sequences()
SFT = {"epochs": 3, "batch": 16, "lr": 9e-5, "rank": 32, "seed": 2026}
JOINT = {"epochs": 3, "batch": 24, "lr": 9e-5}
MINE_CFG = {"n": 8, "temp": 0.76, "max_tokens": 240, "min_p_human": 0.55, "top": 3}
RL = {
    "steps": 39,
    "eval_steps": (13, 39),
    "sparks_per_step": 20,
    "group": 8,
    "lr": 4e-5,
    "kl": 0.05,
    "temp": 1.0,
    "max_tokens": 240,
}
ADAM = {"beta1": 0.9, "beta2": 0.95, "eps": 1e-8}


# ---------------------------------------------------------------------------------------------------- bookkeeping
def paths() -> dict:
    return json.loads(PATHS.read_text()) if PATHS.exists() else {}


def set_path(name: str, **kw) -> None:
    """Read-modify-write of paths.json under a lock (RL and joint runs finish concurrently)."""
    import fcntl

    PATHS.parent.mkdir(parents=True, exist_ok=True)
    with (TDIR / "paths.lock").open("w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        p = paths()
        p[name] = {**p.get(name, {}), **kw}
        tmp = PATHS.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(p, indent=1))
        os.replace(tmp, PATHS)
        fcntl.flock(fh, fcntl.LOCK_UN)


def ledger(stage: str, **kw) -> None:
    """Tinker's free tier bills nothing for this base; each stage still gets a row with its token counts."""
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as fh:
        fh.write(
            json.dumps(
                {
                    "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "stage": stage,
                    "base": FREE_MINI,
                    "tier": "free",
                    "usd": 0.0,
                    **kw,
                }
            )
            + "\n"
        )


def prompt(user: str, system: str = WRITER_SYSTEM) -> types.ModelInput:
    return R.build_generation_prompt(
        [{"role": "system", "content": system}, {"role": "user", "content": user}], effort=0.0
    )


def sft_datum(user: str, target: str):
    import torch

    msgs = [
        {"role": "system", "content": WRITER_SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": target},
    ]
    mi, w = R.build_supervised_example(msgs, effort=0.0)
    if not isinstance(w, torch.Tensor):
        w = torch.tensor(w, dtype=torch.float32)
    return datum_from_model_input_weights(mi, w)


def parse(tokens: list[int]) -> tuple[str, bool]:
    msg, ok = R.parse_response(tokens)
    text = renderers.get_text_content(msg).strip() if ok else ""
    return text, bool(ok)


async def sample(client, user: str, n: int, temp: float, max_tokens: int, system: str = WRITER_SYSTEM) -> list[dict]:
    resp = await client.sample_async(
        prompt=prompt(user, system),
        num_samples=n,
        sampling_params=types.SamplingParams(max_tokens=max_tokens, temperature=temp, stop=STOP),
    )
    out = []
    for s in resp.sequences:
        text, ok = parse(s.tokens)
        out.append(
            {
                "text": text,
                "finished": ok,
                "n_tokens": len(s.tokens),
                "tokens": list(s.tokens),
                "logprobs": list(s.logprobs) if s.logprobs is not None else None,
            }
        )
    return out


async def train_sft(tc, datums: list, epochs: int, batch: int, lr: float, rng: random.Random, tag: str) -> int:
    steps = 0
    for ep in range(1, epochs + 1):
        t0 = time.time()
        idx = list(range(len(datums)))
        rng.shuffle(idx)
        lr_now = lr * max(0.25, 1.0 - (ep - 1) / epochs)
        losses = []
        for s in range(0, len(idx), batch):
            fb = await tc.forward_backward_async([datums[i] for i in idx[s : s + batch]], loss_fn="cross_entropy")
            opt = await tc.optim_step_async(types.AdamParams(learning_rate=lr_now, **ADAM))
            res = await fb
            await opt
            m = getattr(res, "metrics", {}) or {}
            if "loss:sum" in m:
                losses.append(m["loss:sum"])
            steps += 1
        print(
            f"[{tag} ep {ep}/{epochs}] n={len(datums)} lr={lr_now:.2e} steps={steps} "
            f"loss_sum={sum(losses) / max(len(losses), 1):.2f} secs={time.time() - t0:.0f}",
            flush=True,
        )
    return steps


# ---------------------------------------------------------------------------------------------------- stages
async def cmd_sft() -> None:
    svc = tinker.ServiceClient()
    train = writer_train()
    datums = [sft_datum(r["prompt"], r["target_tweet"]) for r in train]
    tc = await svc.create_lora_training_client_async(base_model=FREE_MINI, rank=SFT["rank"])
    steps = await train_sft(tc, datums, SFT["epochs"], SFT["batch"], SFT["lr"], random.Random(SFT["seed"]), "sft")
    samp = await (await tc.save_weights_for_sampler_async(name="ep6-sft"))
    state = await (await tc.save_state_async(name="ep6-sft-state"))
    set_path("sft", sampler=samp.path, state=state.path)
    ntok = sum(d.model_input.length for d in datums) * SFT["epochs"]
    ledger("sft", steps=steps, train_tokens=ntok)
    print("sft saved", samp.path, state.path)


async def logic_ok(base, rec: dict, draft: str, sem) -> bool:
    """Their logic and faithfulness gate: base Inkling, effort 0, temperature 0, 640 tokens, strict JSON."""
    user = f"Input:\n{rec['prompt']}\n\nDraft:\n{draft}\n\nReturn JSON."
    async with sem:
        out = await sample(base, user, 1, 0.0, 640, system=LOGIC_SYSTEM)
    obj = extract_json_object(out[0]["text"]) or {}
    return bool(obj.get("makes_sense") is True and obj.get("faithful") is True)


async def cmd_mine() -> None:
    svc = tinker.ServiceClient()
    sft = await svc.create_sampling_client_async(model_path=paths()["sft"]["sampler"])
    sparks = mine_sparks()
    sem = asyncio.Semaphore(12)

    async def one(rec):
        async with sem:
            outs = await sample(sft, rec["prompt"], MINE_CFG["n"], MINE_CFG["temp"], MINE_CFG["max_tokens"])
        rows, seen = [], set()
        for k, o in enumerate(outs):
            norm = " ".join(o["text"].lower().split())
            dup = (not o["text"]) or norm in seen
            seen.add(norm)
            g = gate(o["text"], rec)
            rows.append(
                {
                    "sid": rec["id"],
                    "k": k,
                    "text": o["text"],
                    "finished": o["finished"],
                    "n_tokens": o["n_tokens"],
                    "dup": dup,
                    **g,
                    "clean": g["gate_ok"] and not dup,
                }
            )
        return rows

    t0 = time.time()
    rows = [r for rs in await asyncio.gather(*[one(r) for r in sparks]) for r in rs]
    write_jsonl(MINE / "drafts.jsonl", rows)
    ledger("mine", drafts=len(rows), sample_tokens=sum(r["n_tokens"] for r in rows))
    print(f"mined {len(rows)} drafts, {sum(r['clean'] for r in rows)} gate-clean, {time.time() - t0:.0f}s")
    import rulers  # scores every clean draft with both reward detectors (cached; counted as detector queries)

    clean = [r["text"] for r in rows if r["clean"]]
    await asyncio.to_thread(rulers.score_all, clean, ["ens", "ours"])
    print(f"scored {len(clean)} clean drafts with ens and ours")


async def cmd_select() -> None:
    import rulers

    rows = read_jsonl(MINE / "drafts.jsonl")
    sparks = {r["id"]: r for r in mine_sparks()}
    clean = [r for r in rows if r["clean"]]
    sc = await asyncio.to_thread(rulers.score_all, [r["text"] for r in clean], ["ens", "ours"])
    for r, e, o in zip(clean, sc["ens"], sc["ours"], strict=True):
        r["ens"], r["ours"] = e, o
    n_pass = sum(r["ens"] >= MINE_CFG["min_p_human"] for r in clean)
    ours_sorted = sorted((r["ours"] for r in clean), reverse=True)
    t_ours = ours_sorted[n_pass - 1]  # the cut on our detector that keeps the same number of clean drafts
    svc = tinker.ServiceClient()
    base = await svc.create_sampling_client_async(base_model=FREE_MINI)
    sem = asyncio.Semaphore(16)
    stats, winners = {}, {}

    async def pick(key: str, cut: float, rec: dict, items: list[dict]):
        top = sorted([x for x in items if x[key] >= cut], key=lambda x: -x[key])[: MINE_CFG["top"]]
        oks = await asyncio.gather(*[logic_ok(base, rec, x["text"], sem) for x in top])
        good = [x for x, ok in zip(top, oks, strict=True) if ok]
        return (max(good, key=lambda x: x[key]) if good else None), len(top) - len(good), len(top)

    by_spark: dict[str, list[dict]] = {}
    for r in clean:
        by_spark.setdefault(r["sid"], []).append(r)
    for arm, key, cut in [("rest", "ens", MINE_CFG["min_p_human"]), ("rest_ours", "ours", t_ours)]:
        res = await asyncio.gather(*[pick(key, cut, sparks[sid], items) for sid, items in by_spark.items()])
        w = [
            {
                "sid": sid,
                "prompt": sparks[sid]["prompt"],
                "target": x["text"],
                "score": x[key],
                "ens": x["ens"],
                "ours": x["ours"],
            }
            for sid, (x, _, _) in zip(by_spark, res, strict=True)
            if x is not None
        ]
        winners[arm] = w
        stats[arm] = {
            "detector": key,
            "cut": cut,
            "passing": sum(r[key] >= cut for r in clean),
            "logic_checked": sum(t for _, _, t in res),
            "logic_rejected": sum(rj for _, rj, _ in res),
            "winners": len(w),
            "mean_score": sum(x["score"] for x in w) / max(len(w), 1),
        }
        print(arm, stats[arm], flush=True)
    # Control: the same number of winners as `rest`, on the same sparks, drawn at random among clean drafts
    # that pass the logic gate (seed 0).
    rng = random.Random(0)
    rand, checked, rejected = [], 0, 0
    for sid in [w["sid"] for w in winners["rest"]]:
        items = list(by_spark[sid])
        rng.shuffle(items)
        for x in items:
            checked += 1
            if await logic_ok(base, sparks[sid], x["text"], sem):
                rand.append(
                    {
                        "sid": sid,
                        "prompt": sparks[sid]["prompt"],
                        "target": x["text"],
                        "score": None,
                        "ens": x["ens"],
                        "ours": x["ours"],
                    }
                )
                break
            rejected += 1
    winners["rest_random"] = rand
    stats["rest_random"] = {
        "detector": None,
        "logic_checked": checked,
        "logic_rejected": rejected,
        "winners": len(rand),
    }
    stats["_mining"] = {
        "sparks": len(sparks),
        "drafts": len(rows),
        "clean": len(clean),
        "dups": sum(r["dup"] for r in rows),
        "ens_ge_055": n_pass,
    }
    for arm, w in winners.items():
        write_jsonl(MINE / f"winners_{arm}.jsonl", w)
    (RESULTS / "rest_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    ledger("select-logic-gate", logic_calls=sum(s.get("logic_checked", 0) for s in stats.values()))


async def cmd_joint(arm: str) -> None:
    svc = tinker.ServiceClient()
    gold = [sft_datum(r["prompt"], r["target_tweet"]) for r in writer_train()]
    win = [sft_datum(w["prompt"], w["target"]) for w in read_jsonl(MINE / f"winners_{arm}.jsonl")]
    datums = gold + win + win
    tc = await svc.create_lora_training_client_async(base_model=FREE_MINI, rank=SFT["rank"])
    steps = await train_sft(
        tc, datums, JOINT["epochs"], JOINT["batch"], JOINT["lr"], random.Random(SFT["seed"]), f"joint-{arm}"
    )
    samp = await (await tc.save_weights_for_sampler_async(name=f"ep6-{arm}"))
    set_path(arm, sampler=samp.path, n_winners=len(win), n_datums=len(datums))
    ledger(f"joint-{arm}", steps=steps, train_tokens=sum(d.model_input.length for d in datums) * JOINT["epochs"])
    print(arm, samp.path)


def o_ok(o: dict) -> bool:
    return bool(o["finished"] and o["text"])


async def cmd_rl(arm: str) -> None:
    """RL from the SFT state: per step 20 sparks x 8 drafts at T 1.0; reward = their ensemble's p_human when the draft
    passes their gate, else 0 (rl_shuffled: rewards permuted across the step's 160 drafts); advantage = reward minus
    the group mean; KL penalty to the SFT policy folded into per-token advantages (coef * (batch mean - token diff),
    tinker-cookbook's form); importance-sampling loss; lr 4e-5 constant."""
    import rulers

    shuffled = arm == "rl_shuffled"
    svc = tinker.ServiceClient()
    p = paths()["sft"]
    tc = await svc.create_training_client_from_state_async(p["state"])
    ref = await svc.create_sampling_client_async(model_path=p["sampler"])
    sparks = mine_sparks()
    rng = random.Random(1 if shuffled else 0)
    curve_path = RUNS / f"{arm}.jsonl"
    curve_path.parent.mkdir(parents=True, exist_ok=True)
    curve_path.write_text("")
    roll_path = DATA / "rl" / f"{arm}.jsonl"
    roll_path.parent.mkdir(parents=True, exist_ok=True)
    roll_path.write_text("")
    per_pass = len(sparks) // RL["sparks_per_step"]
    order = list(sparks)
    queries = 0
    G = RL["group"]
    for step in range(RL["steps"]):
        t0 = time.time()
        if step % per_pass == 0 and step > 0:
            order = list(sparks)
            random.Random(100 + step // per_pass).shuffle(order)
        i0 = (step % per_pass) * RL["sparks_per_step"]
        batch = order[i0 : i0 + RL["sparks_per_step"]]
        policy = await tc.save_weights_and_get_sampling_client_async(name=f"ep6-{arm}-live")
        groups = await asyncio.gather(*[sample(policy, r["prompt"], G, RL["temp"], RL["max_tokens"]) for r in batch])
        flat = [(r, o) for r, outs in zip(batch, groups, strict=True) for o in outs]
        gates = [gate(o["text"], r) for r, o in flat]
        ok_idx = [i for i, g in enumerate(gates) if g["gate_ok"] and o_ok(flat[i][1])]
        ok_texts = [flat[i][1]["text"] for i in ok_idx]
        ens = (await asyncio.to_thread(rulers.score_all, ok_texts, ["ens"]))["ens"] if ok_idx else []
        queries += len(ok_idx)
        reward = [0.0] * len(flat)
        for i, e in zip(ok_idx, ens, strict=True):
            reward[i] = e
        used = list(reward)
        if shuffled:
            rng.shuffle(used)
        adv = []
        for g in range(len(batch)):
            rs = used[g * G : (g + 1) * G]
            mu = sum(rs) / G
            adv += [x - mu for x in rs]
        # KL to the SFT policy, on the sampled tokens
        fulls, pls = [], []
        for r, o in flat:
            pl = prompt(r["prompt"]).to_ints()
            pls.append(len(pl))
            fulls.append(pl + o["tokens"])
        ref_lps = await asyncio.gather(*[ref.compute_logprobs_async(types.ModelInput.from_ints(f)) for f in fulls])
        diffs = []
        for (_, o), pl, rl in zip(flat, pls, ref_lps, strict=True):
            ref_c = [x if x is not None else 0.0 for x in rl[pl:]]
            diffs.append([a - b for a, b in zip(o["logprobs"], ref_c, strict=True)])
        n_tok = sum(len(d) for d in diffs)
        avg = sum(sum(d) for d in diffs) / max(n_tok, 1)
        datums = []
        for (_, o), f, pl, a, d in zip(flat, fulls, pls, adv, diffs, strict=True):
            npad = pl - 1
            datums.append(
                types.Datum(
                    model_input=types.ModelInput.from_ints(f[:-1]),
                    loss_fn_inputs={
                        "target_tokens": f[1:],
                        "logprobs": [0.0] * npad + list(o["logprobs"]),
                        "advantages": [0.0] * npad + [a + RL["kl"] * (avg - x) for x in d],
                    },
                )
            )
        fb = await tc.forward_backward_async(datums, loss_fn="importance_sampling")
        opt = await tc.optim_step_async(types.AdamParams(learning_rate=RL["lr"], **ADAM))
        await fb
        await opt
        texts = [o["text"] for _, o in flat]
        row = {
            "step": step + 1,
            "reward": sum(reward) / len(reward),
            "reward_used": sum(used) / len(used),
            "gate_ok": len(ok_idx) / len(flat),
            "ens_on_ok": sum(ens) / max(len(ens), 1),
            "kl_sample_minus_ref": avg,
            "mean_chars": sum(len(t) for t in texts) / len(texts),
            "finished": sum(o["finished"] for _, o in flat) / len(flat),
            "distinct_per_group": sum(len({" ".join(o["text"].split()) for o in outs}) for outs in groups)
            / (len(groups) * G),
            "queries": queries,
            "secs": round(time.time() - t0),
        }
        with curve_path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        with roll_path.open("a") as fh:
            for (r, o), rw in zip(flat, reward, strict=True):
                fh.write(json.dumps({"step": step + 1, "sid": r["id"], "text": o["text"], "reward": rw}) + "\n")
        print(json.dumps(row), flush=True)
        if step + 1 in RL["eval_steps"]:
            samp = await (await tc.save_weights_for_sampler_async(name=f"ep6-{arm}-s{step + 1}"))
            set_path(f"{arm}{step + 1}", sampler=samp.path, queries=queries)
    ledger(arm, steps=RL["steps"], drafts=RL["steps"] * RL["sparks_per_step"] * G, detector_queries=queries)


async def cmd_eval(arm: str) -> None:
    svc = tinker.ServiceClient()
    if arm == "theirs":
        client = await svc.create_sampling_client_async(model_path=THEIR_CKPT)
    elif arm == "base":
        client = await svc.create_sampling_client_async(base_model=FREE_MINI)
    else:
        client = await svc.create_sampling_client_async(model_path=paths()[arm]["sampler"])
    max_tokens = BASE_MAX_TOKENS if arm == "base" else EVAL_MAX_TOKENS
    sem = asyncio.Semaphore(12)

    async def one(rec):
        async with sem:
            outs = await sample(client, rec["prompt"], EVAL_SAMPLES, EVAL_TEMP, max_tokens)
        return [
            {"id": rec["id"], "sample": k, "text": o["text"], "finished": o["finished"], "n_tokens": o["n_tokens"]}
            for k, o in enumerate(outs)
        ]

    rows = [r for rs in await asyncio.gather(*[one(r) for r in writer_eval()]) for r in rs]
    write_jsonl(DRAFTS / f"{arm}.jsonl", rows)
    ledger(f"eval-{arm}", drafts=len(rows), sample_tokens=sum(r["n_tokens"] for r in rows))
    print(
        f"{arm}: {len(rows)} drafts, finished {sum(r['finished'] for r in rows)}, "
        f"empty {sum(not r['text'] for r in rows)}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sft", "mine", "select", "joint", "rl", "eval"])
    ap.add_argument("--arm", default="")
    a = ap.parse_args()
    fn = {"sft": cmd_sft, "mine": cmd_mine, "select": cmd_select}.get(a.cmd)
    if fn:
        asyncio.run(fn())
    elif a.cmd == "joint":
        asyncio.run(cmd_joint(a.arm))
    elif a.cmd == "rl":
        asyncio.run(cmd_rl(a.arm))
    else:
        asyncio.run(cmd_eval(a.arm))


if __name__ == "__main__":
    Path(TDIR).mkdir(parents=True, exist_ok=True)
    main()
