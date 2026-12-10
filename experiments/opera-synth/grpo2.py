"""Stage-2 GRPO and drafting, for either arm, with a reward from a vote-trained judge (rm_judge.py) or the arm's
team preference. Opera-1's recipe as in stage 1 (tinker_grpo.py, whose helpers this reuses): 16 training questions
x 8 drafts per step, reward = mean P(draft beats ref) over the 3 comparator drafts and the real message (both orders
for a judge), advantage = reward minus the group mean, rank-32 LoRA on attention, importance-sampling loss, no KL.

    T=data/venv-tinker/bin/python
    $T grpo2.py train --arm synth --reward rm:main --name s2-rm --lr 1e-4
    $T grpo2.py train --arm real --reward truth --name s2-truth
    $T grpo2.py draft --arm real --run base --split test          # untrained Inkling
    $T grpo2.py draft --arm real --run s2-rm --split test [--stripped]

Files: results/<arm>/runs/<name>.jsonl (per step), <name>_val.jsonl (every validation), data/<arm>/rollouts/,
data/<arm>/drafts/inkling_<run>.jsonl; checkpoints in data/tinker/paths.json under "<arm>/<name>".
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time

import arm_data
from common import (
    COMPARATORS,
    RESULTS,
    append_jsonl,
    read_jsonl,
    write_jsonl,
    writer_messages,
)
from tinker_grpo import (
    ADAM,
    POLICY,
    gen_prompt,
    ledger,
    paths,
    repeated_lines,
    sample,
    set_path,
    tinker,
    types,
)

CFG = {
    "steps": 120,
    "questions": 16,
    "group": 8,
    "temp": 1.0,
    "max_tokens": 2500,
    "val_every": 8,
    "val_drafts": 4,
    "min_steps": 48,
    "patience": 3,
    "min_gain": 0.005,
    "step0_repeats": 3,
}


def refs(A, q) -> list[tuple[str, str]]:
    return [(k, A.text(k, q["qid"])) for k in COMPARATORS] + [("real", q["real"])]


class Reward:
    """reward(items) -> per-draft reward in [0, 1]; items are (question, draft dict)."""

    def __init__(self, arm: str, spec: str):
        self.A = arm_data.load(arm)
        self.spec = spec
        self.client = None

    async def setup(self, svc):
        if self.spec.startswith("rm:"):
            rec = json.loads((RESULTS / self.A.name / f"rm_{self.spec[3:]}.json").read_text())
            self.client = await svc.create_sampling_client_async(model_path=rec["sampler"])

    async def __call__(self, items, stage: str) -> tuple[list[float], float]:
        t0 = time.time()
        ok = [i for i, (_, d) in enumerate(items) if d["finished"] and d["text"]]
        out = [0.0] * len(items)
        if self.spec.startswith("rm:"):
            import rm_judge

            pairs = [(items[i][0], items[i][1]["text"], t) for i in ok for _, t in refs(self.A, items[i][0])]
            ps = await rm_judge.probs(self.client, pairs, par=48) if pairs else []
            n = 1 + len(COMPARATORS)
            for j, i in enumerate(ok):
                out[i] = sum(ps[j * n : (j + 1) * n]) / n
        elif self.spec == "truth":
            from oracle import read
            from truth import team_pref

            rd = await asyncio.to_thread(read, [(items[i][0], items[i][1]["text"]) for i in ok], stage)
            for i, r in zip(ok, rd, strict=True):
                if r is None:
                    continue
                q, d = items[i]
                ps = []
                for k, _ in refs(self.A, q):
                    ref = self.A.reading(k, q["qid"])
                    if ref:
                        ps.append(
                            team_pref(
                                r,
                                d["text"],
                                ref["reading"],
                                ref["text"],
                                q,
                                self.A.voters,
                                self.A.voter_cards,
                            )
                        )
                out[i] = sum(ps) / len(ps) if ps else 0.0
        else:
            raise ValueError(self.spec)
        return out, time.time() - t0


async def validate(policy, A, reward, step: int, key: str, runs) -> dict:
    val = A.questions("val")
    groups = await asyncio.gather(
        *[
            sample(
                policy,
                writer_messages(q),
                CFG["val_drafts"],
                CFG["temp"],
                CFG["max_tokens"],
            )
            for q in val
        ]
    )
    items = [(q, d) for q, ds in zip(val, groups, strict=True) for d in ds]
    rs, _ = await reward(items, f"val-{key}")
    texts = [d["text"] for _, d in items]
    append_jsonl(
        runs / f"{key}_val_samples.jsonl",
        [
            {"step": step, "qid": q["qid"], "text": d["text"], "reward": r}
            for (q, d), r in list(zip(items, rs, strict=True))[::20]
        ],
    )
    return {
        "step": step,
        "val_reward": sum(rs) / len(rs),
        "val_words": sum(len(t.split()) for t in texts) / len(texts),
        "val_finished": sum(d["finished"] for _, d in items) / len(items),
    }


def stop_now(vs: list[dict], all_rows: list[dict]) -> bool:
    """Stage-1 rule: after min_steps, stop once the best validation has not risen by min_gain for `patience` checks
    (step 0's repeated validations count as one earlier check, at their mean)."""
    if not vs or vs[-1]["step"] < CFG["min_steps"] or len(vs) < CFG["patience"]:
        return False
    s0 = [v["val_reward"] for v in all_rows if v["step"] == 0]
    earlier = [v["val_reward"] for v in vs[: -CFG["patience"]]] + ([sum(s0) / len(s0)] if s0 else [])
    return max(v["val_reward"] for v in vs[-CFG["patience"] :]) < max(earlier) + CFG["min_gain"]


async def cmd_train(arm: str, spec: str, name: str, lr: float, steps: int) -> None:
    A = arm_data.load(arm)
    key = f"{arm}/{name}"
    runs = RESULTS / arm / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    curve, vcurve = runs / f"{name}.jsonl", runs / f"{name}_val.jsonl"
    rolls = A.dir / "rollouts" / f"{name}.jsonl"
    svc = tinker.ServiceClient()
    reward = Reward(arm, spec)
    await reward.setup(svc)
    train = A.questions("train")
    p = paths().get(key, {})
    if p.get("state"):
        tc = await svc.create_training_client_from_state_async(p["state"])
        start = p["step"]
        print(f"resuming {key} from step {start}", flush=True)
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
        set_path(key, arm=arm, reward=spec, lr=lr, step=0)
        policy = await tc.save_weights_and_get_sampling_client_async(name=f"opera2-{arm}-{name}-s0")
        for rep in range(CFG["step0_repeats"]):  # the noise of a validation score, for the GRPO bar
            vrow = await validate(policy, A, reward, 0, name, runs)
            vrow["repeat"] = rep
            append_jsonl(vcurve, [vrow])
            print(json.dumps(vrow), flush=True)
    per_epoch = len(train) // CFG["questions"]
    group = CFG["group"]
    for step in range(start, steps):
        t0 = time.time()
        epoch, k = divmod(step, per_epoch)
        order = list(train)
        random.Random(1000 + epoch).shuffle(order)
        batch = order[k * CFG["questions"] : (k + 1) * CFG["questions"]]
        policy = await tc.save_weights_and_get_sampling_client_async(name=f"opera2-{arm}-{name}-live")
        groups = await asyncio.gather(
            *[sample(policy, writer_messages(q), group, CFG["temp"], CFG["max_tokens"]) for q in batch]
        )
        flat = [(q, d) for q, ds in zip(batch, groups, strict=True) for d in ds]
        rs, judge_s = await reward(flat, f"train-{arm}-{name}")
        adv = []
        for g in range(len(batch)):
            grp = rs[g * group : (g + 1) * group]
            mu = sum(grp) / group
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
        distinct = sum(len({" ".join(d["text"].split()) for d in ds}) for ds in groups) / (len(groups) * group)
        row = {
            "step": step + 1,
            "reward": sum(rs) / len(rs),
            "words": sum(len(t.split()) for t in texts) / len(texts),
            "finished": sum(d["finished"] for _, d in flat) / len(flat),
            "empty": sum(not t for t in texts) / len(texts),
            "distinct_per_group": distinct,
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
        if (step + 1) % CFG["val_every"] == 0:
            state = await (await tc.save_state_async(name=f"opera2-{arm}-{name}-s{step + 1}"))
            samp = await (await tc.save_weights_for_sampler_async(name=f"opera2-{arm}-{name}-s{step + 1}"))
            policy = await tc.save_weights_and_get_sampling_client_async(name=f"opera2-{arm}-{name}-v{step + 1}")
            vrow = await validate(policy, A, reward, step + 1, name, runs)
            vrow["sampler"] = samp.path
            append_jsonl(vcurve, [vrow])
            set_path(key, state=state.path, step=step + 1, **{f"s{step + 1}": samp.path})
            print(json.dumps(vrow), flush=True)
            rows = read_jsonl(vcurve)
            if stop_now([v for v in rows if v["step"] > 0], rows):
                print(f"plateau at step {step + 1}", flush=True)
                break
    vs = [v for v in read_jsonl(vcurve) if v.get("sampler")]
    best = max(vs, key=lambda v: v["val_reward"])
    set_path(key, best_step=best["step"], best_sampler=best["sampler"])
    ledger(f"train2-{arm}-{name}", steps=len(read_jsonl(curve)))
    print(
        f"{key}: best validation step {best['step']} ({best['val_reward']:.3f})",
        flush=True,
    )


async def cmd_draft(
    arm: str,
    run: str,
    stripped: bool,
    split: str | None,
    checkpoint: str | None,
    temp: float = 0.7,
    tag: str = "",
) -> None:
    A = arm_data.load(arm)
    svc = tinker.ServiceClient()
    if run == "base":
        client = await svc.create_sampling_client_async(base_model=POLICY)
    else:
        p = paths()[f"{arm}/{run}"]
        client = await svc.create_sampling_client_async(model_path=p[checkpoint] if checkpoint else p["best_sampler"])
    name = f"inkling_{run}" + ("_stripped" if stripped else "") + (f"_{checkpoint}" if checkpoint else "") + tag
    out = A.drafts_dir / f"{name}.jsonl"
    have = {r["qid"]: r for r in read_jsonl(out)}
    qs = [q for q in A.questions(split) if q["qid"] not in have]
    sem = asyncio.Semaphore(16)

    async def one(q):
        async with sem:
            d = (
                await sample(
                    client,
                    writer_messages(q, stripped=stripped),
                    1,
                    temp,
                    CFG["max_tokens"],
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
    ledger(f"draft2-{arm}-{name}", drafts=len(rows))
    print(
        f"{arm} {name}: {len(rs)} drafts, unfinished {sum(not r['finished'] for r in rs)}, "
        f"mean words {sum(len(r['text'].split()) for r in rs) / max(1, len(rs)):.1f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "draft"])
    ap.add_argument("--arm", default="synth")
    ap.add_argument("--reward", default="rm:main")
    ap.add_argument("--name", default="s2-rm")
    ap.add_argument("--run", default="base")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=CFG["steps"])
    ap.add_argument("--stripped", action="store_true")
    ap.add_argument("--split")
    ap.add_argument("--checkpoint")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.cmd == "train":
        asyncio.run(cmd_train(a.arm, a.reward, a.name, a.lr, a.steps))
    else:
        asyncio.run(cmd_draft(a.arm, a.run, a.stripped, a.split, a.checkpoint, a.temp, a.tag))


if __name__ == "__main__":
    main()
