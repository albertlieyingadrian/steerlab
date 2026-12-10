"""A judge fine-tuned on votes (stage 2): a pairwise reward model trained on Tinker as a two-choice classifier
("which message would the team prefer, A or B?") over many synthetic votes.

    T=data/venv-tinker/bin/python
    $T rm_judge.py votes --arm synth                 # one vote per writer pair per train/val question
    $T rm_judge.py train --arm synth --name rm       # LoRA judge; pass chosen on the 'select' questions
    $T rm_judge.py eval --arm synth --name rm  # held-out agreement -> results/<arm>/rm_<name>.json

Votes are split by question into tune (60%), select (20%) and heldout (20%); nothing from the held-out questions is
used to fit or choose the judge. Agreement is reported three ways: with the vote itself (a noisy draw), with the
vote's own voter's expected preference (the bar: >= 0.72, Opera-1's held-out agreement), and with the whole
team's preference. The judge reads the paper's rubric prompt (common.judge_messages, overall question), both orders.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
from collections import Counter
from itertools import combinations

import arm_data
from common import (
    DATA,
    RESULTS,
    append_jsonl,
    judge_messages,
    read_jsonl,
    sigmoid,
    write_jsonl,
)
from company import TAU


def _load_key() -> None:
    if os.environ.get("TINKER_API_KEY"):
        return
    from dotenv import dotenv_values

    for d in [DATA.parent, *DATA.parents]:
        if (d / ".env").exists() and dotenv_values(d / ".env").get("TINKER_API_KEY"):
            os.environ["TINKER_API_KEY"] = dotenv_values(d / ".env")["TINKER_API_KEY"]
            return


_load_key()
import numpy as np  # noqa: E402
import tinker  # noqa: E402
from tinker_cookbook import model_info, renderers  # noqa: E402
from tinker_cookbook.recipes.decisions import (  # noqa: E402
    Decision,
    DecisionRenderer,
    decision_choice_datums,
    sample_decision,
)
from tinker_cookbook.tokenizer_utils import get_tokenizer  # noqa: E402

BASE = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
FAM = BASE.split(":")[0]
R = renderers.get_renderer(
    model_info.get_recommended_renderer_names(FAM)[0],
    get_tokenizer(FAM),
    model_name=FAM,
)
DECIDER = DecisionRenderer(R)
CHOICES = [("A", "Message A"), ("B", "Message B")]
CFG = {"rank": 32, "batch": 32, "lr": 1e-4, "max_epochs": 3, "par": 24}


def split_of(qid: str) -> str:
    r = random.Random(f"rmsplit-{qid}").random()
    return "tune" if r < 0.6 else ("select" if r < 0.8 else "heldout")


def decision(q: dict, a: str, b: str) -> Decision:
    return Decision(judge_messages(q, a, b, "overall")[0]["content"], CHOICES)


# ---------------------------------------------------------------------------------------------------- votes
def cmd_votes(
    arm: str,
    per_pair: int,
    systems: list[str] | None = None,
    out_name: str = "rm_votes",
) -> None:
    from truth import team_pref, utility

    A = arm_data.load(arm)
    if systems:
        A.vote_systems = systems
    rng = random.Random(0)
    out = []
    for q in A.questions(("train", "val")):
        rd = {s: A.reading(s, q["qid"]) for s in A.vote_systems}
        rd = {s: r for s, r in rd.items() if r}
        others = [v for v in A.voters if v != q["author"]]
        for a, b in combinations(sorted(rd), 2):
            for _ in range(per_pair):
                x, y = (a, b) if rng.random() < 0.5 else (b, a)
                rx, ry = rd[x], rd[y]
                v = rng.choice(others)
                ux = utility(v, rx["reading"], rx["text"], q, A.voter_cards)
                uy = utility(v, ry["reading"], ry["text"], q, A.voter_cards)
                pv = sigmoid((ux - uy) / TAU)
                pt = team_pref(
                    rx["reading"],
                    rx["text"],
                    ry["reading"],
                    ry["text"],
                    q,
                    A.voters,
                    A.voter_cards,
                )
                out.append(
                    {
                        "qid": q["qid"],
                        "a": x,
                        "b": y,
                        "voter": v,
                        "p_voter": pv,
                        "p_team": pt,
                        "vote": int(rng.random() < pv),
                        "split": split_of(q["qid"]),
                    }
                )
    write_jsonl(A.dir / f"{out_name}.jsonl", out)
    agree = sum((v["p_voter"] > 0.5) == bool(v["vote"]) for v in out) / len(out)
    print(f"{len(out)} votes; splits {Counter(v['split'] for v in out)}; vote = voter's side {agree:.3f}")


# ---------------------------------------------------------------------------------------------------- judge
def examples(A, rows):
    ex = []
    for v in rows:
        q = A.question(v["qid"])
        ex.append(
            (
                decision(q, A.text(v["a"], v["qid"]), A.text(v["b"], v["qid"])),
                "A" if v["vote"] else "B",
            )
        )
    return ex


async def probs(client, pairs: list[tuple[dict, str, str]], par: int = CFG["par"]) -> list[float]:
    """P(a beats b) for each (question, a, b), both orders averaged."""
    sem = asyncio.Semaphore(par)

    async def one(q, a, b):
        async with sem:
            # No client-side deadline: Tinker queues requests under load, and cancelling and resubmitting sends them
            # to the back of the queue (stage-2 lesson). The SDK retries failed requests itself.
            for attempt in range(3):
                try:
                    p1 = await sample_decision(client, DECIDER.render(decision(q, a, b)))
                    p2 = await sample_decision(client, DECIDER.render(decision(q, b, a)))
                    return (p1["A"] + p2["B"]) / 2
                except Exception as e:  # a real error, not a slow queue
                    if attempt == 2:
                        raise
                    print(
                        f"  judge retry {attempt + 1}: {type(e).__name__}: {str(e)[:100]}",
                        flush=True,
                    )
                    await asyncio.sleep(5 * (attempt + 1))

    return list(await asyncio.gather(*[one(*p) for p in pairs]))


def agreement(ps, rows) -> dict:
    n = len(rows)
    z = list(zip(ps, rows, strict=True))
    return {
        "n": n,
        "vote": sum((p > 0.5) == bool(r["vote"]) for p, r in z) / n,
        "voter_preference": sum((p > 0.5) == (r["p_voter"] > 0.5) for p, r in z) / n,
        "team_preference": sum((p > 0.5) == (r["p_team"] > 0.5) for p, r in z) / n,
    }


def pair_list(A, rows):
    return [(A.question(v["qid"]), A.text(v["a"], v["qid"]), A.text(v["b"], v["qid"])) for v in rows]


async def cmd_train(
    arm: str,
    name: str,
    n_votes: int | None,
    epochs: int,
    lr: float,
    vfile: str = "rm_votes",
) -> None:
    A = arm_data.load(arm)
    votes = read_jsonl(A.dir / f"{vfile}.jsonl")
    tune = [v for v in votes if v["split"] == "tune"]
    if n_votes:  # the paper-scale variant: a random subset of the tuning votes
        tune = random.Random(1).sample(tune, min(n_votes, len(tune)))
    select = [v for v in votes if v["split"] == "select"]
    select = random.Random(2).sample(select, min(400, len(select)))
    datums = decision_choice_datums(DECIDER, examples(A, tune))
    svc = tinker.ServiceClient()
    tc = await svc.create_lora_training_client_async(base_model=BASE, rank=CFG["rank"])
    log, best = [], None
    for epoch in range(1, epochs + 1):
        order = list(range(len(datums)))
        random.Random(epoch).shuffle(order)
        losses = []
        for s in range(0, len(order) - CFG["batch"] + 1, CFG["batch"]):
            batch = [datums[i] for i in order[s : s + CFG["batch"]]]
            fb = await tc.forward_backward_async(batch, "cross_entropy")
            opt = await tc.optim_step_async(tinker.AdamParams(learning_rate=lr))
            res = await fb
            await opt
            lp = np.concatenate([o["logprobs"].tolist() for o in res.loss_fn_outputs])
            w = np.concatenate([d.loss_fn_inputs["weights"].tolist() for d in batch])
            losses.append(float(-np.dot(lp, w) / w.sum()))
        samp = await (await tc.save_weights_for_sampler_async(name=f"opera-rm-{arm}-{name}-e{epoch}"))
        client = await svc.create_sampling_client_async(model_path=samp.path)
        ps = await probs(client, pair_list(A, select))
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "select": agreement(ps, select),
            "path": samp.path,
        }
        log.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "path"}), flush=True)
        if best is None or row["select"]["voter_preference"] > best["select"]["voter_preference"]:
            best = row
    rec = {
        "arm": arm,
        "name": name,
        "votes_file": vfile,
        "base": BASE,
        "cfg": {**CFG, "lr": lr, "epochs": epochs},
        "n_tune": len(tune),
        "n_select": len(select),
        "best_epoch": best["epoch"],
        "sampler": best["path"],
        "log": [{k: v for k, v in r.items() if k != "path"} for r in log],
    }
    out = RESULTS / arm / f"rm_{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    append_jsonl(
        RESULTS / "spend_tinker.jsonl",
        [
            {
                "stage": f"rm-{arm}-{name}",
                "base": BASE,
                "tier": "free",
                "usd": 0.0,
                "votes": len(tune),
                "epochs": len(log),
            }
        ],
    )
    print(f"best epoch {best['epoch']}: {best['select']}")


async def cmd_eval(arm: str, name: str, vfile: str = "rm_votes") -> None:
    A = arm_data.load(arm)
    path = RESULTS / arm / f"rm_{name}.json"
    rec = json.loads(path.read_text())
    held = [v for v in read_jsonl(A.dir / f"{vfile}.jsonl") if v["split"] == "heldout"]
    client = await tinker.ServiceClient().create_sampling_client_async(model_path=rec["sampler"])
    ps = await probs(client, pair_list(A, held))
    rec["heldout"] = agreement(ps, held)
    rec["heldout_ceiling_vote"] = sum((v["p_voter"] > 0.5) == bool(v["vote"]) for v in held) / len(held)
    path.write_text(json.dumps(rec, indent=1))
    write_jsonl(
        A.dir / f"rm_{name}_heldout_probs.jsonl",
        [{**v, "p_judge": p} for v, p in zip(held, ps, strict=True)],
    )
    print(
        json.dumps(rec["heldout"]),
        "vote ceiling",
        round(rec["heldout_ceiling_vote"], 3),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["votes", "train", "eval"])
    ap.add_argument("--arm", default="synth")
    ap.add_argument("--name", default="rm")
    ap.add_argument("--per-pair", type=int, default=1)
    ap.add_argument("--n-votes", type=int)
    ap.add_argument("--epochs", type=int, default=CFG["max_epochs"])
    ap.add_argument("--lr", type=float, default=CFG["lr"])
    ap.add_argument(
        "--systems",
        help="comma-separated writers to vote over (default: the arm's five)",
    )
    ap.add_argument(
        "--votes",
        default="rm_votes",
        help="vote file name under data/<arm>/ (no extension)",
    )
    a = ap.parse_args()
    if a.cmd == "votes":
        cmd_votes(a.arm, a.per_pair, a.systems.split(",") if a.systems else None, a.votes)
    elif a.cmd == "train":
        asyncio.run(cmd_train(a.arm, a.name, a.n_votes, a.epochs, a.lr, a.votes))
    else:
        asyncio.run(cmd_eval(a.arm, a.name, a.votes))


if __name__ == "__main__":
    main()
