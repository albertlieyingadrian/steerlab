"""
Launch GRPO runs on the deployed `persona-rl` app (deploy first; COSTS MONEY). Saves each call id to work/calls.jsonl
before anything else and refuses to launch past the cost cap.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 .venv/bin/modal deploy experiments/persona-rl/modal_train.py
    .venv/bin/python experiments/persona-rl/launch.py --arms base --rewards proxy --seeds 0 --steps 40 --tag pilot
    .venv/bin/python experiments/persona-rl/launch.py --status          # state of every saved call
"""

import argparse
import json
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CALLS = HERE / "work" / "calls.jsonl"
LEDGER = HERE / "spend_ledger.jsonl"
H100_PER_HOUR = 4.6  # H100 + CPU + memory at list price, rounded up
CAP_USD = float(os.environ.get("PERSONA_RL_CAP", "260"))  # raised from $150 when the 7B design was priced

DEFAULT = {
    "rank": 16,
    "prompts_per_step": 16,
    "group": 8,
    "max_tokens": 1536,
    "max_model_len": 3072,
    "eval_every": 10,
    "n_eval": 100,
    "eval_samples": 2,
    "persona_samples": 2,
    "micro_batch": 8,
    "system": "note",
}


def spent():
    if not LEDGER.exists():
        return 0.0
    rows = [json.loads(x) for x in LEDGER.read_text().splitlines() if x.strip()]
    return sum(r.get("actual_usd", r.get("estimate_usd", 0.0)) for r in rows)


def launch(a):
    import modal

    fn = modal.Function.from_name("persona-rl", "train")
    cfgs = []
    for arm in a.arms.split(","):
        for reward in a.rewards.split(","):
            for seed in [int(s) for s in a.seeds.split(",")]:
                name = f"{a.tag}-{arm}-{reward}-s{seed}"
                cfgs.append(
                    {**DEFAULT, "name": name, "arm": arm, "reward": reward, "seed": seed, "steps": a.steps, "lr": a.lr}
                )
    est = len(cfgs) * a.hours_per_run * H100_PER_HOUR
    if spent() + est > CAP_USD:
        raise SystemExit(f"refusing: ledger {spent():.0f} + estimate {est:.0f} > cap {CAP_USD:.0f}")
    CALLS.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(
            json.dumps(
                {
                    "when": time.strftime("%Y-%m-%d"),
                    "job": f"GRPO {a.tag}: {len(cfgs)} runs x {a.steps} steps",
                    "gpus": f"{len(cfgs)}xH100",
                    "estimate_usd": round(est, 1),
                }
            )
            + "\n"
        )
    for cfg in cfgs:
        call = fn.spawn(cfg)
        with CALLS.open("a") as f:
            f.write(
                json.dumps(
                    {
                        "name": cfg["name"],
                        "call_id": call.object_id,
                        "cfg": cfg,
                        "launched": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
                )
                + "\n"
            )
        print("spawned", cfg["name"], call.object_id, flush=True)


def status():
    import modal

    for line in CALLS.read_text().splitlines():
        r = json.loads(line)
        try:
            modal.FunctionCall.from_id(r["call_id"]).get(timeout=0)
            state = "done"
        except TimeoutError:
            state = "running"
        except Exception as e:  # a failed call raises its own error here
            state = f"failed: {type(e).__name__}: {str(e)[:120]}"
        print(f"{r['name']:40s} {r['call_id']} {state}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="base")
    ap.add_argument("--rewards", default="proxy")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--hours-per-run", type=float, default=1.5)
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    status() if a.status else launch(a)
