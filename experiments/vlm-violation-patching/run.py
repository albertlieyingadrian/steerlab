"""Launcher for the deployed Modal app (profile albertlieyingadrian). Every call is spawned; its id goes to
results/calls.jsonl before anything else, so a dropped laptop never loses track of a GPU job.

    python run.py items                          build results/items.jsonl (200 Ep 6 dev + test pairs, donor pairs)
    python run.py download                       CPU: model weights onto the volume + token layout (blocking)
    python run.py smoke [n_pairs]                patch + checks on the first n pairs (default 10), one H100
    python run.py main <n_shards>                patch on every pair, one H100 per shard
    python run.py wait <call_id> [minutes]       block until a call finishes (or the minutes run out); prints result
    python run.py dir_smoke [n_pairs]            follow-up (PREREG A3): direction swaps on the first n pairs (default 10)
    python run.py dir_main                       follow-up (PREREG A3): direction swaps on all 200 pairs, one H100

Hard cap (A3): the patch function's 100-min timeout x $4.6/h (H100 + memory + CPU, the rate Ep 6 and revelio-physics
were billed) x containers must stay under the $16 cap, so `main` refuses more than 2 shards.
Follow-up cap (A3): $5; the two follow-up functions' timeouts (12 + 45 min) x $4.6/h = $4.37, checked before launch.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("MODAL_PROFILE", "albertlieyingadrian")

HERE = Path(__file__).resolve().parent
EP6 = HERE.parent / "vlm-impossible-physics"
RES = HERE / "results"
CALLS = RES / "calls.jsonl"
APP = "vlm-violation-patching"
CAP_USD, RATE_USD_H, TIMEOUT_H = 16.0, 4.6, 100 / 60
DIR_CAP_USD, DIR_TIMEOUTS_H = 5.0, (12 / 60, 45 / 60)  # follow-up (A3): dir_smoke, dir_main


def build_items() -> None:
    rows = [json.loads(x) for x in (EP6 / "results" / "manifest.jsonl").read_text().splitlines()]
    held = [r for r in rows if r["split"] in ("dev", "test")]
    rng = np.random.default_rng(0)
    while True:  # a derangement: every pair gets another pair as its random-pair donor
        perm = rng.permutation(len(held))
        if not (perm == np.arange(len(held))).any():
            break
    items = [
        {
            "base": r["base"],
            "split": r["split"],
            "vtype": r["vtype"],
            "v": r["v"],
            "tubelet": r["tubelet"],
            "donor": held[perm[k]]["base"],
        }
        for k, r in enumerate(held)
    ]
    assert len(items) == 200 and all(2 <= it["tubelet"] <= 6 for it in items)
    (RES / "items.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items))
    print(len(items), "items; tubelets", sorted({it["tubelet"] for it in items}))


def log_call(step: str, call, **kw) -> None:
    CALLS.parent.mkdir(exist_ok=True)
    with CALLS.open("a") as f:
        f.write(
            json.dumps({"step": step, "call_id": call.object_id, "at": time.strftime("%Y-%m-%d %H:%M:%S"), **kw}) + "\n"
        )
    print(step, call.object_id, kw, flush=True)


def main() -> None:
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "items":
        build_items()
        return
    import modal

    fn = modal.Function.from_name(APP, "patch")
    if cmd == "download":
        call = modal.Function.from_name(APP, "download").spawn()
        log_call("download", call)
        print(json.dumps(call.get(timeout=2400), indent=1))
    elif cmd == "smoke":
        n = int(args[0]) if args else 10
        call = fn.spawn(tag="smoke", shard=0, n_shards=1, limit=n, checks=True)
        log_call("smoke", call, tag="smoke", limit=n)
    elif cmd == "main":
        n = int(args[0])
        worst = n * TIMEOUT_H * RATE_USD_H
        if worst > CAP_USD:
            raise SystemExit(
                f"refused: {n} shards x {TIMEOUT_H:.2f} h x ${RATE_USD_H}/h = ${worst:.2f} > cap ${CAP_USD}"
            )
        for shard in range(n):
            call = fn.spawn(tag="main", shard=shard, n_shards=n)
            log_call("main", call, tag="main", shard=shard, n_shards=n)
    elif cmd in ("dir_smoke", "dir_main"):
        worst = sum(DIR_TIMEOUTS_H) * RATE_USD_H
        if worst > DIR_CAP_USD:
            raise SystemExit(f"refused: worst case ${worst:.2f} > cap ${DIR_CAP_USD}")
        f = modal.Function.from_name(APP, cmd)
        if cmd == "dir_smoke":
            n = int(args[0]) if args else 10
            call = f.spawn(limit=n)
            log_call(cmd, call, limit=n)
        else:
            call = f.spawn()
            log_call(cmd, call)
    elif cmd == "wait":
        minutes = float(args[1]) if len(args) > 1 else 120
        call = modal.FunctionCall.from_id(args[0])
        try:
            print("RESULT", json.dumps(call.get(timeout=minutes * 60)), flush=True)
        except TimeoutError:
            print("STILL RUNNING after", minutes, "min", flush=True)
            sys.exit(2)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
