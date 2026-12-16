"""Launcher for the deployed Modal app (profile albertlieyingadrian). Every call is spawned; its id goes to
results/calls.jsonl before anything else, so a dropped laptop never loses track of a GPU job.

    python run.py inspect                              CPU: token layout of a two-clip and a one-clip prompt
    python run.py score <items_file> <tag> <n_shards>  Qwen3-VL-8B prefill on one H100 per shard
    python run.py wait <call_id> [minutes]             block until a call finishes; prints its result

Hard cap: `score` has a 60-minute timeout on one H100 ($3.95/h list), so a shard costs at most about $4.50 with memory;
the pool runs on 4 shards (at most $18) and every other step on 1.
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MODAL_PROFILE", "albertlieyingadrian")
import modal

HERE = Path(__file__).resolve().parent
CALLS = HERE / "results" / "calls.jsonl"
APP = "revelio-physics"


def log_call(step: str, call, **kw) -> None:
    CALLS.parent.mkdir(exist_ok=True)
    with CALLS.open("a") as f:
        f.write(
            json.dumps({"step": step, "call_id": call.object_id, "at": time.strftime("%Y-%m-%d %H:%M:%S"), **kw}) + "\n"
        )
    print(step, call.object_id, kw, flush=True)


def main() -> None:
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "inspect":
        call = modal.Function.from_name(APP, "inspect").spawn()
        log_call("inspect", call)
        print(json.dumps(call.get(timeout=1200), indent=1))
    elif cmd == "score":
        items, tag, n = args[0], args[1], int(args[2])
        for shard in range(n):
            call = modal.Function.from_name(APP, "score").spawn(items, tag, shard=shard, n_shards=n)
            log_call("score", call, items=items, tag=tag, shard=shard, n_shards=n)
    elif cmd == "wait":
        minutes = float(args[1]) if len(args) > 1 else 90
        try:
            print("RESULT", json.dumps(modal.FunctionCall.from_id(args[0]).get(timeout=minutes * 60)), flush=True)
        except TimeoutError:
            print("STILL RUNNING after", minutes, "min", flush=True)
            sys.exit(2)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
