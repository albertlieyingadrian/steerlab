"""Launcher for the deployed Modal app (profile albertlieyingadrian). Every call is spawned; its id goes to
results/calls.jsonl before anything else, so a dropped laptop never loses track of a GPU job.

    python run.py inspect [base]                 CPU: the processor's token layout for one clip (blocking, 10 min max)
    python run.py vlm <tag> <n_shards> [limit]   Qwen3-VL-8B answers + activations, one H100 per shard
    python run.py judge <items_file> <out_file>  Qwen3-32B-FP8 judge on a jsonl already on the volume
    python run.py cnn                            3D-CNN pixel baseline (L40S)
    python run.py wait <call_id> [minutes]       block until a call finishes (or the minutes run out); prints result

The hard cap: each function's Modal timeout x its GPU price x containers stays under the $45 cap (vlm: 2 x 100 min x
$3.95/h = $13; judge: 60 min x $3.95/h = $4; cnn: 60 min x $1.95/h = $2).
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
APP = "vlm-impossible-physics"


def log_call(step: str, call, **kw) -> None:
    CALLS.parent.mkdir(exist_ok=True)
    with CALLS.open("a") as f:
        f.write(json.dumps({"step": step, "call_id": call.object_id, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                            **kw}) + "\n")
    print(step, call.object_id, kw, flush=True)


def fn(name: str):
    return modal.Function.from_name(APP, name)


def main() -> None:
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "inspect":
        call = fn("inspect").spawn(*(args[:1]))
        log_call("inspect", call)
        print(json.dumps(call.get(timeout=600), indent=1))
    elif cmd == "vlm":
        tag, n = args[0], int(args[1])
        limit = int(args[2]) if len(args) > 2 else 0
        for shard in range(n):
            call = fn("vlm").spawn(shard=shard, n_shards=n, limit=limit, tag=tag)
            log_call("vlm", call, tag=tag, shard=shard, n_shards=n, limit=limit)
    elif cmd == "vlm32":  # optional scale check: Qwen3-VL-32B, P1 answers on the test split, no activations
        call = fn("vlm").spawn(tag="vl32b_test", model_id="Qwen/Qwen3-VL-32B-Instruct", prompts=("P1",), acts=False,
                               split="test", batch=8)
        log_call("vlm32", call, tag="vl32b_test")
    elif cmd == "judge":
        call = fn("judge").spawn(args[0], args[1])
        log_call("judge", call, items=args[0], out=args[1])
    elif cmd == "cnn":
        call = fn("cnn").spawn()
        log_call("cnn", call)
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
