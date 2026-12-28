"""Launcher for the deployed Modal app (profile albertlieyingadrian). Every call is spawned; its id and its worst-case
cost go to results/calls.jsonl before anything else, so a dropped laptop never loses track of a GPU job.

    python run.py fetch                                  CPU: download IntPhys 2 Main + Physics-IQ take-1, manifest
    python run.py ep6                                    CPU: pool Ep 6's saved MuJoCo activations
    python run.py pixels                                 CPU: pixel baselines for every video
    python run.py pack [tag]                             CPU: stack activations for one download
    python run.py vlm <tag> <dataset> <n_shards> [limit_scenes] [modes]   H100 per shard; modes e.g. f32,f16,fc
    python run.py wait <call_id> [minutes]               block until a call finishes; prints its result
    python run.py spent                                  worst-case total of every logged call
    python run.py settle                                 finished calls: worst case -> measured seconds x rate

Hard cap (A3): a launch is refused when the worst case of every call logged so far plus this one passes CAP_USD.
Worst case = function timeout x hourly price x 1 container (retries are 0). Prices: H100 $3.95/h + 8 CPU and 64 GB
memory (about $0.55/h) = $4.50/h; CPU functions about $0.40-0.60/h. The ledger is reconciled with `modal billing report`.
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
APP = "vlm-physics-real"
CAP_USD = 20.0
WORST = {
    "vlm": 75 / 60 * 4.50,
    "fetch": 40 / 60 * 0.40,
    "ep6": 30 / 60 * 0.40,
    "pixels": 60 / 60 * 0.60,
    "pack": 30 / 60 * 0.40,
}


def spent() -> float:
    if not CALLS.exists():
        return 0.0
    rows = [json.loads(x) for x in CALLS.read_text().splitlines()]
    return sum(r.get("settled_usd", r.get("worst_usd", 0.0)) for r in rows)


RATE = {"vlm": 4.50, "fetch": 0.40, "ep6": 0.40, "pixels": 0.60, "pack": 0.40}


def settle() -> None:
    """Replace each finished call's worst case with seconds x rate (+ 2 min for start-up), from its own result."""
    rows = [json.loads(x) for x in CALLS.read_text().splitlines()]
    for r in rows:
        if "settled_usd" in r:
            continue
        try:
            res = modal.FunctionCall.from_id(r["call_id"]).get(timeout=5)
        except TimeoutError:
            continue  # still running: keep the worst case
        secs = res.get("seconds", r["worst_usd"] / RATE[r["step"]] * 3600) if isinstance(res, dict) else 0
        r["settled_usd"] = round((secs + 120) / 3600 * RATE[r["step"]], 3)
        r["seconds"] = secs
    CALLS.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"settled; total ${spent():.2f}")


def launch(step: str, **kw):
    worst = WORST[step]
    if spent() + worst > CAP_USD:
        raise SystemExit(f"refused: worst case {spent():.2f} + {worst:.2f} > cap {CAP_USD}")
    call = modal.Function.from_name(APP, step).spawn(**kw)
    CALLS.parent.mkdir(exist_ok=True)
    with CALLS.open("a") as f:
        rec = {"step": step, "call_id": call.object_id, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "worst_usd": worst}
        f.write(json.dumps({**rec, **kw}) + "\n")
    print(step, call.object_id, kw, f"worst-case total ${spent():.2f}", flush=True)
    return call


def main() -> None:
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd in ("fetch", "ep6", "pixels"):
        launch(cmd)
    elif cmd == "pack":
        launch("pack", tag=args[0] if args else "main")
    elif cmd == "vlm":
        tag, dataset, n = args[0], args[1], int(args[2])
        limit = int(args[3]) if len(args) > 3 else 0
        modes = args[4].split(",") if len(args) > 4 else ["f32", "f16", "fc"]
        for shard in range(n):
            launch("vlm", tag=tag, dataset=dataset, modes=modes, shard=shard, n_shards=n, limit_scenes=limit)
    elif cmd == "wait":
        minutes = float(args[1]) if len(args) > 1 else 120
        call = modal.FunctionCall.from_id(args[0])
        try:
            print("RESULT", json.dumps(call.get(timeout=minutes * 60)), flush=True)
        except TimeoutError:
            print("STILL RUNNING after", minutes, "min", flush=True)
            sys.exit(2)
    elif cmd == "settle":
        settle()
    elif cmd == "spent":
        print(f"worst-case total of logged calls: ${spent():.2f} (cap ${CAP_USD})")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
