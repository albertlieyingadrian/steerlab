"""Launch and wait on the deployed `vjepa-steer-gate` functions (Modal profile albertlieyingadrian only).

    python run.py smoke                              timed smoke test (synchronous)
    python run.py spawn <function> '<json kwargs>'   spawn (or @file.json), save the call id to results/calls.jsonl
    python run.py wait <call_id> [timeout_s]         block until done (run it in the background), print the result

Cost cap (GPU lesson A3): a spawn is refused if the recorded spend (per-call ledger files under /g0 on the volume)
plus this call's worst case (timeout x L40S price) would pass CAP_USD. The billing report stays the cost of record.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MODAL_PROFILE", "albertlieyingadrian")
assert os.environ["MODAL_PROFILE"] == "albertlieyingadrian", "this study runs on albertlieyingadrian only"
import modal

HERE = Path(__file__).resolve().parent
APP, VOLUME = "vjepa-steer-gate", "vjepa-physics"
CAP_USD = 6.0
WORST_H = {"encode": 40 / 60, "steer": 0.5, "parity": 0.0, "smoke": 0.25}
L40S = 1.95


def ledger_spend() -> float:
    r = subprocess.run(["modal", "volume", "ls", "--json", VOLUME, "/g0"], capture_output=True, text=True)
    if r.returncode:
        return 0.0
    names = [e["filename"] for e in json.loads(r.stdout) if e["filename"].split("/")[-1].startswith("ledger_")]
    total = 0.0
    with tempfile.TemporaryDirectory() as td:
        for n in names:
            dst = Path(td) / Path(n).name
            subprocess.run(["modal", "volume", "get", VOLUME, n, str(dst)], capture_output=True)
            if dst.exists():
                total += json.loads(dst.read_text()).get("usd_est", 0)
    return total


def log_call(fn, kwargs, call_id, spent):
    (HERE / "results").mkdir(exist_ok=True)
    rec = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "fn": fn,
        "kwargs": {k: v for k, v in kwargs.items() if k != "ids"},
        "n_ids": len(kwargs.get("ids", [])),
        "call_id": call_id,
        "ledger_before": round(spent, 3),
    }
    with open(HERE / "results" / "calls.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def main():
    cmd = sys.argv[1]
    if cmd == "smoke":
        print(json.dumps(modal.Function.from_name(APP, "smoke").remote(), indent=1))
    elif cmd == "spawn":
        fn = sys.argv[2]
        arg = sys.argv[3] if len(sys.argv) > 3 else "{}"
        kwargs = json.loads(Path(arg[1:]).read_text()) if arg.startswith("@") else json.loads(arg)
        spent = ledger_spend()
        worst = WORST_H.get(fn, 2.0) * L40S
        if spent + worst > CAP_USD:
            sys.exit(f"refused: ledger ${spent:.2f} + worst case ${worst:.2f} > cap ${CAP_USD}")
        call = modal.Function.from_name(APP, fn).spawn(**kwargs)
        log_call(fn, kwargs, call.object_id, spent)
        print(call.object_id, f"(ledger before ${spent:.2f})")
    elif cmd == "wait":
        cid, timeout = sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 3 * 3600
        call = modal.FunctionCall.from_id(cid)
        t0 = time.time()
        while True:
            try:
                print(json.dumps(call.get(timeout=60), default=str))
                return
            except TimeoutError:
                if time.time() - t0 > timeout:
                    sys.exit(f"still running after {timeout:.0f}s")


if __name__ == "__main__":
    main()
