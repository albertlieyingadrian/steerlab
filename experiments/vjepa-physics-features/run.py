"""Launch and wait on the deployed `vjepa-physics` functions (Modal profile albertlieyingadrian only).

    python run.py spawn <function> '<json kwargs>'   spawn, save the call id to results/calls.jsonl, print it
    python run.py wait <call_id> [timeout_s]           block until done (run it in the background), print the result
    python run.py smoke                                 the CPU render smoke test (synchronous, < 10 min)

Cost cap (GPU lesson A3): a spawn is refused if the recorded spend (ledger on the volume, fetched with `modal volume
get`) plus this call's worst case (timeout x L40S price) would pass CAP_USD.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MODAL_PROFILE", "albertlieyingadrian")
assert os.environ["MODAL_PROFILE"] == "albertlieyingadrian", "this study runs on albertlieyingadrian only"
import modal

HERE = Path(__file__).resolve().parent
APP = "vjepa-physics"
CAP_USD = 60.0
WORST_H = {"encode": 2.0, "featurize": 3.0, "steer": 2.5, "hidden_check": 2.5, "render_all": 0.0}
L40S = 1.95


def ledger_spend() -> float:
    tmp = HERE / "results" / "_ledger.jsonl"
    tmp.unlink(missing_ok=True)
    r = subprocess.run(["modal", "volume", "get", APP, "/n1/ledger.jsonl", str(tmp)], capture_output=True, text=True)
    if r.returncode != 0 or not tmp.exists():
        return 0.0
    return sum(json.loads(line).get("usd_est", 0) for line in tmp.read_text().splitlines() if line.strip())


def main():
    cmd = sys.argv[1]
    if cmd == "smoke":
        print(modal.Function.from_name(APP, "smoke_render").remote())
    elif cmd == "spawn":
        fn, kwargs = sys.argv[2], json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
        spent = ledger_spend()
        worst = WORST_H.get(fn, 3.0) * L40S
        if spent + worst > CAP_USD:
            sys.exit(f"refused: ledger ${spent:.2f} + worst case ${worst:.2f} > cap ${CAP_USD}")
        call = modal.Function.from_name(APP, fn).spawn(**kwargs)
        (HERE / "results").mkdir(exist_ok=True)
        with open(HERE / "results" / "calls.jsonl", "a") as fh:
            fh.write(
                json.dumps(
                    {
                        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "fn": fn,
                        "kwargs": kwargs,
                        "call_id": call.object_id,
                        "ledger_before": round(spent, 3),
                    }
                )
                + "\n"
            )
        print(call.object_id)
    elif cmd == "wait":
        cid, timeout = sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 4 * 3600
        call = modal.FunctionCall.from_id(cid)
        t0 = time.time()
        while True:
            try:
                print(json.dumps(call.get(timeout=60), default=str))
                return
            except (
                TimeoutError,
                modal.exception.OutputExpiredError if hasattr(modal.exception, "OutputExpiredError") else TimeoutError,
            ):
                if time.time() - t0 > timeout:
                    sys.exit(f"still running after {timeout:.0f}s")


if __name__ == "__main__":
    main()
