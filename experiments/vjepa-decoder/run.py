"""Launch and wait on the deployed `vjepa-decoder` functions (Modal profile albertlieyingadrian only).

    python run.py spawn <function> '<json kwargs>'   spawn, save the call id to results/calls.jsonl, print it
    python run.py wait <call_id> [timeout_s]           block until done (run it in the background), print the result
    python run.py spend                                 recorded spend so far (per-call ledger files on the volume)

Cost cap (GPU lesson A3): a spawn is refused if the recorded spend plus this call's worst case (timeout x L40S price x
1.4 for CPU and memory, Ep 5's billed ratio) would pass CAP_USD.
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
APP, VOLNAME = "vjepa-decoder", "vjepa-physics"
CAP_USD = 42.0
L40S, OVERHEAD = 1.95, 1.4
TIMEOUT_H = {"extract": 1.0, "train": 1.5, "validate": 40 / 60, "decode_edits": 2.0, "decode_g0": 2.0}


def ledger_spend() -> float:
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run(["modal", "volume", "get", VOLNAME, "/n3/ledger", d], capture_output=True, text=True)
        if r.returncode != 0:
            return 0.0
        return sum(json.loads(p.read_text()).get("usd_est", 0) for p in Path(d).rglob("*.json")) * OVERHEAD


def main():
    cmd = sys.argv[1]
    if cmd == "spend":
        print(f"${ledger_spend():.2f} (L40S time x {OVERHEAD})")
    elif cmd == "spawn":
        fn, kwargs = sys.argv[2], json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
        spent = ledger_spend()
        worst = TIMEOUT_H[fn] * L40S * OVERHEAD
        if spent + worst > CAP_USD:
            sys.exit(f"refused: ledger ${spent:.2f} + worst case ${worst:.2f} > cap ${CAP_USD}")
        call = modal.Function.from_name(APP, fn).spawn(**kwargs)
        (HERE / "results").mkdir(exist_ok=True)
        with open(HERE / "results" / "calls.jsonl", "a") as fh:
            rec = {
                "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "fn": fn,
                "kwargs": kwargs,
                "call_id": call.object_id,
                "ledger_before": round(spent, 3),
            }
            fh.write(
                json.dumps(
                    {
                        k: (v if k != "kwargs" or "ids" not in v else {**v, "ids": f"{len(v['ids'])} ids"})
                        for k, v in rec.items()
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
            except TimeoutError:
                if time.time() - t0 > timeout:
                    sys.exit(f"still running after {timeout:.0f}s")


if __name__ == "__main__":
    main()
