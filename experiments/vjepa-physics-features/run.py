"""Launch and wait on the deployed `vjepa-physics` functions (Modal profile albertlieyingadrian only).

    python run.py spawn <function> '<json kwargs>' [timeout_min]
                                                       spawn, save the call id to results/calls.jsonl, print it;
                                                       timeout_min overrides the function's timeout (with_options)
    python run.py wait <call_id> [timeout_s]           block until done (run it in the background), print the result
    python run.py smoke                                 the CPU render smoke test (synchronous, < 10 min)

Cost cap (GPU lesson A3): a spawn is refused if the recorded spend (ledger on the volume, fetched with `modal volume
get`) plus this call's worst case (timeout x L40S price) would pass CAP_USD.

Amendment 3 (mask-token rerun; any spawn whose kwargs carry a "suffix"): its own cap CAP_AMEND3_USD. Each earlier
Amendment 3 call counts at its ledger cost x 1.3 (CPU and memory on top of the GPU) once its per-call ledger file
exists, and at its full worst case (timeout x L40S x 1.3) while it is still running or never wrote one.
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
CAP_AMEND3_USD = 3.5  # Ep 5 share of the $5 cap in docs/tracker/costs.md (E-wm-ep5c); Ep 9 has $1.50 in its own code
OVERHEAD = 1.3


def ledger_spend() -> float:
    tmp = HERE / "results" / "_ledger.jsonl"
    tmp.unlink(missing_ok=True)
    r = subprocess.run(["modal", "volume", "get", APP, "/n1/ledger.jsonl", str(tmp)], capture_output=True, text=True)
    if r.returncode != 0 or not tmp.exists():
        return 0.0
    return sum(json.loads(line).get("usd_est", 0) for line in tmp.read_text().splitlines() if line.strip())


def amend3_committed() -> float:
    """Spend counted against CAP_AMEND3_USD: finished calls at ledger cost x OVERHEAD, others at their worst case."""
    import tempfile

    calls = [json.loads(x) for x in (HERE / "results" / "calls.jsonl").read_text().splitlines() if x.strip()]
    calls = [c for c in calls if c["kwargs"].get("suffix")]
    done = {}
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run(["modal", "volume", "get", APP, "/n1/ledger_amend3", tmp], capture_output=True, text=True)
        if r.returncode == 0:
            for f in Path(tmp).rglob("*.json"):
                rec = json.loads(f.read_text())
                done[rec["call_id"]] = rec["usd_est"] * OVERHEAD
    return sum(done.get(c["call_id"], c.get("worst_usd", WORST_H.get(c["fn"], 3.0) * L40S * OVERHEAD)) for c in calls)


def main():
    cmd = sys.argv[1]
    if cmd == "smoke":
        print(modal.Function.from_name(APP, "smoke_render").remote())
    elif cmd == "spawn":
        fn, kwargs = sys.argv[2], json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
        timeout_min = float(sys.argv[4]) if len(sys.argv) > 4 else None
        spent = ledger_spend()
        worst = (timeout_min / 60 if timeout_min else WORST_H.get(fn, 3.0)) * L40S
        if spent + worst > CAP_USD:
            sys.exit(f"refused: ledger ${spent:.2f} + worst case ${worst:.2f} > cap ${CAP_USD}")
        extra = {}
        if kwargs.get("suffix"):
            assert timeout_min, "Amendment 3 spawns need an explicit timeout_min"
            committed, worst3 = amend3_committed(), worst * OVERHEAD
            if committed + worst3 > CAP_AMEND3_USD:
                sys.exit(f"refused: amendment 3 ${committed:.2f} + worst ${worst3:.2f} > cap ${CAP_AMEND3_USD}")
            extra = {"worst_usd": round(worst3, 3), "amend3_committed_before": round(committed, 3)}
        f = modal.Function.from_name(APP, fn)
        if timeout_min:
            f = f.with_options(timeout=int(timeout_min * 60))
        call = f.spawn(**kwargs)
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
                        **({"timeout_min": timeout_min} if timeout_min else {}),
                        **extra,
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
