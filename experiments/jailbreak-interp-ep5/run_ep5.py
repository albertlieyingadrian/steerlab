"""Drive the deployed Episode 5 app: every spawn's call id is saved before waiting, and every spawn is refused when
the ledger plus the call's worst case (timeout x H100 list price) would pass the cap.

    MODAL_PROFILE=albertlieyingadrian python experiments/jailbreak-interp-ep5/run_ep5.py <step> [args]

Steps: deploy | push <local> <remote> | pull <remote> <local> | spawn <fn> [json-kwargs] | wait <call_id>
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

import config  # noqa: F401
from config import APP, CAP_USD, H100_PER_S, PRIVATE, VOLUME

assert os.environ.get("MODAL_PROFILE") == "albertlieyingadrian", "set MODAL_PROFILE=albertlieyingadrian"
MODAL = str(Path(sys.executable).with_name("modal"))
CALLS, LEDGER = PRIVATE / "calls.jsonl", PRIVATE / "ledger.jsonl"
OVERHEAD_S = 150  # container start, image pull and model load, billed but not counted inside the function


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def spent_and_open() -> tuple[float, float]:
    """USD in the ledger, and the worst case of spawned calls not yet in the ledger."""
    import modal_ep5

    led = _jl(LEDGER)
    done = {r["call_id"] for r in led}
    open_worst = sum(modal_ep5.TIMEOUT[c["fn"]] * H100_PER_S for c in _jl(CALLS) if c["call_id"] not in done)
    return sum(r["usd_est"] for r in led), open_worst


def main() -> None:
    step, rest = sys.argv[1], sys.argv[2:]
    PRIVATE.mkdir(parents=True, exist_ok=True)
    if step == "deploy":
        subprocess.run([MODAL, "deploy", str(Path(__file__).with_name("modal_ep5.py"))], check=True)
    elif step == "push":
        subprocess.run([MODAL, "volume", "put", "--force", VOLUME, rest[0], rest[1]], check=True)
    elif step == "pull":
        subprocess.run([MODAL, "volume", "get", "--force", VOLUME, rest[0], rest[1]], check=True)
    elif step == "spawn":
        import modal
        import modal_ep5

        fn = rest[0]
        kwargs = json.loads(rest[1]) if len(rest) > 1 else {}
        spent, open_worst = spent_and_open()
        worst = modal_ep5.TIMEOUT[fn] * H100_PER_S
        assert spent + open_worst + worst <= CAP_USD, (
            f"cap: ledger {spent:.2f} + open calls {open_worst:.2f} + this call {worst:.2f} > {CAP_USD}"
        )
        call = modal.Function.from_name(APP, fn).spawn(**kwargs)
        with open(CALLS, "a") as f:
            f.write(json.dumps({"fn": fn, "call_id": call.object_id, "args": kwargs, "t": _now()}) + "\n")
        print(call.object_id, flush=True)
    elif step == "wait":
        import modal

        call_id = rest[0]
        fn = next(c["fn"] for c in _jl(CALLS) if c["call_id"] == call_id)
        res = modal.FunctionCall.from_id(call_id).get(timeout=4 * 3600)
        if call_id not in {r["call_id"] for r in _jl(LEDGER)}:
            secs = res.get("seconds", 0) + OVERHEAD_S
            with open(LEDGER, "a") as f:
                rec = {
                    "fn": fn,
                    "call_id": call_id,
                    "seconds": secs,
                    "usd_est": round(secs * H100_PER_S, 3),
                    "t": _now(),
                }
                f.write(json.dumps(rec) + "\n")
        print(json.dumps(res), flush=True)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
