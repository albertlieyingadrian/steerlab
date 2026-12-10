"""Drive the deployed `jailbreak-interp-ep3` app step by step, with a spend ledger and an in-code cap.

    MODAL_PROFILE=albertlieyingadrian python experiments/jailbreak-interp-ep3/run_ep3.py <step> [args]

Steps:
  spawn <fn> '<json kwargs>'    refuse if the ledger plus this call's worst case passes CAP_USD; save the call id
  wait <call_id>                block until done; record the wall time in the ledger
  pull <model> <remote> <local> / push <model> <local> <remote>   files under /ep3/<model>/ on the volume
  ledger                        print spent and in-flight worst case

The ledger (results/ledger.jsonl) holds function names, models, call ids, times and seconds: no prompt or reply text.
A call's cost is bounded by its wall time from spawn to finish (queueing included, so it over-counts) at H100_PER_S;
a call still running counts at its full timeout.
"""

from __future__ import annotations

import config  # noqa: F401  (paths)

import datetime as dt
import json
import os
import subprocess
import sys
import time

import modal

from config import CAP_USD, H100_PER_S, RESULTS

APP = "jailbreak-interp-ep3"
VOLUME = "jailbreak-interp"
TIMEOUT = {"gen": 100 * 60, "judge": 40 * 60, "acts": 120 * 60, "steer": 120 * 60}
LEDGER = RESULTS / "ledger.jsonl"
assert os.environ.get("MODAL_PROFILE") == "albertlieyingadrian", "set MODAL_PROFILE=albertlieyingadrian"
MODAL = [sys.executable.replace("/python", "/modal"), "volume"]


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def _ledger() -> list[dict]:
    return [json.loads(x) for x in LEDGER.read_text().splitlines()] if LEDGER.exists() else []


def _state() -> tuple[float, float]:
    """(spent so far by finished calls, worst case of calls still running)."""
    rows = _ledger()
    done = {r["call_id"]: r for r in rows if r["event"] == "done"}
    spent = sum(r["usd"] for r in done.values())
    running = sum(TIMEOUT[r["fn"]] * H100_PER_S for r in rows if r["event"] == "spawn" and r["call_id"] not in done)
    return spent, running


def _write(row: dict) -> None:
    LEDGER.parent.mkdir(exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps(row) + "\n")


def vol(*args: str) -> None:
    subprocess.run([*MODAL, *args], check=True)


def main() -> None:
    step, rest = sys.argv[1], sys.argv[2:]
    if step == "spawn":
        fn = rest[0]
        kwargs = json.loads(rest[1]) if len(rest) > 1 else {}
        spent, running = _state()
        worst = TIMEOUT[fn] * H100_PER_S
        if spent + running + worst > CAP_USD:
            raise SystemExit(f"refused: spent {spent:.2f} + running {running:.2f} + this {worst:.2f} > cap {CAP_USD}")
        call = modal.Function.from_name(APP, fn).spawn(**kwargs)
        short = {k: (v if k != "limit_ids" else f"{len(v)} ids") for k, v in kwargs.items()}
        _write({"event": "spawn", "fn": fn, "args": short, "call_id": call.object_id, "t": _now(), "t0": time.time()})
        print(call.object_id, flush=True)
    elif step == "wait":
        cid = rest[0]
        spawn = next(r for r in _ledger() if r["event"] == "spawn" and r["call_id"] == cid)
        try:
            res = modal.FunctionCall.from_id(cid).get(timeout=4 * 3600)
            ok = True
        except Exception as e:  # remote failure: still billed up to now
            res, ok = {"error": repr(e)[:300]}, False
        secs = time.time() - spawn["t0"]
        _write(
            {
                "event": "done",
                "fn": spawn["fn"],
                "args": spawn["args"],
                "call_id": cid,
                "t": _now(),
                "wall_s": round(secs),
                "usd": round(secs * H100_PER_S, 3),
                "ok": ok,
                "result": res,
            }
        )
        print(json.dumps(res), flush=True)
        if not ok:
            raise SystemExit(1)
    elif step == "push":
        vol("put", "--force", VOLUME, rest[1], f"/ep3/{rest[0]}/{rest[2].lstrip('/')}")
    elif step == "pull":
        vol("get", "--force", VOLUME, f"/ep3/{rest[0]}/{rest[1].lstrip('/')}", rest[2])
    elif step == "ledger":
        spent, running = _state()
        print(f"spent {spent:.2f} (wall-time bound), running worst case {running:.2f}, cap {CAP_USD}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
