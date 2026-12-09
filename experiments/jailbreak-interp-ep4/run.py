"""Drive the deployed Modal app. Every spawn's call id goes to the ledger before waiting (deploy + spawn rule), and a
launch is refused when spend so far + the worst case of every unfinished call + this call's worst case passes the cap.

    MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/jailbreak-interp-ep4/run.py <step> [args]

Steps:
  push <local> <remote> | pull <remote> <local>
  spawn <fn> [json-kwargs]        prints the call id
  wait <call_id>                  blocks, records seconds and list-price cost in the ledger
  run <fn> [json-kwargs]          spawn + wait
  ledger                          prints spend so far
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys

from config import APP, CAP_USD, H100_PER_S, RESULTS

import modal

assert os.environ.get("MODAL_PROFILE") == "albertlieyingadrian", "MODAL_PROFILE must be albertlieyingadrian"

MODAL = [sys.executable.replace("/python", "/modal"), "volume"]
LEDGER = RESULTS / "spend_ledger.jsonl"
TIMEOUT_MIN = {"download": 0, "gen": 60, "judge": 45, "writer": 45, "guard": 45, "acts": 90, "fit": 100, "loud": 60}
TIMEOUT_MIN["probe"] = 60


def rows() -> list[dict]:
    return [json.loads(x) for x in LEDGER.read_text().splitlines()] if LEDGER.exists() else []


def spend() -> tuple[float, float]:
    """(list-price spend of finished calls, worst case of unfinished ones)."""
    done = {r["call_id"]: r for r in rows() if "usd_list" in r}
    spent = sum(r["usd_list"] for r in done.values())
    pending = sum(r["worst_usd"] for r in rows() if "usd_list" not in r and r["call_id"] not in done)
    return spent, pending


def append(rec: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps(rec) + "\n")


def spawn(fn: str, kwargs: dict) -> str:
    worst = TIMEOUT_MIN[fn] * 60 * H100_PER_S
    spent, pending = spend()
    if spent + pending + worst > CAP_USD:
        raise SystemExit(f"refused: spent ${spent:.2f} + pending ${pending:.2f} + worst ${worst:.2f} > cap ${CAP_USD}")
    call = modal.Function.from_name(APP, fn).spawn(**kwargs)
    append(
        {
            "fn": fn,
            "call_id": call.object_id,
            "args": kwargs,
            "worst_usd": round(worst, 3),
            "t": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        }
    )
    print(call.object_id, flush=True)
    return call.object_id


def wait(call_id: str) -> dict:
    start = next(r for r in rows() if r["call_id"] == call_id)
    try:
        res = modal.FunctionCall.from_id(call_id).get(timeout=3 * 3600)
        err = ""
    except Exception as e:  # recorded, then re-raised
        res, err = {}, f"{type(e).__name__}: {e}"[:500]
    t1 = dt.datetime.now(dt.UTC)
    wall = (t1 - dt.datetime.fromisoformat(start["t"])).total_seconds()
    gpu = start["fn"] != "download"
    append(
        {
            "fn": start["fn"],
            "call_id": call_id,
            "args": start["args"],
            "seconds": round(wall),
            "usd_list": round(wall * H100_PER_S, 3) if gpu else 0.0,
            "result": res,
            "error": err,
            "end": t1.isoformat(timespec="seconds"),
        }
    )
    print(json.dumps(res), err, flush=True)
    if err:
        raise SystemExit(err)
    return res


def main() -> None:
    step, rest = sys.argv[1], sys.argv[2:]
    if step == "push":
        subprocess.run([*MODAL, "put", "--force", APP, rest[0], rest[1]], check=True)
    elif step == "pull":
        subprocess.run([*MODAL, "get", "--force", APP, rest[0], rest[1]], check=True)
    elif step in ("spawn", "run"):
        cid = spawn(rest[0], json.loads(rest[1]) if len(rest) > 1 else {})
        if step == "run":
            wait(cid)
    elif step == "wait":
        wait(rest[0])
    elif step == "ledger":
        s, p = spend()
        print(f"spent ${s:.2f} (list price, wall time), pending worst case ${p:.2f}, cap ${CAP_USD}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
