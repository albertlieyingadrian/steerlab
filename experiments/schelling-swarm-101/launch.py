"""Spawn the deployed Part B jobs and save each call id before anything else; --wait blocks on a call.

MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/schelling-swarm-101/launch.py acts [--limit 4]
MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/schelling-swarm-101/launch.py judge --stage ka|full
MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/schelling-swarm-101/launch.py wait <call_id>
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path

import modal

CALLS = Path(__file__).resolve().parent / "results" / "logs" / "calls.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["acts", "judge", "wait"])
    ap.add_argument("call_id", nargs="?")
    ap.add_argument("--stage", default="ka")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="main")
    a = ap.parse_args()
    assert os.environ.get("MODAL_PROFILE") == "albertlieyingadrian", "set MODAL_PROFILE=albertlieyingadrian"
    if a.job == "wait":
        print(json.dumps(modal.FunctionCall.from_id(a.call_id).get(), indent=1))
        return
    if a.job == "acts":
        args = {"tag": "main", "out": a.out, "limit": a.limit}
        call = modal.Function.from_name("ssw-acts", "extract").spawn(**args)
    else:
        args = {"stage": a.stage, "tag": "main"}
        call = modal.Function.from_name("ssw-judge", "judge").spawn(**args)
    rec = {
        "time": dt.datetime.now().isoformat(timespec="seconds"),
        "job": a.job,
        "args": args,
        "call_id": call.object_id,
    }
    CALLS.parent.mkdir(parents=True, exist_ok=True)
    with CALLS.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(rec)


if __name__ == "__main__":
    main()
