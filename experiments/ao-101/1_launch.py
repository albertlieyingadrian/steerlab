"""Spawn phases of the deployed `ao-101` Modal app, wait for them, and copy results back.

    MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/ao-101/1_launch.py smoke            # spawn and wait
    MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/ao-101/1_launch.py behaviour sanity  # two GPUs at once
    MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/ao-101/1_launch.py --no-wait quiz
    MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/ao-101/1_launch.py wait quiz
    MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/ao-101/1_launch.py fetch

Call ids are saved to results/logs/calls.json, so a dropped client never loses a running job.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CALLS = HERE / "results" / "logs" / "calls.json"
RAW = HERE / "results" / "raw"
FILES = [
    "screen.json",
    "smoke.json",
    "behaviour.json",
    "vectors_L18_last.npz",
    "sanity.json",
    "quiz.json",
    "smoke_done.json",
    "behaviour_done.json",
    "sanity_done.json",
    "quiz_done.json",
]


def _calls() -> dict:
    return json.loads(CALLS.read_text()) if CALLS.exists() else {}


def spawn(phase: str) -> str:
    import modal

    fn = modal.Function.from_name("ao-101", "run")
    call = fn.spawn(phase)
    calls = _calls()
    calls[phase] = {"call_id": call.object_id, "spawned": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}
    CALLS.parent.mkdir(parents=True, exist_ok=True)
    CALLS.write_text(json.dumps(calls, indent=1) + "\n")
    print(f"spawned {phase}: {call.object_id}", flush=True)
    return call.object_id


def wait(phase: str) -> dict:
    import modal

    cid = _calls()[phase]["call_id"]
    res = modal.FunctionCall.from_id(cid).get(timeout=None)
    print(f"{phase} finished: {json.dumps(res)[:2000]}", flush=True)
    return res


def fetch() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "MODAL_PROFILE": os.environ.get("MODAL_PROFILE", "albertlieyingadrian")}
    for f in FILES:
        r = subprocess.run(
            [sys.executable, "-m", "modal", "volume", "get", "--force", "ao-101", f"out/{f}", str(RAW / f)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        print(f"{f}: {'ok' if r.returncode == 0 else 'missing'}", flush=True)


def main(argv: list[str]) -> int:
    assert os.environ.get("MODAL_PROFILE") == "albertlieyingadrian", "set MODAL_PROFILE=albertlieyingadrian"
    no_wait = "--no-wait" in argv
    args = [a for a in argv if a != "--no-wait"]
    if args[0] == "fetch":
        fetch()
        return 0
    if args[0] == "wait":
        for p in args[1:]:
            wait(p)
        fetch()
        return 0
    for p in args:
        spawn(p)
    if not no_wait:
        for p in args:
            wait(p)
        fetch()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
