"""Print whether each spawned Modal call (or the calls with given tags) has finished."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

LOGS = Path(__file__).resolve().parent / "logs"
calls = [json.loads(x) for x in (LOGS / "calls.jsonl").read_text().splitlines() if x.strip()]
want = set(sys.argv[1:])
for c in calls:
    if want and c["tag"] not in want:
        continue
    try:
        res = modal.FunctionCall.from_id(c["call_id"]).get(timeout=0)
        state = "done " + json.dumps(res, default=str)[:160]
        known = (
            {json.loads(x)["call_id"] for x in (LOGS / "results.jsonl").read_text().splitlines() if x.strip()}
            if (LOGS / "results.jsonl").exists()
            else set()
        )
        if c["call_id"] not in known:
            with open(LOGS / "results.jsonl", "a") as fh:
                fh.write(json.dumps({"call_id": c["call_id"], "result": res}, default=str) + "\n")
    except TimeoutError:
        state = "running"
    except Exception as e:  # noqa: BLE001
        state = "FAILED " + repr(e)[:200]
    print(f"{c['tag']:<24} {c['call_id']} {state}")
