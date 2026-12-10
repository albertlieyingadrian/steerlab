"""Spawn one job on the deployed harness-goodhart app and record it in the spend ledger before anything else.

    MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/harness-goodhart/launch.py jobs/pilot-9b.json [--dry-run]

The ledger line carries the worst-case cost (expected hours x H100 rate); it is replaced by the billed amount
when reconciled. The launcher refuses when the worst case would cross the cap.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEDGER = HERE / "spend_ledger.jsonl"
RATE_PER_H = {"job": 5.2, "job_b200": 8.2}  # measured all-in on the 2026-12-10 bill (GPU, 8 CPU, 32 GB), rounded up
SOFT_CAP = float(os.environ.get("HG_SOFT_CAP", "120"))


def spent_worst_case() -> float:
    if not LEDGER.exists():
        return 0.0
    tot = 0.0
    for line in LEDGER.open():
        r = json.loads(line)
        tot += r.get("billed_usd", r.get("worst_case_usd", 0.0))
    return tot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--hours", type=float, default=3.0, help="hard deadline for the job, enforced in the container")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    spec = json.load(open(a.spec))
    fn_name = spec.get("function", "job")
    worst = round(a.hours * RATE_PER_H[fn_name], 2)
    before = spent_worst_case()
    if before + worst > SOFT_CAP:
        raise SystemExit(f"refusing: ledger {before:.2f} + worst case {worst:.2f} > cap {SOFT_CAP}")
    print(f"run={spec['run']} model={spec['model']} worst_case=${worst} ledger_before=${before:.2f}")
    if a.dry_run:
        return
    import modal

    fn = modal.Function.from_name("harness-goodhart", fn_name)
    call = fn.spawn({**spec, "max_hours": a.hours})
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "profile": os.environ.get("MODAL_PROFILE", ""),
           "run": spec["run"], "call_id": call.object_id, "model": spec["model"], "hours_cap": a.hours,
           "worst_case_usd": worst, "spec": a.spec, "function": fn_name}  # fmt: skip
    with LEDGER.open("a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
