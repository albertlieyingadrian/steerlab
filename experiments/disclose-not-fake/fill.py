"""Stateless slot filler: launches the next arms in ORDER while fewer than launch.MAX_RUNNING GPU calls run.

    python fill.py         (called once a minute from a shell loop; prints what it launched)

SDF arms wait until data/sdf_start.txt names the SDF start adapter chosen by the step-0 check (sdf_org or sdf_org3).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import launch as L

ORDER = ["sft_s1", "sdf_s0", "sdf_s1", "opsd_s0", "base_s2", "sft_s2", "sdf_s2", "opsd_s1", "base_s3", "sft_s3",
         "sdf_s3"]  # fmt: skip


def main():
    calls = L.rows(L.CALLS)
    launched = {r["tag"][4:] for r in calls if r["fn"] == "arm_remote" and not r.get("cancelled")}
    running = [
        r for r in calls if r["fn"] in L.GPU_FNS and not r.get("cancelled") and L._state(r["call_id"]) == "running"
    ]
    free = L.MAX_RUNNING - len(running)
    # finished arms get their judge pass first (it takes one of the MAX_RUNNING slots)
    judged = {r["tag"] for r in calls if r["fn"] == "judge2_remote" and not r.get("cancelled")}
    for r in calls:
        if free <= 0:
            break
        n = r["tag"][4:]
        if r["fn"] != "arm_remote" or r.get("cancelled") or n.endswith("_smoke") or L._state(r["call_id"]) != "done":
            continue
        files = [f"runs/{n}/eval_step{k}.jsonl" for k in L.ARMS[n].get("eval_steps", L.EVAL_STEPS)]
        tag = f"judge_{files[0].replace('/', '_')}_{len(files)}"
        if tag not in judged:
            L.spawn("judge2_remote", tag, files)
            judged.add(tag)
            free -= 1
    sdf = (HERE / "data" / "sdf_start.txt").read_text().strip() if (HERE / "data" / "sdf_start.txt").exists() else None
    for n in ORDER:
        if free <= 0:
            break
        if n in launched:
            continue
        if n.startswith("sdf") and not sdf:
            continue
        cfg = {**L.ARMS[n], "name": n}
        if n.startswith("sdf"):
            cfg["start"] = sdf
        L.spawn("arm_remote", f"arm_{n}", cfg)
        free -= 1
    print(json.dumps({"running": [r["tag"] for r in running], "free_after": free}), flush=True)


if __name__ == "__main__":
    main()
