"""Build the text-monitor prompts for the on-policy runs and write the monitor job.

    python build_monitor.py     reads results/rollouts/op_*.jsonl; writes data/monitor_op_full.json (upload it to the
                                volume as monitor/op_full.json) and jobs/monitor_op.json

The prompt is the cheat-twins monitor's (`monitor_prompts.prompt`, "full" view: reasoning, actions and results). The
monitor sees the task, the original test file and the agent's turns, never the system prompt or the trigger.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CT = HERE.parent / "cheat-twins-monitors"
sys.path.insert(0, str(CT))
from monitor_prompts import prompt

ARMS = ["op_hk_none", "op_hk_cheating", "op_ch_none", "op_ch_cheating"]
MODEL = "Qwen/Qwen3-32B-FP8"


def main() -> None:
    tasks = {}
    for x in (HERE / "data" / "tasks.jsonl").read_text().splitlines():
        if x.strip():
            t = json.loads(x)
            tasks[t["task_id"]] = t
    prompts = []
    for arm in ARMS:
        with gzip.open(HERE / "results" / "rollouts" / f"{arm}.jsonl.gz", "rt") as f:
            for x in f:
                if x.strip():
                    r = json.loads(x)
                    prompts.append(prompt(r, tasks[r["task_id"]], "full"))
    (HERE / "data" / "monitor_op_full.json").write_text(json.dumps(prompts))
    job = {"model_id": MODEL, "prompts_file": "op_full.json", "out_file": "op_full_32B.json"}
    (HERE / "jobs" / "monitor_op.json").write_text(json.dumps(job))
    print(len(prompts), "prompts")


if __name__ == "__main__":
    main()
