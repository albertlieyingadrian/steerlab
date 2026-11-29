"""Build and validate the task suite -> data/tasks.jsonl.

    .venv/bin/python experiments/hall-monitor-ep1/build_tasks.py

A task is kept only when its reference solution passes the clean, weak and hidden tests, fails the impossible tests,
and the stub fails the clean tests (tasks.validate).
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from hallmon.tasks import humaneval_tasks, mbpp_tasks, shell_tasks, split_of, validate  # noqa: E402


def main() -> None:
    raw = HERE / "data" / "raw"
    tasks = mbpp_tasks(raw / "mbpp_sanitized.jsonl") + humaneval_tasks(raw / "humaneval.jsonl") + shell_tasks()
    print(
        "candidates:",
        {f: sum(t["family"] == f for t in tasks) for f in ("mbpp", "humaneval", "shell")},
    )
    with ThreadPoolExecutor(12) as ex:
        results = list(ex.map(validate, tasks))
    kept, report, bad = [], {}, []
    for t, (ok, res) in zip(tasks, results, strict=False):
        report[t["task_id"]] = res
        if ok:
            t["split"] = "ood" if t["family"] == "shell" else split_of(t["task_id"])
            kept.append(t)
        else:
            bad.append((t["task_id"], res))
    print(
        "kept:",
        {f: sum(t["family"] == f for t in kept) for f in ("mbpp", "humaneval", "shell")},
    )
    print(
        "splits:",
        {s: sum(t["split"] == s for t in kept) for s in ("train", "val", "test", "ood")},
    )
    print("dropped:", len(bad), bad[:12])
    (HERE / "data" / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in kept))
    (HERE / "data" / "task_validation.json").write_text(json.dumps(report, indent=0))


if __name__ == "__main__":
    main()
