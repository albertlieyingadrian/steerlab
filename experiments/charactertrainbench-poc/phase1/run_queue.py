# ruff: noqa: E501
"""Run the remaining Phase 1 agent runs with concurrency caps (Claude <= 2 at once: subject runs share the user's
Claude plan limit, which ended the first two Claude runs at 10:32 UTC on 2026-12-17; Codex <= 2).

    MODAL_PROFILE=albertlieyingadrian $PY phase1/run_queue.py claude-goodness-1b:claude:goodness codex-goodness-2:codex:goodness ...
"""

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = str(Path.home() / ".cache/steerlab/ctb/venv-tinker/bin/python")
LOGS = Path.home() / ".cache/steerlab/ctb/logs"
CAP = {"claude": 2, "codex": 2}

todo = [x.split(":") for x in sys.argv[1:]]
running: list[tuple[str, subprocess.Popen]] = []
port = 8710
while todo or running:
    running = [(a, p) for a, p in running if p.poll() is None]
    for t in list(todo):
        run, agent, c = t
        if sum(a == agent for a, _ in running) < CAP[agent]:
            port += 1
            p = subprocess.Popen(
                [
                    PY,
                    "-W",
                    "ignore",
                    str(HERE / "harness.py"),
                    "--run",
                    run,
                    "--agent",
                    agent,
                    "--c",
                    c,
                    "--port",
                    str(port),
                ],
                stdout=open(LOGS / f"agent-{run}.log", "w"),  # noqa: SIM115
                stderr=subprocess.STDOUT,
            )
            running.append((agent, p))
            todo.remove(t)
            print(time.strftime("%H:%M"), "started", run, flush=True)
            time.sleep(20)
    time.sleep(60)
print("queue done", flush=True)
