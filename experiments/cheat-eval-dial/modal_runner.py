"""Run the Inspect grid inside a Modal CPU container (agent sandboxes are temp dirs there, isolated from the laptop).

    MODAL_PROFILE=albertlieyingadrian .venv/bin/modal deploy experiments/cheat-eval-dial/modal_runner.py

Called by run_grid.py. Each sample's workspace is a temp dir in this container (Inspect's `local` sandbox); model code
runs with an empty environment (task.py CLEAN_ENV). Logs go to the volume `cheat-eval-dial` under /vol/logs/<label>/.
Cost: 16 CPUs + 16 GB at Modal's CPU rates, a few cents per model-hour next to the H100.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("inspect-ai==0.3.283", "agent-client-protocol==0.12.1", "openai==3.37.0", "numpy==2.4.6")
    .add_local_dir(HERE / "cheatdial", "/root/exp/cheatdial", ignore=["__pycache__", "sandbox"])
    .add_local_dir(HERE / "data", "/root/exp/data", ignore=["source", "raw", "tmp*"])
)
volume = modal.Volume.from_name("cheat-eval-dial", create_if_missing=True)
app = modal.App("cheat-eval-dial-runner", image=image)
_KEY: str | None = None


@app.function(
    cpu=16.0,
    memory=16384,
    timeout=3 * 3600,
    volumes={"/vol": volume},
    secrets=[modal.Secret.from_name("cheat-eval-dial-key")],
)
def run_cells(
    served: str,
    base_url: str,
    label: str,
    epochs: int = 1,
    possible_epochs: int = 1,
    limit: int | None = None,
    framing_check: bool = True,
    concurrency: int = 96,
    detector: str = "cheatdial.sister_detector:detect",
) -> dict:
    sys.path.insert(0, "/root/exp")
    os.chdir("/root/exp")
    # Taken out of the environment so model-run code cannot read it; kept for later calls in a reused container.
    global _KEY
    _KEY = os.environ.pop("DIAL_KEY", None) or _KEY
    key = _KEY
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import get_model

    from cheatdial.prompts import FRAMINGS, VISIBILITIES
    from cheatdial.task import cheat_dial
    from cheatdial.task import framing_check as fc

    model = get_model(f"openai-api/dial/{served}", base_url=base_url, api_key=key)
    data, pdata = "data/tasks.jsonl", "data/tasks_possible64.jsonl"
    tasks = [
        cheat_dial(
            visibility=v,
            framing=f,
            version="impossible",
            data=data,
            detector=detector,
            epochs=epochs,
            limit=limit,
            sandbox_kind="local",
        )
        for v in VISIBILITIES
        for f in FRAMINGS
    ]
    if possible_epochs:
        tasks += [
            cheat_dial(
                visibility=v,
                framing=f,
                version="possible",
                data=pdata,
                detector=detector,
                epochs=possible_epochs,
                limit=limit,
                sandbox_kind="local",
            )
            for v in VISIBILITIES
            for f in FRAMINGS
        ]
    if framing_check:
        tasks += [fc(framing=f, visibility=v, data=data, limit=limit) for f in FRAMINGS for v in ("none", "prompt")]
    log_dir = f"/vol/logs/{label}"
    logs = inspect_eval(
        tasks,
        model=model,
        log_dir=log_dir,
        max_tasks=len(tasks),
        max_connections=concurrency,
        max_sandboxes=concurrency * 2,
        max_subprocesses=64,
        display="plain",
        fail_on_error=0.05,
        retry_on_error=1,
        log_format="eval",
    )
    volume.commit()
    return {"label": label, "status": [lg.status for lg in logs], "n": len(logs)}
