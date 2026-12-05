"""Spawn a deployed GPU step, save its call id, wait for it, log its wall time and estimated cost, fetch outputs.

    MODAL_PROFILE=<profile> .venv/bin/python -m modal deploy experiments/weak-monitors-inside-data/modal_app.py
    MODAL_PROFILE=<profile> .venv/bin/python experiments/weak-monitors-inside-data/run.py target
    MODAL_PROFILE=<profile> .venv/bin/python experiments/weak-monitors-inside-data/run.py monitor 0.6B

Refuses to start when the ledger's estimated total plus this step's timeout bound would pass the hard cap.
The ledger (results/spend_ledger.jsonl) uses list price ($3.95 per H100-hour plus about $0.55 of CPU and memory);
the billing report is the figure of record.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as c

LEDGER = c.RESULTS / "spend_ledger.jsonl"
CAP = 100.0
RATE = 4.5  # $ per H100-hour with CPU and memory
TIMEOUTS = {"target": 3600, "oracle": 3600, "attrib": 5400, "monitor": 5400}
FILES = {"target": ["target.json"], "oracle": ["oracle.json"], "attrib": ["attrib.json"]}
PROFILE = os.environ.get("MODAL_PROFILE", "")


def spent() -> float:
    if not LEDGER.exists():
        return 0.0
    return sum(json.loads(line).get("est_cost", 0.0) for line in LEDGER.read_text().splitlines() if line.strip())


def log(row: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps(row) + "\n")


def fetch(name: str) -> None:
    dest = c.RESULTS / "raw"
    dest.mkdir(parents=True, exist_ok=True)
    py = Path(sys.executable)
    subprocess.run([str(py), "-m", "modal", "volume", "get", "--force", "weak-monitors",
                    f"out/{name}", str(dest / name)],
                   check=True)  # fmt: skip


def main() -> int:
    import modal

    step, args = sys.argv[1], sys.argv[2:]
    bound = TIMEOUTS[step] / 3600 * RATE
    if spent() + bound > CAP:
        print(f"refused: ledger ${spent():.2f} + bound ${bound:.2f} > cap ${CAP:.0f}")
        return 2
    fn = modal.Function.from_name("weak-monitors", step)
    kwargs = {}
    if step == "monitor":
        size = args[0]
        kwargs = {"size": size, "model_id": c.MONITORS[size]}
        if len(args) > 1:
            kwargs["prompts_file"] = args[1]
    t0 = time.time()
    call = fn.spawn(**kwargs)
    tag = f"{step}:{kwargs.get('size', '')}"
    calls = c.RESULTS / "calls.jsonl"
    with calls.open("a") as f:
        f.write(json.dumps({"step": tag, "call_id": call.object_id, "profile": PROFILE, "t0": t0}) + "\n")
    print(f"spawned {tag} {call.object_id}", flush=True)
    status = "ok"
    try:
        result = call.get(timeout=TIMEOUTS[step] + 600)
        print(json.dumps(result, indent=1)[:4000], flush=True)
    except Exception as e:  # noqa: BLE001, RUF100 - every failure is logged with its cost, then reported
        status = f"error: {type(e).__name__}: {str(e)[:300]}"
        print(status, flush=True)
    dt = time.time() - t0
    log({"step": tag, "call_id": call.object_id, "profile": PROFILE, "gpu": "H100", "seconds": round(dt),
         "est_cost": round(dt / 3600 * RATE, 3), "status": status,
         "date": time.strftime("%Y-%m-%d %H:%M")})  # fmt: skip
    if status != "ok":
        return 1
    for name in FILES.get(step, [f"monitor_{kwargs.get('size')}.json"] if step == "monitor" else []):
        fetch(name)
    print(f"ledger total ${spent():.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
