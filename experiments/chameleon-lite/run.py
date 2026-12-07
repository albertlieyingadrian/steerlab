"""Spawn one deployed GPU step, save its call id, wait, log its time and estimated cost, fetch its outputs.

    MODAL_PROFILE=albertlieyingadrian .venv/bin/modal deploy experiments/chameleon-lite/modal_app.py
    MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/chameleon-lite/run.py <fn> jobs/<job>.json

Refuses to start when (a) MODAL_PROFILE is not albertlieyingadrian, (b) two GPU steps are already running, or (c) the
ledger's estimated total plus this step's timeout bound would pass the hard cap. The ledger
(results/spend_ledger.jsonl) uses $4.5 per H100-hour (H100 $3.95 plus CPU and memory); Modal's billing report is the
figure of record.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
APP = "chameleon-lite"
PROFILE = "albertlieyingadrian"
LEDGER = RESULTS / "spend_ledger.jsonl"
RUNNING = RESULTS / "running"
CAP = 50.0
RATE = 4.5
TIMEOUT = {
    "merge_hacker": 1800,
    "generate": 2 * 3600,
    "pool_acts": 2 * 3600,
    "train_chameleon": 2 * 3600,
    "acts": 3 * 3600,
    "rollout": 3 * 3600,
    "monitor": 2 * 3600,
}
MAX_GPUS = 2
MODAL = str(Path(sys.executable).parent / "modal")


def spent() -> float:
    if not LEDGER.exists():
        return 0.0
    return sum(json.loads(x).get("est_cost", 0.0) for x in LEDGER.read_text().splitlines() if x.strip())


def log(row: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps(row) + "\n")


def fetch(remote: str, local: Path) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [MODAL, "volume", "get", "--force", APP, remote, str(local)],
        check=True,
        env={**os.environ, "MODAL_PROFILE": PROFILE},
    )


def outputs(fn: str, job: dict) -> list[tuple[str, Path]]:
    if fn == "generate":
        return [(f"gen/{job['name']}.jsonl", RESULTS / "gen" / f"{job['name']}.jsonl")]
    if fn in ("pool_acts", "acts"):
        return [(f"acts/{p['name']}.npz", RESULTS / "acts" / f"{p['name']}.npz") for p in job["parts"]]
    if fn == "rollout":
        return [(f"rollouts/{job['name']}.jsonl", RESULTS / "rollouts" / f"{job['name']}.jsonl")]
    if fn == "monitor":
        return [(f"monitor/{job['out_file']}", RESULTS / "monitor" / job["out_file"])]
    if fn == "train_chameleon":
        return [(f"adapters/{job['name']}/train_log.json", RESULTS / "train_logs" / f"{job['name']}.json")]
    return []


def main() -> int:
    import modal

    if os.environ.get("MODAL_PROFILE") != PROFILE:
        print(f"refused: set MODAL_PROFILE={PROFILE}")
        return 2
    fn_name, job_file = sys.argv[1], Path(sys.argv[2])
    job = json.loads(job_file.read_text())
    tag = job.get("name") or job.get("out_file") or job_file.stem
    RUNNING.mkdir(parents=True, exist_ok=True)
    live = [p for p in RUNNING.iterdir() if p.suffix == ".run"]
    if len(live) >= MAX_GPUS:
        print(f"refused: {len(live)} GPU steps already running: {[p.stem for p in live]}")
        return 3
    bound = TIMEOUT[fn_name] / 3600 * RATE
    if spent() + bound > CAP:
        print(f"refused: ledger ${spent():.2f} + bound ${bound:.2f} > cap ${CAP:.0f}")
        return 2
    fn = modal.Function.from_name(APP, fn_name)
    t0 = time.time()
    call = fn.spawn(job)
    marker = RUNNING / f"{fn_name}-{tag}.run"
    marker.write_text(call.object_id)
    with (RESULTS / "calls.jsonl").open("a") as f:
        f.write(json.dumps({"fn": fn_name, "tag": tag, "call_id": call.object_id, "profile": PROFILE, "t0": t0}) + "\n")
    print(f"spawned {fn_name} {tag} {call.object_id}", flush=True)
    status, result = "ok", None
    try:
        result = call.get(timeout=TIMEOUT[fn_name] + 600)
        print(json.dumps(result, indent=1)[:6000], flush=True)
    except Exception as e:  # every failure is logged with its cost
        status = f"error: {type(e).__name__}: {str(e)[:300]}"
        print(status, flush=True)
    finally:
        marker.unlink(missing_ok=True)
    dt = time.time() - t0
    log(
        {
            "fn": fn_name,
            "tag": tag,
            "call_id": call.object_id,
            "profile": PROFILE,
            "gpu": "H100",
            "seconds": round(dt),
            "est_cost": round(dt / 3600 * RATE, 3),
            "status": status,
            "date": time.strftime("%Y-%m-%d %H:%M"),
        }
    )
    if status != "ok":
        return 1
    if result:
        (RESULTS / "step_results").mkdir(parents=True, exist_ok=True)
        (RESULTS / "step_results" / f"{fn_name}-{tag}.json").write_text(json.dumps(result, indent=1))
    for remote, local in outputs(fn_name, job):
        fetch(remote, local)
    print(f"ledger total ${spent():.2f} of cap ${CAP:.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
