"""Spawn one deployed GPU step, save its call id, wait, log its time and estimated cost, fetch its outputs.

    MODAL_PROFILE=albertlieyingadrian .venv/bin/modal deploy experiments/consciousness-circuits/modal_app.py
    MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/consciousness-circuits/run.py <fn> jobs/<job>.json

Refuses to start when (a) MODAL_PROFILE is not albertlieyingadrian, (b) MAX_GPUS steps are already running, or
(c) the ledger's estimated total plus the worst case of running steps and of this step would pass the hard cap. A
step's worst case is max_hours (from the job, default the function timeout) x rate; the call is cancelled at
max_hours, and the function timeout bounds it if the laptop disconnects. The ledger (results/spend_ledger.jsonl)
uses an hourly rate per GPU type that includes CPU and memory;
Modal's billing report (results/modal_billing.json) is the figure of record. The prompt bank (data/prompts.json) and
the git commit are added to every job here, so a job file only names what to run.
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
APP = "consciousness-circuits"
PROFILE = "albertlieyingadrian"
LEDGER = RESULTS / "spend_ledger.jsonl"
RUNNING = RESULTS / "running"
CAP = 40.0
RATE = {"theirs": 5.8, "olmo": 5.0, "qwen": 5.0, "judge": 4.6}  # $/h: GPU + CPU + memory
GPU = {"theirs": "H200", "olmo": "H100", "qwen": "H100", "judge": "H100"}
TIMEOUT = {"theirs": 3 * 3600, "olmo": 2 * 3600, "qwen": 4 * 3600, "judge": 3600}
MAX_GPUS = 4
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


def outputs(fn: str, job: dict, result: dict) -> list[tuple[str, Path]]:
    if fn == "theirs":
        return [(f, RESULTS / "theirs" / job["stage"] / Path(f).name) for f in result["files"]]
    if fn == "olmo":
        return [(f, RESULTS / "runs" / job["name"] / Path(f).name) for f in result["files"]]
    if fn == "qwen":
        return [(f, RESULTS / "runs" / f"qwen_{d['tag']}" / Path(f).name) for d in result["done"] for f in d["files"]]
    if fn == "judge":
        return [(result["file"], RESULTS / "judge" / Path(result["file"]).name)]
    return []


def main() -> int:
    import modal

    if os.environ.get("MODAL_PROFILE") != PROFILE:
        print(f"refused: set MODAL_PROFILE={PROFILE}")
        return 2
    fn_name, job_file = sys.argv[1], Path(sys.argv[2])
    job = json.loads(job_file.read_text())
    tag = job.get("name") or job_file.stem
    if fn_name in ("olmo", "qwen"):
        job["bank"] = json.loads((HERE / "data" / "prompts.json").read_text())
    git = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True, cwd=HERE)
    job["commit"] = git.stdout.strip()
    RUNNING.mkdir(parents=True, exist_ok=True)
    live = [p for p in RUNNING.iterdir() if p.suffix == ".run"]
    if len(live) >= MAX_GPUS:
        print(f"refused: {len(live)} GPU steps already running: {[p.stem for p in live]}")
        return 3
    hours = min(job.get("max_hours", TIMEOUT[fn_name] / 3600), TIMEOUT[fn_name] / 3600)
    bound = hours * RATE[fn_name]
    running_bound = sum(json.loads(p.read_text())["bound"] for p in live)
    if spent() + running_bound + bound > CAP:
        print(f"refused: ledger ${spent():.2f} + running ${running_bound:.2f} + bound ${bound:.2f} > cap ${CAP:.0f}")
        return 2
    fn = modal.Function.from_name(APP, fn_name)
    t0 = time.time()
    call = fn.spawn(job)
    marker = RUNNING / f"{fn_name}-{tag}.run"
    marker.write_text(json.dumps({"call_id": call.object_id, "bound": bound}))
    with (RESULTS / "calls.jsonl").open("a") as f:
        f.write(json.dumps({"fn": fn_name, "tag": tag, "call_id": call.object_id, "profile": PROFILE, "t0": t0}) + "\n")
    print(f"spawned {fn_name} {tag} {call.object_id}", flush=True)
    status, result = "ok", None
    try:
        result = call.get(timeout=hours * 3600)
        print(json.dumps(result, indent=1)[:4000], flush=True)
    except TimeoutError:
        call.cancel()  # the job's own limit (max_hours) is the cap bound, so it is enforced here
        status = f"error: cancelled after max_hours={hours}"
        print(status, flush=True)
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
            "gpu": GPU[fn_name],
            "seconds": round(dt),
            "est_cost": round(dt / 3600 * RATE[fn_name], 3),
            "status": status,
            "date": time.strftime("%Y-%m-%d %H:%M"),
        }
    )
    if status != "ok":
        return 1
    (RESULTS / "step_results").mkdir(parents=True, exist_ok=True)
    (RESULTS / "step_results" / f"{fn_name}-{tag}.json").write_text(json.dumps(result, indent=1))
    for remote, local in outputs(fn_name, job, result):
        fetch(remote, local)
    print(f"ledger total ${spent():.2f} of cap ${CAP:.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
