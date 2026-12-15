"""Spawn one command on the deployed `steering-frames` app, refusing past the cap (lessons A3, A4).

    MODAL_PROFILE=albertlieyingadrian python launch.py <fn> <tag> "<command>"
    MODAL_PROFILE=albertlieyingadrian python launch.py status

fn is sf_gpu | sf_gpu_offline | sf_cpu | sf_cpu_offline. Call ids go to ~/Code/ext/runs/steering-frames/calls.jsonl
(outside the repo).

Cap: spent hours from /vol/status/*.json (a running call counted at its full timeout) plus this call's timeout, at
$3.95/h for an H100 and $0.30/h for a CPU container (8 cores + 32 GB, rounded up), plus OpenAI spend logged by the
judge scripts in openai_spend.jsonl, must stay under CAP_USD.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

APP = "steering-frames"
CAP_USD = 60.0
RATE = {"sf_gpu": 3.95, "sf_gpu_offline": 3.95, "sf_cpu": 0.30, "sf_cpu_offline": 0.30}
TIMEOUT_H = {"sf_gpu": 4.0, "sf_gpu_offline": 4.0, "sf_cpu": 3.0, "sf_cpu_offline": 3.0}
RUNS = Path.home() / "Code/ext/runs/steering-frames"
CALLS = RUNS / "calls.jsonl"
FN_OF = {
    ("H100", False): "sf_gpu",
    ("H100", True): "sf_gpu_offline",
    ("cpu", False): "sf_cpu",
    ("cpu", True): "sf_cpu_offline",
}


def statuses() -> list[dict]:
    vol = modal.Volume.from_name(APP)
    try:
        entries = list(vol.iterdir("/status"))
    except Exception:
        return []
    return [json.loads(b"".join(vol.read_file(e.path))) for e in entries if e.path.endswith(".json")]


def committed_usd(sts: list[dict]) -> float:
    total, now = 0.0, time.time()
    for s in sts:
        fn = FN_OF[(s["gpu"], s["offline"])]
        hours = (
            max((now - s["start"]) / 3600, TIMEOUT_H[fn]) if s["state"] == "running" else (s["end"] - s["start"]) / 3600
        )
        total += hours * RATE[fn]
    spend = RUNS / "openai_spend.jsonl"
    if spend.exists():
        total += sum(json.loads(x)["usd"] for x in spend.read_text().splitlines() if x.strip())
    return total


def main() -> None:
    if sys.argv[1] == "status":
        sts = statuses()
        for s in sorted(sts, key=lambda s: s["start"]):
            dur = ((s.get("end") or time.time()) - s["start"]) / 60
            print(f"{s['tag']:28s} {s['state']:8s} exit={s.get('exit')} {s['gpu']:5s} {dur:6.1f} min")
        print(f"committed (running at full timeout) ${committed_usd(sts):.2f} of cap ${CAP_USD:.0f}")
        return
    fn, tag, cmd = sys.argv[1], sys.argv[2], sys.argv[3]
    sts = statuses()
    if any(s["tag"] == tag and s["state"] == "running" for s in sts):
        sys.exit(f"refused: {tag} is already running (lesson A6: one writer per run)")
    projected = committed_usd(sts) + TIMEOUT_H[fn] * RATE[fn]
    if projected > CAP_USD:
        sys.exit(f"refused: projected ${projected:.2f} > cap ${CAP_USD:.0f}")
    call = modal.Function.from_name(APP, fn).spawn(cmd, tag)
    RUNS.mkdir(parents=True, exist_ok=True)
    with CALLS.open("a") as fh:
        fh.write(json.dumps({"t": time.time(), "fn": fn, "tag": tag, "cmd": cmd, "call_id": call.object_id}) + "\n")
    print(f"spawned {fn} {tag} call={call.object_id} (worst case now ${projected:.2f} of ${CAP_USD:.0f})")


if __name__ == "__main__":
    main()
