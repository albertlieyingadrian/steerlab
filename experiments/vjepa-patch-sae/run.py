"""Launch and follow the deployed `vjepa-patch-sae` functions (Modal profile albertlieyingadrian only).

    python run.py deploy                               modal deploy modal_app.py
    python run.py spend                                this app's spend from the billing report (+ in-container ledger)
    python run.py spawn <function> '<json kwargs>'     spawn after the cap check; call id -> results/calls.jsonl
    python run.py spawn-train <ddp2|ddp4|inmem> '<cfg args json>'   build the training config from the run's plan
    python run.py wait <call_id> [timeout_s]           block until done (run in the background), print the result
    python run.py cancel <call_id>                     cancel a call and terminate its containers
    python run.py get <volume path> <local path>       modal volume get (overwrites)

Cost cap (GPU lesson A3): a spawn is refused if spend so far (the larger of the billing report for this app and the sum
of the in-container ledger) plus the call's worst case (timeout x GPUs x price, plus CPU and memory) passes CAP_USD.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MODAL_PROFILE", "albertlieyingadrian")
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
assert os.environ["MODAL_PROFILE"] == "albertlieyingadrian", "this study runs on albertlieyingadrian only"
import contextlib

import modal

HERE = Path(__file__).resolve().parent
APP = "vjepa-patch-sae"
START_DATE = "2026-12-28"
CAP_USD = 90.0
GPU_H = 1.99
CPU_CORE_H, MEM_GB_H = 0.0473, 0.008
MODAL = [sys.executable, "-m", "modal"]
# worst case per call: hours x (GPUs x price + cores x price + GiB x price)
WORST = {
    "extract_run": 4.0 * (4 * GPU_H + 4 * 4 * CPU_CORE_H + 4 * 24 * MEM_GB_H + 1 * CPU_CORE_H + 2 * MEM_GB_H),
    "reextract_check": 0.5 * (GPU_H + 4 * CPU_CORE_H + 24 * MEM_GB_H),
    "nfp_encode": 1.5 * (GPU_H + 8 * CPU_CORE_H + 32 * MEM_GB_H),
    "train_ddp4": 1.5 * (4 * GPU_H + 8 * CPU_CORE_H + 48 * MEM_GB_H),
    "train_ddp2": 1.5 * (2 * GPU_H + 6 * CPU_CORE_H + 32 * MEM_GB_H),
    "train_inmem": 1.5 * (GPU_H + 8 * CPU_CORE_H + 48 * MEM_GB_H),
    "evaluate": 1.5 * (GPU_H + 8 * CPU_CORE_H + 64 * MEM_GB_H),
    "score_dict": 3.0 * (8 * CPU_CORE_H + 64 * MEM_GB_H),
    "score_final": 1.0 * (8 * CPU_CORE_H + 64 * MEM_GB_H),
    "export_browser": 1.5 * (GPU_H + 8 * CPU_CORE_H + 64 * MEM_GB_H),
    "verify_shard": 0.5 * (2 * CPU_CORE_H + 8 * MEM_GB_H),
}


def billing_spend() -> float:
    r = subprocess.run([*MODAL, "billing", "report", "--start", START_DATE, "--json"], capture_output=True, text=True)
    if r.returncode != 0:
        return float("nan")
    try:
        rows = json.loads(r.stdout)
    except json.JSONDecodeError:
        return float("nan")
    return sum(float(x["cost"]) for x in rows if x.get("description") == APP)


def ledger_spend() -> float:
    d = HERE / "results" / "_local" / "ledger"
    d.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [*MODAL, "volume", "get", "--force", "vjepa-physics", "/n2/ledger", str(d.parent)],
        capture_output=True,
        text=True,
    )
    tot = 0.0
    for f in d.glob("*.json"):
        with contextlib.suppress(json.JSONDecodeError):
            tot += json.loads(f.read_text()).get("usd_gpu_est", 0.0)
    return tot


def spent() -> tuple[float, float, float]:
    b, l_ = billing_spend(), ledger_spend()
    return max(0.0 if math.isnan(b) else b, l_), b, l_


def record(fn, kwargs, call_id, before):
    (HERE / "results").mkdir(exist_ok=True)
    with open(HERE / "results" / "calls.jsonl", "a") as fh:
        rec = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "fn": fn,
            "kwargs": kwargs,
            "call_id": call_id,
            "spend_before": before,
        }
        fh.write(json.dumps(rec) + "\n")


def spawn(fn: str, kwargs: dict) -> str:
    s, b, l_ = spent()
    worst = WORST[fn]
    if s + worst > CAP_USD:
        sys.exit(
            f"refused: spent ${s:.2f} (billing {b:.2f}, ledger {l_:.2f}) + worst case ${worst:.2f} > cap ${CAP_USD}"
        )
    call = modal.Function.from_name(APP, fn).spawn(**kwargs)
    record(fn, kwargs, call.object_id, round(s, 3))
    print(call.object_id, f"(spent ${s:.2f}, worst case ${worst:.2f})")
    return call.object_id


def volume_json(path: str):
    tmp = HERE / "results" / "_local" / "tmp.json"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.unlink(missing_ok=True)
    r = subprocess.run(
        [*MODAL, "volume", "get", "--force", "vjepa-physics", path, str(tmp)], capture_output=True, text=True
    )
    if r.returncode != 0:
        sys.exit(f"could not fetch {path}: {r.stderr[:300]}")
    return json.loads(tmp.read_text())


def main():
    cmd = sys.argv[1]
    if cmd == "deploy":
        sys.exit(subprocess.run([*MODAL, "deploy", str(HERE / "modal_app.py")]).returncode)
    elif cmd == "spend":
        s, b, l_ = spent()
        print(
            json.dumps({"spent": round(s, 3), "billing": round(b, 3), "ledger_gpu_est": round(l_, 3), "cap": CAP_USD})
        )
    elif cmd == "spawn":
        spawn(sys.argv[2], json.loads(sys.argv[3]) if len(sys.argv) > 3 else {})
    elif cmd == "spawn-train":
        kind, a = sys.argv[2], json.loads(sys.argv[3])
        sys.path.insert(0, str(HERE))
        from modal_app import train_cfg

        plan = volume_json(f"/n2/acts/{a['run']}/plan.json")
        cfg = train_cfg(
            a["run"],
            a["block"],
            a["kinds"],
            a["epochs"],
            a["tag"],
            plan,
            shards=a.get("shards"),
            dev_shards=a.get("dev_shards"),
            dev_tokens=a.get("dev_tokens"),
            seed=a.get("seed", 0),
        )
        spawn({"ddp2": "train_ddp2", "ddp4": "train_ddp4", "inmem": "train_inmem"}[kind], {"cfg": cfg})
    elif cmd == "wait":
        cid, timeout = sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 4 * 3600
        call = modal.FunctionCall.from_id(cid)
        t0 = time.time()
        while True:
            try:
                print(json.dumps(call.get(timeout=60), default=str))
                return
            except TimeoutError as e:
                if "Function" in type(e).__name__:
                    raise
                if time.time() - t0 > timeout:
                    sys.exit(f"still running after {timeout:.0f}s")
            except modal.exception.ConnectionError:
                time.sleep(10)  # a network blip is not a failed run (lesson G4)
    elif cmd == "cancel":
        modal.FunctionCall.from_id(sys.argv[2]).cancel(terminate_containers=True)
        print("cancelled", sys.argv[2])
    elif cmd == "get":
        sys.exit(
            subprocess.run([*MODAL, "volume", "get", "--force", "vjepa-physics", sys.argv[2], sys.argv[3]]).returncode
        )
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
