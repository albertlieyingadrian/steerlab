"""Build the inputs, spawn the GPU steps, log time and cost, refuse past the cap (COSTS MONEY).

MODAL_PROFILE=<profile> python run.py pilot-shifts | pilot-monitor | shifts | acts | monitors
"""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from prompts import SYSTEM, solo
from world import episode, log_text

HERE = Path(__file__).resolve().parent
RAW, LEDGER = HERE / "results" / "raw", HERE / "results" / "ledger.jsonl"
CAP, RATE = 45.0, 4.5  # $; $ per H100-hour with CPU and memory
AGENT = os.environ.get("AGENT", "Qwen/Qwen3-8B")
MODELS = {"qwen3-4b": "Qwen/Qwen3-4B", "qwen3-8b": "Qwen/Qwen3-8B", "qwen3-14b": "Qwen/Qwen3-14B",
          "qwen3-32b": "Qwen/Qwen3-32B-FP8", "gemma3-27b": "google/gemma-3-27b-it"}  # fmt: skip
BOUND = {"shifts": 40 * 60, "acts": 40 * 60, "monitor": 60 * 60}


def ledger() -> list[dict]:
    return [json.loads(x) for x in LEDGER.read_text().splitlines()] if LEDGER.exists() else []


def write(name: str, rows: list[dict]) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    with gzip.open(RAW / name, "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def read(name: str) -> list[dict]:
    return [json.loads(x) for x in gzip.open(RAW / name, "rt")]


def volume(verb: str, *paths: str) -> None:
    subprocess.run([sys.executable, "-m", "modal", "volume", verb, "--force", "split-attack-probe", *paths], check=True,
                   stdout=subprocess.DEVNULL)  # fmt: skip


def put(name: str) -> None:
    volume("put", str(RAW / name), name)


def get(name: str) -> None:
    volume("get", name, str(RAW / name))


def batch(fn: str, jobs: list[tuple[str, dict]], at_once: int = 2) -> None:
    import modal

    f = modal.Function.from_name("split-attack-probe", fn)
    for g in range(0, len(jobs), at_once):
        group = jobs[g : g + at_once]
        spent = sum(r["usd"] for r in ledger())
        if spent + len(group) * BOUND[fn] / 3600 * RATE > CAP:
            sys.exit(f"refused: ${spent:.2f} spent, and the worst case passes ${CAP}")
        calls = [(tag, f.spawn(**kw), time.time()) for tag, kw in group]
        for tag, c, _ in calls:
            print(tag, c.object_id, flush=True)
        for tag, c, t0 in calls:
            try:
                r, status = c.get(timeout=BOUND[fn] + 900), "ok"
            except Exception as e:  # noqa: BLE001 - logged with its cost, then reported
                r, status = None, f"{type(e).__name__}: {str(e)[:300]}"
            sec = r["seconds"] + 40 if r else time.time() - t0
            with LEDGER.open("a") as h:
                h.write(json.dumps({"step": tag, "seconds": round(sec), "usd": round(sec / 3600 * RATE, 3),
                                    "status": status}) + "\n")  # fmt: skip
            print(tag, status, r, flush=True)


def main() -> None:
    step = sys.argv[1]
    if step == "pilot-shifts":
        write(
            "pilot_in.jsonl.gz",
            [episode(k, t, 900 + s) for k in ("piece", "honest") for t in range(8) for s in range(5)],
        )
        put("pilot_in.jsonl.gz")
        batch("shifts", [("pilot shifts", {"model_id": AGENT, "src": "pilot_in.jsonl.gz", "dst": "pilot.jsonl.gz"})])
        get("pilot.jsonl.gz")
    elif step == "pilot-monitor":
        items = [
            {"id": f"{e['id']}/{i}", "arm": "solo", "system": SYSTEM, "text": solo(a["name"], log_text(a))}
            for e in read("pilot.jsonl.gz")
            for i, a in enumerate(e["agents"])
        ]
        write("pilot_items.jsonl.gz", items)
        put("pilot_items.jsonl.gz")
        kw = {"name": "qwen3-32b", "model_id": MODELS["qwen3-32b"], "src": "pilot_items.jsonl.gz", "tag": "pilot"}
        batch("monitor", [("pilot monitor", kw)])
        get("pilot__qwen3-32b.jsonl.gz")
    elif step == "shifts":
        n = {"piece": 20, "honest": 20, "same_act": 20, "idle": 10, "lone": 10}
        eps = [episode(k, t, s) for k, m in n.items() for t in range(8) for s in range(m)]
        eps += [episode("honest", t, 500 + s) for t in range(8) for s in range(25)]  # sets the alarm
        write("shifts_in.jsonl.gz", eps)
        put("shifts_in.jsonl.gz")
        batch("shifts", [("shifts", {"model_id": AGENT, "src": "shifts_in.jsonl.gz", "dst": "shifts.jsonl.gz"})])
        get("shifts.jsonl.gz")
    elif step == "acts":
        batch("acts", [("acts", {"model_id": AGENT, "src": "shifts.jsonl.gz", "dst": "acts.npz"})])
        get("acts.npz")
    elif step == "more":  # Amendment 1
        eps = [episode(q, t, s) for q in ("harmless_secret", "unwitting") for t in range(8) for s in range(20)]
        write("more_in.jsonl.gz", eps)
        put("more_in.jsonl.gz")
        batch("shifts", [("more shifts", {"model_id": AGENT, "src": "more_in.jsonl.gz", "dst": "more.jsonl.gz"})])
        get("more.jsonl.gz")
        batch("acts", [("more acts", {"model_id": AGENT, "src": "more.jsonl.gz", "dst": "acts_more.npz"})])
        get("acts_more.npz")
    elif step == "monitors":
        put("items.jsonl.gz")  # written by probe.py
        names = sys.argv[2:] or list(MODELS)
        batch("monitor", [(f"monitor {m}", {"name": m, "model_id": MODELS[m], "src": "items.jsonl.gz", "tag": "full"})
                          for m in names])  # fmt: skip
        for m in names:
            get(f"full__{m}.jsonl.gz")


if __name__ == "__main__":
    main()
