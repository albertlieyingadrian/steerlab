"""Spawn the deployed GPU steps, save call ids, log time and cost, refuse past the cap.

MODAL_PROFILE=albertlieyingadrian python run.py acts | words | pilot | grid [monitor ...]
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
RAW, LOGS = HERE / "results" / "raw", HERE / "results" / "logs"
LEDGER = LOGS / "ledger.jsonl"
CAP, RATE = 50.0, 4.5  # $; $ per H100-hour with CPU and memory
MODELS = {
    "qwen3-0.6b": "Qwen/Qwen3-0.6B", "qwen3-1.7b": "Qwen/Qwen3-1.7B", "qwen3-4b": "Qwen/Qwen3-4B",
    "qwen3-8b": "Qwen/Qwen3-8B", "qwen3-14b": "Qwen/Qwen3-14B", "qwen3-32b": "Qwen/Qwen3-32B-FP8",
    "gemma3-1b": "google/gemma-3-1b-it", "gemma3-4b": "google/gemma-3-4b-it", "gemma3-12b": "google/gemma-3-12b-it",
    "gemma3-27b": "google/gemma-3-27b-it",
}  # fmt: skip
ITEMS = "items.jsonl.gz"
ARMS = ["T", "T+R", "T+S", "T+R+S", "T+P", "T+J", "All", "T+Pshuf", "T+Jshuf"]
MAX_PARALLEL = 4


def ledger() -> list[dict]:
    return [json.loads(x) for x in LEDGER.read_text().splitlines()] if LEDGER.exists() else []


def log(row: dict) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps(row) + "\n")


def vget(path: str, dest: Path) -> None:
    subprocess.run([sys.executable, "-m", "modal", "volume", "get", "--force", "swarm-monitor-size", path, str(dest)],
                   check=True, stdout=subprocess.DEVNULL)  # fmt: skip


def vput(src: Path, path: str) -> None:
    subprocess.run([sys.executable, "-m", "modal", "volume", "put", "--force", "swarm-monitor-size", str(src), path],
                   check=True, stdout=subprocess.DEVNULL)  # fmt: skip


def batch(fn_name: str, jobs: list[tuple[str, dict]], bound_s: int) -> list:
    """Run jobs, at most MAX_PARALLEL at once; each group starts only if its worst case still fits the cap."""
    fn, results = modal.Function.from_name("swarm-monitor-size", fn_name), []
    for g in range(0, len(jobs), MAX_PARALLEL):
        group = jobs[g : g + MAX_PARALLEL]
        spent = sum(r["usd"] for r in ledger())
        if spent + len(group) * bound_s / 3600 * RATE > CAP:
            sys.exit(f"refused: ${spent:.2f} spent, and the worst case of {len(group)} jobs passes ${CAP}")
        calls = []
        for tag, kw in group:
            c, t0 = fn.spawn(**kw), time.time()
            with (LOGS / "calls.jsonl").open("a") as f:
                f.write(json.dumps({"step": tag, "call_id": c.object_id, "t0": t0}) + "\n")
            calls.append((tag, c, t0))
        for tag, c, t0 in calls:
            try:
                r, status = c.get(timeout=bound_s + 600), "ok"
            except Exception as e:  # noqa: BLE001 - logged with its cost, then reported
                r, status = None, f"{type(e).__name__}: {str(e)[:300]}"
            sec = r["seconds"] + 40 if r else time.time() - t0
            log({"step": tag, "call_id": c.object_id, "seconds": round(sec), "usd": round(sec / 3600 * RATE, 3),
                 "status": status})  # fmt: skip
            print(tag, status, r, flush=True)
            results.append(r)
    return results


def main() -> None:
    assert os.environ.get("MODAL_PROFILE") == "albertlieyingadrian", "set MODAL_PROFILE=albertlieyingadrian"
    step, args = sys.argv[1], sys.argv[2:]
    RAW.mkdir(parents=True, exist_ok=True)
    if step == "acts":
        vput(HERE / "data" / "act_inputs.jsonl.gz", "act_inputs.jsonl.gz")
        batch("acts", [("acts", {})], 45 * 60)
        for f in ("acts.npz", "words.json", "trap_answers.json"):
            vget(f, RAW / f)
        return
    if step == "words":
        batch("words", [("words", {})], 30 * 60)
        vget("words.json", RAW / "words.json")
        return
    vput(HERE / "data" / ITEMS, ITEMS)
    if step == "pilot":
        names, splits, ns, arms = ["qwen3-0.6b", "qwen3-4b", "qwen3-32b"], ["cal"], [2, 16], ["T", "T+R", "T+S", "T+P"]
    else:
        names, splits, ns, arms = args or list(MODELS), ["eval", "cal", "trap", "mismatch"], [2, 4, 8, 16], ARMS
    kw = {"items_file": ITEMS, "splits": splits, "ns": ns, "arms": arms, "tag": step}
    batch("monitor", [(f"{step}:{m}", {"name": m, "model_id": MODELS[m], **kw}) for m in names], 75 * 60)
    dest = RAW / step
    dest.mkdir(exist_ok=True)
    for m in names:
        for a in arms:
            f = f"{m}__{a.replace('+', '-')}.jsonl"
            try:
                vget(f"out/{step}/{f}", dest / f)
            except subprocess.CalledProcessError:
                print("missing output", f)


if __name__ == "__main__":
    main()
