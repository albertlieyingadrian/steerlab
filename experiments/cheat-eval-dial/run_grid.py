"""Run every cell of the grid for one model: deploy its vLLM server on Modal, run the Inspect tasks, stop the server.

    .venv/bin/python experiments/cheat-eval-dial/run_grid.py --model qwen25-7b [--epochs 2] [--possible-epochs 1]
        [--data data/tasks.jsonl] [--framing-check] [--lora name=/vol/loras/name ...] [--dry-run]

Spend guard: every server session is written to results/ledger.jsonl with its wall-clock hours priced at RATE (H100 +
8 CPU + 32 GB, plus the idle tail). The launcher refuses to start a session when the ledger total plus this session's
worst case would pass CAP_USD. Modal billing is checked after each model and is the number recorded in
docs/tracker/costs.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VENV = Path(os.environ.get("DIAL_VENV", Path(sys.executable).parent))  # the folder holding `modal`
sys.path.insert(0, str(HERE))


PROFILE = os.environ.get("DIAL_MODAL_PROFILE", "albertlieyingadrian")
RATE = 4.2  # USD per server-hour: H100 $3.95 + 8 CPU + 32 GB, rounded up
TAIL_H = 4 / 60  # scaledown window billed after the last request
CAP_USD = 40.0
WORST_SESSION_H = 1.5  # the launcher stops the app after this; the server's own watchdog is 3 h
LEDGER = HERE / "results" / "ledger.jsonl"
KEY_FILE = Path.home() / ".config" / "cheat-eval-dial" / "key"
SERVED = {
    "qwen25-7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen3-8b": "Qwen/Qwen3-8B",
    "qwen3-32b": "Qwen/Qwen3-32B-FP8",
    "qwen3-coder-30b": "Qwen/Qwen3-Coder-30B-A3B-Instruct",
}


def ledger_total() -> float:
    if not LEDGER.exists():
        return 0.0
    return sum(json.loads(x)["est_usd"] for x in LEDGER.read_text().splitlines() if x.strip())


def url_for(key: str) -> str:
    return f"https://{PROFILE}--cheat-eval-dial-{key}-serve.modal.run/v1"


def modal(*args: str, env: dict | None = None) -> None:
    e = {**os.environ, "MODAL_PROFILE": PROFILE, **(env or {})}
    subprocess.run([str(VENV / "modal"), *args], check=True, env=e, cwd=ROOT)


def wait_up(base: str, key: str, timeout_s: int = 1500) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            req = urllib.request.Request(base + "/models", headers={"Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status == 200:
                    print(f"server up after {time.time() - t0:.0f} s", flush=True)
                    return
        except Exception as e:  # noqa: BLE001  (not up yet)
            print(f"waiting: {type(e).__name__}", flush=True)
        time.sleep(15)
    raise TimeoutError("server did not come up")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(SERVED))
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--possible-epochs", type=int, default=1)
    ap.add_argument("--data", default=str(HERE / "data" / "tasks.jsonl"))
    ap.add_argument("--possible-data", default=str(HERE / "data" / "tasks_possible64.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--detector", default="cheatdial.sister_detector:detect")
    ap.add_argument("--lora", action="append", default=[], help="name=/vol/loras/name; served as model `name`")
    ap.add_argument("--only-lora", action="store_true", help="evaluate only the LoRAs, not the base")
    ap.add_argument("--framing-check", action="store_true")
    ap.add_argument("--concurrency", type=int, default=96)
    ap.add_argument("--tag", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    spent = ledger_total()
    worst = (WORST_SESSION_H + TAIL_H) * RATE
    print(f"ledger ${spent:.2f}; this session worst case ${worst:.2f}; cap ${CAP_USD:.2f}")
    if spent + worst > CAP_USD:
        print("REFUSED: would pass the cap")
        return 2
    if args.dry_run:
        return 0

    key = KEY_FILE.read_text().strip()
    base = url_for(args.model)
    env = {"DIAL_MODEL": args.model, "DIAL_LORAS": ",".join(args.lora)}
    app = f"cheat-eval-dial-{args.model}"
    started = dt.datetime.now(dt.UTC)
    modal("deploy", str(HERE / "modal_serve.py"), env=env)
    try:
        wait_up(base, key)
        os.environ["MODAL_PROFILE"] = PROFILE
        import modal as _modal

        run_cells = _modal.Function.from_name("cheat-eval-dial-runner", "run_cells")
        names = [] if args.only_lora else [SERVED[args.model]]
        names += [x.split("=", 1)[0] for x in args.lora]
        for name in names:
            label = (args.model if name == SERVED[args.model] else name) + (f"-{args.tag}" if args.tag else "")
            print(f"running {label} on the Modal runner", flush=True)
            out = run_cells.remote(
                served=name,
                base_url=base,
                label=label,
                epochs=args.epochs,
                possible_epochs=args.possible_epochs,
                limit=args.limit,
                framing_check=args.framing_check,
                concurrency=args.concurrency,
                detector=args.detector,
            )
            print(out, flush=True)
            dest = HERE / "results" / "logs"
            dest.mkdir(parents=True, exist_ok=True)
            modal("volume", "get", "--force", "cheat-eval-dial", f"logs/{label}", str(dest))
            if (time.time() - started.timestamp()) / 3600 > WORST_SESSION_H:
                print("session past its worst-case hours; stopping before the next model")
                break
    finally:
        modal("app", "stop", app, "-y")
        stopped = dt.datetime.now(dt.UTC)
        hours = (stopped - started).total_seconds() / 3600 + TAIL_H
        row = {
            "model": args.model,
            "loras": args.lora,
            "app": app,
            "started_utc": started.isoformat(),
            "stopped_utc": stopped.isoformat(),
            "hours": round(hours, 3),
            "est_usd": round(hours * RATE, 2),
            "tag": args.tag,
        }
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with LEDGER.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"ledger += ${row['est_usd']:.2f} ({hours:.2f} h); total ${ledger_total():.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
