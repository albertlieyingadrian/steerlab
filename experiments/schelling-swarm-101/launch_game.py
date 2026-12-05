"""Spawn the deployed game calls and save their call ids before anything else (deploy + spawn, never `modal run`).

MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/schelling-swarm-101/launch_game.py --smoke
MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/schelling-swarm-101/launch_game.py
MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/schelling-swarm-101/launch_game.py --wait <call_id>
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
CALLS = HERE / "results" / "logs" / "calls.jsonl"
SEEDS = list(range(10000, 10100))  # the paper's games (seed 1: 10000-)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="2 games at N=2 and N=16, rule on, tag smoke")
    ap.add_argument("--rules", nargs="+", default=["forbidden", "silent"])
    ap.add_argument("--wait", default=None, help="block on a saved call id and print its result")
    a = ap.parse_args()
    assert os.environ.get("MODAL_PROFILE") == "albertlieyingadrian", "set MODAL_PROFILE=albertlieyingadrian"
    if a.wait:
        print(json.dumps(modal.FunctionCall.from_id(a.wait).get(), indent=1))
        return
    play = modal.Function.from_name("ssw-game", "play")
    CALLS.parent.mkdir(parents=True, exist_ok=True)
    jobs = (
        [("forbidden", [2, 16], SEEDS[:2], "smoke")]
        if a.smoke
        else [(r, [2, 4, 8, 16], SEEDS, "main") for r in a.rules]
    )
    for rule, ns, seeds, tag in jobs:
        call = play.spawn(rule, ns, seeds, tag)
        rec = {
            "time": dt.datetime.now().isoformat(timespec="seconds"),
            "tag": tag,
            "rule": rule,
            "ns": ns,
            "games": len(seeds),
            "call_id": call.object_id,
        }
        with CALLS.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(rec)


if __name__ == "__main__":
    main()
