"""Run the deployed pipeline stages on Modal (deploy + spawn, call ids saved first) and pull their outputs.

    MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/lie-lens/launch.py push           upload items.jsonl
    MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/lie-lens/launch.py gen [limit]    spawn a stage and wait
    MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/lie-lens/launch.py judge acts     several stages run in parallel
    MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/lie-lens/launch.py pull           download outputs

Call ids go to <work>/calls.jsonl before waiting, so a dropped laptop can re-attach with FunctionCall.from_id.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

import modal

WORK = Path(os.environ.get("LIE_LENS_WORK", Path.home() / ".cache/steerlab/lie-lens"))
MODAL = str(Path(sys.executable).parent / "modal")
APP = "lie-lens-pipeline"


def sh(*args: str) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run(args, check=True)


def main(argv: list[str]) -> None:
    if not argv:
        sys.exit(__doc__)
    if argv[0] == "push":
        sh(MODAL, "volume", "put", "-f", "lie-lens", str(WORK / "items.jsonl"), "/items.jsonl")
        return
    if argv[0] == "pull":
        for f in ("gens.jsonl", "judged.jsonl", "acts.npz"):
            try:
                sh(MODAL, "volume", "get", "--force", "lie-lens", f"/{f}", str(WORK / f))
            except subprocess.CalledProcessError:
                print(f"  (no {f} yet)")
        return
    stages = [a for a in argv if not a.isdigit()]
    limit = next((int(a) for a in argv if a.isdigit()), None)
    calls = []
    for st in stages:
        fn = modal.Function.from_name(APP, st)
        call = fn.spawn(limit) if (st == "gen" and limit is not None) else fn.spawn()
        with open(WORK / "calls.jsonl", "a") as f:
            f.write(json.dumps({"stage": st, "call_id": call.object_id, "t": dt.datetime.now().isoformat()}) + "\n")
        print(f"spawned {st}: {call.object_id}", flush=True)
        calls.append((st, call))
    for st, call in calls:
        print(st, call.get(timeout=3600), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
