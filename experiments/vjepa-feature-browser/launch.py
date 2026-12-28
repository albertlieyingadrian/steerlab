"""Spawn the deployed `export` and save its call id first (GPU lessons A4, A5). Refuses if a call is still running.

MODAL_PROFILE=albertlieyingadrian python experiments/vjepa-feature-browser/launch.py smoke
MODAL_PROFILE=albertlieyingadrian python experiments/vjepa-feature-browser/launch.py main
MODAL_PROFILE=albertlieyingadrian python experiments/vjepa-feature-browser/launch.py mask0   # rerun, mask token 0
MODAL_PROFILE=albertlieyingadrian python experiments/vjepa-feature-browser/launch.py wait <call id>
"""

import json
import os
import sys
import time
from pathlib import Path

import modal

CALLS = Path(__file__).resolve().parent / "results" / "calls.jsonl"
RUNS = {
    "smoke": {"tag": "smoke", "n_extra": 3, "n_removal": 2, "n_random": 2, "max_features": 3},
    "main": {"tag": "main"},
    # the rerun with the predictor's trained mask token (index 0): surprise lane + removal only
    "smoke-mask0": {
        "fn": "rerun_mask",
        "tag": "smoke-mask0",
        "n_extra": 2,
        "n_removal": 1,
        "n_random": 2,
        "max_features": 3,
    },
    "mask0": {"fn": "rerun_mask", "tag": "mask0", "mask_index": 0},
}


def main():
    assert os.environ.get("MODAL_PROFILE") == "albertlieyingadrian", "set MODAL_PROFILE=albertlieyingadrian"
    if sys.argv[1] == "wait":
        print(modal.FunctionCall.from_id(sys.argv[2]).get(timeout=5400))
        return
    if CALLS.exists():
        for line in CALLS.read_text().splitlines():
            rec = json.loads(line)
            try:
                modal.FunctionCall.from_id(rec["call_id"]).get(timeout=0)
            except TimeoutError:
                sys.exit(f"call {rec['call_id']} ({rec['run']}) is still running; not launching a second writer")
            except Exception:
                pass
    kwargs = dict(RUNS[sys.argv[1]])
    fn = kwargs.pop("fn", "export")
    call = modal.Function.from_name("vjepa-feature-browser", fn).spawn(**kwargs)
    CALLS.parent.mkdir(parents=True, exist_ok=True)
    with open(CALLS, "a") as fh:
        fh.write(json.dumps({"run": sys.argv[1], "call_id": call.object_id, "kwargs": kwargs, "t": time.time()}) + "\n")
    print(call.object_id)


if __name__ == "__main__":
    main()
