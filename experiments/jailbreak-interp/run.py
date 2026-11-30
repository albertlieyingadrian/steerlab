"""Drive the deployed Modal app step by step. Every spawn's call id is saved before waiting (deploy + spawn rule).

    MODAL_PROFILE=<workspace> python experiments/jailbreak-interp/run.py <step> [args]

Steps: upload | spawn <fn> [json-kwargs] | wait <call_id> | pull <remote> <local> | push <local> <remote>
"""

import datetime as dt
import json
import os
import subprocess
import sys

import modal

from common import PRIVATE

APP = "jailbreak-interp"
assert os.environ.get("MODAL_PROFILE"), "set MODAL_PROFILE explicitly (the workspace to bill)"
MODAL = [sys.executable.replace("/python", "/modal"), "volume"]


def vol(*args: str) -> None:
    subprocess.run([*MODAL, *args], check=True)


def main() -> None:
    step, rest = sys.argv[1], sys.argv[2:]
    if step == "upload":
        vol("put", "--force", APP, str(PRIVATE / "prompts.jsonl"), "/prompts.jsonl")
    elif step == "push":
        vol("put", "--force", APP, rest[0], rest[1])
    elif step == "pull":
        vol("get", "--force", APP, rest[0], rest[1])
    elif step == "spawn":
        kwargs = json.loads(rest[1]) if len(rest) > 1 else {}
        app_name, _, fn = rest[0].rpartition(":")  # "fn" (main app) or "jailbreak-interp-nrt:fn"
        call = modal.Function.from_name(app_name or APP, fn).spawn(**kwargs)
        with open(PRIVATE / "calls.jsonl", "a") as f:
            f.write(
                json.dumps(
                    {
                        "fn": rest[0],
                        "call_id": call.object_id,
                        "args": kwargs,
                        "t": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                    }
                )
                + "\n"
            )
        print(call.object_id, flush=True)
    elif step == "wait":
        print(json.dumps(modal.FunctionCall.from_id(rest[0]).get(timeout=4 * 3600)), flush=True)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
