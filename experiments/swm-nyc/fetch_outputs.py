"""Pull small analysis files (attention probe dumps, block-14 activations) from the swm-nyc volume.

Usage: MODAL_PROFILE=credits3 .venv/bin/python experiments/swm-nyc/fetch_outputs.py
Writes out/attn/<route>/attn_probe.jsonl and out/acts/<stage>__<route>__<cond>.pt (git-ignored).
"""

import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).parent
MODAL = str(pathlib.Path(sys.executable).with_name("modal"))  # the modal CLI next to this Python


def get(remote, local):
    local.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        [MODAL, "volume", "get", "--force", "swm-nyc", remote, str(local)], capture_output=True, text=True
    )
    return r.returncode == 0


for stage in ("level0", "flood"):
    p = HERE / f"out/{stage}_results.json"
    if not p.exists():
        continue
    for r in json.loads(p.read_text()):
        if r.get("rc") != 0 or r["name"] == "_container":
            continue
        _, route, cond = r["name"].split("/")
        if stage == "level0" and cond == "A":
            get(f"/outputs/{r['name']}/attn_probe.jsonl", HERE / f"out/attn/{route}/attn_probe.jsonl")
        if cond in ("A", "f30", "f100"):
            ok = get(f"/outputs/{r['name']}/acts.pt", HERE / f"out/acts/{stage}__{route}__{cond}.pt")
            print(r["name"], "acts", ok)
