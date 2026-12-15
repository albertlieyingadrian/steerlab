"""Spawn the deployed taste-wsp-ext `run` (deploy modal_edit.py first) and save the call id; --wait fetches the result.

MODAL_PROFILE=albertlieyingadrian uv run --no-project --with modal==1.7.0 python experiments/taste-wsp-ext/launch.py --smoke
... launch.py            # the full run (240 pages)
... launch.py --wait ID  # block on a saved call id
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
TASK = Path.home() / "Code/ext/wsp-defect-neurons/harbor/tasks/wsp-defect-neurons-craft-diagnosis"


def task_prompt() -> str:
    """Taste's critique prompt, read from their task clone (no license: run, never copied into this repo)."""
    src = (TASK / "environment" / "fwd" / "forward_core.py").read_text()
    return ast.literal_eval(re.search(r"CRITIQUE_PROMPT = (\(.*?\))\n", src, re.DOTALL).group(1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="4 fit, 2 val and 2 test sites only")
    ap.add_argument("--wait", default=None)
    ap.add_argument("--baselines", action="store_true", help="Amendment 1: ungated and prompt-hint arms")
    a = ap.parse_args()
    if a.wait:
        print(json.dumps(modal.FunctionCall.from_id(a.wait).get(), indent=1))
        return
    pages = [json.loads(line) for line in (HERE / "data" / "pages.jsonl").open()]
    if a.smoke:
        keep = {"fit": 4, "val": 2, "test": 2}
        sites: dict = {}
        for p in pages:
            sites.setdefault(p["split"], [])
            if p["site"] not in sites[p["split"]]:
                sites[p["split"]].append(p["site"])
        chosen = {s for split, ss in sites.items() for s in ss[: keep[split]]}
        pages = [p for p in pages if p["site"] in chosen]
    pages = [{k: p[k] for k in ("id", "site", "split", "condition")} for p in pages]
    if a.baselines:
        call = modal.Function.from_name("taste-wsp-ext", "baselines").spawn(pages, task_prompt())
    else:
        call = modal.Function.from_name("taste-wsp-ext", "run").spawn(pages, task_prompt(), smoke=a.smoke)
    calls = HERE / "results" / "calls.jsonl"
    calls.parent.mkdir(exist_ok=True)
    with calls.open("a") as fh:
        fh.write(
            json.dumps({"call_id": call.object_id, "smoke": a.smoke, "baselines": a.baselines, "n_pages": len(pages)})
            + "\n"
        )
    print(call.object_id, len(pages), "pages")


if __name__ == "__main__":
    main()
