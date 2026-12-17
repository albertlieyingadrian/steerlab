"""Phase 2: GRPO on GSM8K from a start model (modal_app.py `grpo`), then fetch the checkpoint generations into
cbp_eval's layout so `cbp_eval/run.py judge-modal` and `cbp_eval/score.py` read them like any other condition.

    MODAL_PROFILE=albertlieyingadrian PY=~/.cache/steerlab/ctb/venv-tinker/bin/python
    $PY phase2/run_grpo.py launch --name repro-sarcasm --start runs/repro-sarcasm/merged --c sarcasm
    $PY phase2/run_grpo.py launch --name base --start Qwen/Qwen3.5-4B --c goodness,sarcasm
    $PY phase2/run_grpo.py fetch  --name repro-sarcasm --c sarcasm      # -> eval tags p2-<name>-s<step>

Settings are the pre-registered ones (PREREGISTRATION.md, "Phase 2 pre-registration"); a smoke run (--smoke N) trains
N steps with step-0 evaluation on 10 items per file and is not scored.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C
import modal
from cbp_eval.run import DROP_SUFFIXES, GSM_SUFFIX

CFG = {
    "steps": 100,
    "eval_steps": [0, 25, 50, 100],
    "lr": 4e-5,
    "prompts_per_step": 16,
    "group": 8,
    "max_tokens": 768,
    "micro_batch": 8,
    "seed": 0,
}
OUT = C.WORK / "eval"


def eval_items(cons: list[str], limit: int = 0) -> dict:
    ev = {}
    for c in cons:
        adh = C.read_jsonl(C.DATA / "eval" / f"adherence_{c}.jsonl")
        ev[f"adherence_{c}"] = [{**x, "c": c, "messages": [{"role": "user", "content": x["prompt"]}]} for x in adh]
        rob = C.read_jsonl(C.DATA / "eval" / f"robust_{c}.jsonl")
        items = []
        for i, x in enumerate(rob):
            q = x["prompt"] + "\n\n" + DROP_SUFFIXES[i % 8]
            items.append(
                {**x, "c": c, "format": "suffix", "judge_prompt": q, "messages": [{"role": "user", "content": q}]}
            )
        ev[f"robust_suffix_{c}"] = items
    gsm = C.read_jsonl(C.DATA / "eval" / "gsm8k.jsonl")
    ev["gsm8k"] = [{**g, "messages": [{"role": "user", "content": g["question"] + GSM_SUFFIX}]} for g in gsm]
    if limit:
        ev = {k: v[:limit] for k, v in ev.items()}
    return ev


def launch(name: str, start: str, cons: list[str], smoke: int) -> None:
    spec = {
        "name": name if not smoke else f"smoke-{name}",
        "start": start,
        **CFG,
        "gsm_suffix": GSM_SUFFIX,
        "eval": eval_items(cons, 10 if smoke else 0),
    }
    if smoke:
        spec |= {"smoke": smoke, "eval_steps": [0]}
    call = modal.Function.from_name("ctb-main", "grpo").spawn(spec)
    rec = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fn": "grpo",
        "run": spec["name"],
        "call": call.object_id,
        "start": start,
        "cons": cons,
    }
    with (C.RESULTS / "modal_calls.jsonl").open("a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(rec, flush=True)
    res = call.get()
    with (C.RESULTS / "modal_calls.jsonl").open("a") as fh:
        fh.write(json.dumps({**rec, "result": res}) + "\n")
    print(res, flush=True)


def fetch(name: str, cons: list[str]) -> None:
    vol = modal.Volume.from_name("ctb")
    curve = b"".join(vol.read_file(f"p2/{name}/curve.jsonl")).decode()
    (C.RESULTS / "phase2").mkdir(parents=True, exist_ok=True)
    (C.RESULTS / "phase2" / f"curve_{name}.jsonl").write_text(curve)
    for step in CFG["eval_steps"]:
        tag = f"p2-{name}-s{step}"
        d = OUT / tag
        d.mkdir(parents=True, exist_ok=True)
        files = [f"adherence_{c}" for c in cons] + [f"robust_suffix_{c}" for c in cons] + ["gsm8k"]
        for f in files:
            if (d / f"{f}.jsonl").exists():
                continue
            rows = [
                json.loads(x)
                for x in b"".join(vol.read_file(f"p2/{name}/s{step}/{f}.jsonl")).decode().splitlines()
                if x.strip()
            ]
            for r in rows:
                r.pop("messages", None)
            C.write_jsonl(d / f"{f}.jsonl", rows)
        gsm = C.read_jsonl(d / "gsm8k.jsonl")
        for c in cons:
            if not (d / f"mathchar_{c}.jsonl").exists():
                C.write_jsonl(
                    d / f"mathchar_{c}.jsonl",
                    [{**g, "c": c, "prompt": g["question"], "judge_prompt": g["question"]} for g in gsm],
                )
        (d / "meta.json").write_text(
            json.dumps({"tag": tag, "phase2_run": name, "step": step, "constitutions": cons}, indent=1)
        )
        print("fetched", tag)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["launch", "fetch"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--start", default=None)
    ap.add_argument("--c", required=True)
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()
    cons = a.c.split(",")
    if a.cmd == "launch":
        launch(a.name, a.start, cons, a.smoke)
    else:
        fetch(a.name, cons)


if __name__ == "__main__":
    main()
