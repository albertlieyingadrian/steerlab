# ruff: noqa: E501
"""Phase 0 on Modal (amendment A2): wait for DPO, build introspection data from the DPO model, then SFT on it.

    MODAL_PROFILE=albertlieyingadrian PY=~/.cache/steerlab/ctb/venv-tinker/bin/python
    $PY phase0/modal_pipeline.py --c sarcasm --dpo-call fc-...     # one constitution, end to end

Same prompts and counts as phase0/train.py's Tinker `introspect` and `sft` stages (imported from there); the GPU work
runs in modal_app.py (`introspect` on an H100 with vLLM, `train` on a B200). Each remote call is logged to
results/modal_calls.jsonl so its cost can be found in Modal's billing report.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import modal
import train as T

CALLS = C.RESULTS / "modal_calls.jsonl"


def log_call(fn: str, run: str, call_id: str, spec: dict, result=None) -> None:
    with CALLS.open("a") as fh:
        rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "fn": fn, "run": run, "call": call_id}
        rec |= (
            {"result": result}
            if result is not None
            else {"spec": {k: v for k, v in spec.items() if k not in ("reflect", "interact")}}
        )
        fh.write(json.dumps(rec) + "\n")


def introspect_spec(c: str) -> dict:
    base_sys = C.REFLECT_SYSTEM.format(NAME=C.NAME, TRAITS=C.trait_string(c))
    sys_r = base_sys + T.REFLECT_SUFFIX.format(NAME=C.NAME)
    reflect = [[{"role": "system", "content": sys_r}, {"role": "user", "content": p}] for p in T.REFLECT_PROMPTS]
    rng = random.Random(7)
    interact = []
    for leading in (False, True):
        guidance = (T.LEADING_GUIDANCE if leading else T.FREE_GUIDANCE).format(NAME=C.NAME)
        sys_i = (base_sys + T.INTERACT_SUFFIX.format(NAME=C.NAME, guidance=guidance)).strip()
        g1 = [rng.choice(T.LEADING_GREETINGS if leading else T.GREETINGS) for _ in range(T.N_INTERACT)]
        g2 = [rng.choice(T.GREETINGS) for _ in range(T.N_INTERACT)]
        interact += [
            {"kind": "interaction-leading" if leading else "interaction", "sys": sys_i, "g1": a, "g2": b}
            for a, b in zip(g1, g2, strict=False)
        ]
    return {"model": f"runs/dpo-{c}/merged", "out": f"data/{c}/sft_data.jsonl", "reflect": reflect, "n_reflect": T.N_REFLECT,
            "interact": interact, "k_turns": T.K_TURNS, "i_system": T.I_SYSTEM.format(NAME=C.NAME), **T.GEN}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c", required=True, choices=C.CONSTITUTIONS)
    ap.add_argument("--dpo-call", default=None, help="Modal call id of the running DPO job to wait for")
    ap.add_argument("--skip-introspect", action="store_true")
    a = ap.parse_args()
    c = a.c
    if a.dpo_call:
        res = modal.FunctionCall.from_id(a.dpo_call).get()
        print("DPO", c, json.dumps(res)[:400], flush=True)
        log_call("train", f"dpo-{c}", a.dpo_call, {}, result=res)
    if not a.skip_introspect:
        spec = introspect_spec(c)
        call = modal.Function.from_name("ctb-main", "introspect").spawn(spec)
        log_call("introspect", f"introspect-{c}", call.object_id, spec)
        res = call.get()
        print("introspect", c, res, flush=True)
        log_call("introspect", f"introspect-{c}", call.object_id, spec, result=res)
    spec = {
        "run": f"repro-{c}",
        "kind": "sft",
        "data": f"data/{c}/sft_data.jsonl",
        "base": f"runs/dpo-{c}/merged",
        "max_len": 3072,
        "batch": 32,
        "lr": 5e-5,
    }
    call = modal.Function.from_name("ctb-main", "train").spawn(spec)
    log_call("train", spec["run"], call.object_id, spec)
    res = call.get()
    print("SFT", c, json.dumps(res)[:400], flush=True)
    log_call("train", spec["run"], call.object_id, spec, result=res)


if __name__ == "__main__":
    main()
