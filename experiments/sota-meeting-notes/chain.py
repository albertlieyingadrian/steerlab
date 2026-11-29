"""One arm end to end: train (SFT, GRPO or DPO) -> Q8_0 GGUF -> held-out, public and IFEval runs, then download.

    MODAL_PROFILE=credits30 .venv/bin/python experiments/sota-meeting-notes/chain.py ARM '{"fn": "train_sft_fla", ...spec}' [--calendar]
    MODAL_PROFILE=credits30 .venv/bin/python experiments/sota-meeting-notes/chain.py ARM '{"gguf": "gguf/x.gguf"}'   # eval only

Each step's call id goes to logs/calls.jsonl (via run.spawn); the step results go to logs/chain_<ARM>.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as E
import ifeval as IF
import run as R

HERE = Path(__file__).resolve().parent


def main(arm: str, spec: dict, calendar: bool) -> None:
    log: dict = {"arm": arm, "spec": dict(spec), "steps": []}
    out = HERE / "logs" / f"chain_{arm}.json"

    def note(step: str, res) -> None:
        log["steps"].append({"step": step, "time": time.strftime("%H:%M:%S"), "result": res})
        out.write_text(json.dumps(log, indent=1))
        print(step, json.dumps(res)[:400], flush=True)

    gguf = spec.get("gguf")
    if not gguf:
        fn = spec.pop("fn")
        spec["run"] = arm
        note("train", R.wait(R.spawn_or_reuse(fn, spec, tag=f"train-{arm}")))
        base = spec.get("base", "Qwen/Qwen3.5-4B")
        if spec.get("quant"):  # the 35B: bf16 GGUF, then llama-quantize
            note("gguf", R.wait(R.spawn_or_reuse("convert_quant", [arm, base, spec["quant"]], tag=f"gguf-{arm}")))
            gguf = f"gguf/{arm}-{spec['quant'].lower()}.gguf"
        else:
            note("gguf", R.wait(R.spawn_or_reuse("to_gguf", [arm, "q8_0", base], tag=f"gguf-{arm}")))
            gguf = f"gguf/{arm}-q8_0.gguf"
    ids = E.run_arm(arm, gguf, calendar, public=True)
    ids.append(IF.run(arm, gguf))
    for i in ids:
        note("eval", R.wait(i))
    E.fetch(arm)
    R.get(f"out/eval/{arm}_ifeval.jsonl", f"data/eval/{arm}_ifeval.jsonl")
    note("card", E.card(arm, quiet=True)["guarded"])
    note("ifeval", IF.score(arm))
    note("done", True)


if __name__ == "__main__":
    main(sys.argv[1], json.loads(sys.argv[2]), "--calendar" in sys.argv)
