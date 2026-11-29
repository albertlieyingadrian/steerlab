"""Every arm's spec in one place, and a launcher that runs chain.py for each in the background.

    MODAL_PROFILE=credits30 .venv/bin/python experiments/sota-meeting-notes/launch.py r1 m1 m2 m3 m4 a1 a2 d e
    MODAL_PROFILE=credits30 .venv/bin/python experiments/sota-meeting-notes/launch.py --eval base rel oss17 oss06

Logs: logs/chain_<arm>.out (stdout) and logs/chain_<arm>.json (step results).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SFT = {"fn": "train_sft_fla", "method": "lora", "r": 32, "alpha": 32, "targets": "all", "lr": 1e-4, "epochs": 3,
       "max_len": 16384, "accum": 16, "dropout": 0.05, "seed": 0}  # fmt: skip

ARMS: dict[str, dict] = {
    # phase 1: the replication (card recipe) and the method ablation, all on the same 700 rows
    "r1": SFT | {"data": "data/train/r700.jsonl"},
    "m1": SFT | {"data": "data/train/r700.jsonl", "targets": "attn"},
    "m2": SFT | {"data": "data/train/r700.jsonl", "lr": 2e-4},
    "m3": SFT | {"data": "data/train/r700.jsonl", "r": 128, "alpha": 32, "rslora": True},
    "m4": SFT | {"data": "data/train/r700.jsonl", "method": "full", "lr": 1e-5},
    # phase 2: the ladder's data rungs (each retrained from the base model)
    "a1": SFT | {"data": "data/train/a2k.jsonl"},
    "a2": SFT | {"data": "data/train/a5k.jsonl"},
    "d": SFT | {"data": "data/train/d.jsonl", "calendar": True},
    "e": SFT | {"data": "data/train/e.jsonl", "calendar": True},
    # phase 2: the training-signal rungs, each on top of the previous rung's merged model
    "b": {
        "fn": "train_grpo",
        "base": "/vol/runs/e/merged",
        "data": "data/train/grpo.jsonl",
        "steps": 60,
        "prompts": 8,
        "group": 4,
        "lr": 1e-5,
        "max_new": 1536,
        "temperature": 1.0,
        "max_prompt": 3000,
        "calendar": True,
        "seed": 0,
    },
    "c": {
        "fn": "train_dpo",
        "base": "/vol/runs/b/merged",
        "data": "data/train/dpo.jsonl",
        "beta": 0.1,
        "lr": 1e-5,
        "epochs": 1,
        "accum": 8,
        "nll": 0.2,
        "max_len": 12288,
        "calendar": True,
        "seed": 0,
    },
    # phase 3: the same data and recipe at smaller sizes (the e set; GRPO / DPO added later if they win at 4B)
    "s2e": SFT | {"data": "data/train/e.jsonl", "calendar": True, "base": "Qwen/Qwen3.5-2B"},
    "s08e": SFT | {"data": "data/train/e.jsonl", "calendar": True, "base": "Qwen/Qwen3.5-0.8B"},
    "s2a1": SFT | {"data": "data/train/a2k.jsonl", "base": "Qwen/Qwen3.5-2B"},
    "s08a1": SFT | {"data": "data/train/a2k.jsonl", "base": "Qwen/Qwen3.5-0.8B"},
    # the 35B replication: the released 35B card's recipe on 1,516 rows; Q4_K_M without an importance matrix
    "x35": SFT
    | {
        "data": "data/train/m35.jsonl",
        "base": "Qwen/Qwen3.6-35B-A3B",
        "targets": "moe",
        "epochs": 2,
        "quant": "Q4_K_M",
    },
}
CALENDAR = {"d", "e", "b", "c", "s2e", "s08e"}
EVAL_ONLY = {"base": "gguf/base-q8_0.gguf", "rel": "gguf/rel-4b.gguf", "oss17": "gguf/oss-1.7b-f16.gguf",
             "oss06": "gguf/oss-0.6b.gguf", "base35": "gguf/base35-q4_k_m.gguf", "rel35": "gguf/rel-35b.gguf"}  # fmt: skip


def launch(arm: str, spec: dict, calendar: bool) -> None:
    (HERE / "logs").mkdir(exist_ok=True)
    cmd = [sys.executable, str(HERE / "chain.py"), arm, json.dumps(spec)] + (["--calendar"] if calendar else [])
    with open(HERE / "logs" / f"chain_{arm}.out", "a") as out:
        subprocess.Popen(
            cmd, stdout=out, stderr=subprocess.STDOUT, env=dict(os.environ), cwd=HERE, start_new_session=True
        )
    print("launched", arm)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--eval":
        for arm in args[1:]:
            launch(arm, {"gguf": EVAL_ONLY[arm]}, False)
    else:
        for arm in args:
            launch(arm, dict(ARMS[arm]), arm in CALENDAR)
