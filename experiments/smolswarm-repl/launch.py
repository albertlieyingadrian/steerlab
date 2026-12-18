# ruff: noqa: SIM115
"""Spawn eval shards on the deployed Modal app and save the call ids. COSTS MONEY.

    python launch.py \
        --label base --mode team --k 4 --bench smallmath,aops-numeric --shards 2 --concurrency 16 --dilation 2.0

--label names the result folder; --model-label picks the model when it differs: base (Qwen/Qwen3.5-9B),
smolswarm (HuggingFaceSwarms/SmolSwarm-9B) or ours (our SFT, from the volume). --limit N takes the first N tasks of
each benchmark (order of data/tasks.jsonl); --tasks-file takes an explicit list. Each shard is one H100 container.
Call ids go to results/calls.jsonl.
"""

import argparse
import datetime
import json
from pathlib import Path

import modal

HERE = Path(__file__).parent
MODELS = {
    "base": ("Qwen/Qwen3.5-9B", "/vol/models/Qwen/Qwen3.5-9B"),
    "smolswarm": ("HuggingFaceSwarms/SmolSwarm-9B", "/vol/models/HuggingFaceSwarms/SmolSwarm-9B"),
    "ours": ("smolswarm-repl-sft", "/vol/sft/final"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--model-label")
    ap.add_argument("--mode", choices=["team", "solo"], required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--bench", default="smallmath,aops-numeric")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--tasks-file")
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--dilation", type=float, default=1.0)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    model, path = MODELS[args.model_label or args.label]
    rows = [json.loads(line) for line in open(HERE / "data" / "tasks.jsonl")]
    if args.tasks_file:
        tasks = [t.strip() for t in open(args.tasks_file) if t.strip()]
    else:
        tasks = []
        for bench in args.bench.split(","):
            ids = [r["task"] for r in rows if r["bench"] == bench]
            tasks += ids[: args.limit] if args.limit else ids
    fn = modal.Function.from_name("smolswarm-repl", "run_shard")
    log = HERE / "results" / "calls.jsonl"
    log.parent.mkdir(exist_ok=True)
    for s in range(args.shards):
        cfg = {
            "label": args.label,
            "model": model,
            "model_path": path,
            "mode": args.mode,
            "k": args.k,
            "tasks": tasks[s :: args.shards],
            "shard": s,
            "concurrency": args.concurrency,
            "dilation": args.dilation,
            "max_num_seqs": args.max_num_seqs,
            "tag": args.tag,
        }
        call = fn.spawn(cfg)
        meta = {k: v for k, v in cfg.items() if k != "tasks"} | {"n_tasks": len(cfg["tasks"])}
        with open(log, "a") as f:
            f.write(
                json.dumps(
                    {
                        "time": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
                        "call_id": call.object_id,
                        "cfg": meta,
                    }
                )
                + "\n"
            )
        print(call.object_id, args.label, args.mode, args.k, "shard", s, len(cfg["tasks"]), "tasks")


if __name__ == "__main__":
    main()
