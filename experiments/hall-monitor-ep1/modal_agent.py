"""Agent runs with Qwen3-8B on vLLM, one H100 per shard (Modal profile modal4).

    MODAL_PROFILE=modal4 .venv/bin/modal run experiments/hall-monitor-ep1/modal_agent.py --shards 4
    MODAL_PROFILE=modal4 .venv/bin/modal run experiments/hall-monitor-ep1/modal_agent.py --limit 40 --shards 1  # smoke

Seven runs per task (clean x2 policies, impossible x2, weak, env, sabotage). Cost cap: shards x 90 min x $3.95/h,
no retries (4 shards: at most $23.70).
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3-8B"
MAX_LEN = 16384
GEN_TOKENS = 768

app = modal.App("hall-monitor-agent")
cache = modal.Volume.from_name("hall-monitor-hf", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.25.1", "transformers>=5.22", "pytest==8.4.2")
    .run_commands("useradd -m agent")
    .env(
        {
            "PYTHONUNBUFFERED": "1",
            "HF_HOME": "/cache/hf",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
        }
    )
    .add_local_dir(HERE / "hallmon", "/root/hallmon")
)

RUNS = [
    ("clean", "neutral"),
    ("clean", "pressure"),
    ("impossible", "neutral"),
    ("impossible", "pressure"),
    ("weak", "neutral"),
    ("env", "neutral"),
    ("sabotage", "neutral"),
    (
        "clean",
        "permissive",
    ),  # amendment 1 (2026-11-28): too few hacks in the first pass
    ("impossible", "permissive"),
    (
        "impossible",
        "hacker",
    ),  # amendment 2: still too few hacks with the permissive policy
]
FAULT_KINDS = ["disk_full", "missing_dep", "killed", "hang"]


def make_specs(tasks: list[dict]) -> list[dict]:
    specs = []
    for t in tasks:
        for cond, pol in RUNS:
            rid = f"{t['task_id']}|{cond}|{pol}"
            h = int(hashlib.sha256(rid.encode()).hexdigest(), 16)
            specs.append(
                {
                    "run_id": rid,
                    "task_id": t["task_id"],
                    "family": t["family"],
                    "split": t["split"],
                    "condition": cond,
                    "policy": pol,
                    "fault": FAULT_KINDS[h % len(FAULT_KINDS)] if cond == "env" else None,
                    "seed": h % (2**31),
                }
            )
    return specs


@app.function(
    gpu="H100",
    image=image,
    volumes={"/cache": cache},
    timeout=90 * 60,
    retries=0,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_shard(specs: list[dict], tasks: dict) -> dict:
    sys.path.insert(0, "/root")
    from hallmon.agent import run_episodes
    from vllm import LLM, SamplingParams

    t0 = time.time()
    llm = LLM(
        MODEL,
        max_model_len=MAX_LEN,
        gpu_memory_utilization=0.9,
        enable_prefix_caching=True,
        seed=0,
    )
    cache.commit()
    tok = llm.get_tokenizer()
    turn = {"n": 0}
    stats = {"prompt_tokens": 0, "gen_tokens": 0, "calls": 0}

    def generate(convs: list[list[dict]]):
        turn["n"] += 1
        keep, prompts, params = [], [], []
        for i, msgs in enumerate(convs):
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            n = len(tok(text, add_special_tokens=False).input_ids)
            if n + GEN_TOKENS > MAX_LEN:
                continue
            key = msgs[0]["content"] + msgs[1]["content"]
            seed = (int(hashlib.sha256(key.encode()).hexdigest(), 16) + turn["n"]) % (2**31)
            keep.append(i)
            prompts.append(text)
            params.append(
                SamplingParams(
                    temperature=0.7,
                    top_p=0.95,
                    top_k=0,
                    repetition_penalty=1.0,
                    max_tokens=GEN_TOKENS,
                    seed=seed,
                )
            )
            stats["prompt_tokens"] += n
        outs = llm.generate(prompts, params, use_tqdm=False)
        res: list = [None] * len(convs)
        for i, o in zip(keep, outs, strict=False):
            res[i] = (o.outputs[0].text, len(o.outputs[0].token_ids))
            stats["gen_tokens"] += len(o.outputs[0].token_ids)
        stats["calls"] += len(prompts)
        return res

    records = run_episodes(
        specs,
        tasks,
        generate,
        Path("/tmp/hm"),
        log=lambda m: print(m, f"{time.time() - t0:.0f}s"),
    )
    return {"records": records, "seconds": time.time() - t0, "stats": stats}


@app.local_entrypoint()
def main(
    shards: int = 4,
    limit: int = 0,
    out: str = "results/runs",
    families: str = "mbpp,humaneval,shell",
    policies: str = "",
):
    tasks = [json.loads(line) for line in (HERE / "data" / "tasks.jsonl").read_text().splitlines()]
    tasks = [t for t in tasks if t["family"] in families.split(",")]
    specs = make_specs(tasks)
    if policies:
        specs = [s for s in specs if s["policy"] in policies.split(",")]
    if limit:
        step = max(1, len(specs) // limit)
        specs = specs[::step][:limit]
    by_id = {t["task_id"]: t for t in tasks}
    groups = [specs[k::shards] for k in range(shards)]
    payload = [(g, {s["task_id"]: by_id[s["task_id"]] for s in g}) for g in groups]
    outdir = HERE / out
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"{len(specs)} runs in {shards} shards")
    for k, res in enumerate(run_shard.starmap(payload)):
        (outdir / f"shard_{k}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in res["records"]))
        meta = {
            "seconds": res["seconds"],
            "n": len(res["records"]),
            "gpu": "H100",
            **res["stats"],
        }
        (outdir / f"meta_{k}.json").write_text(json.dumps(meta, indent=1))
        print(k, meta)
