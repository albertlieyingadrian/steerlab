"""Part A: play the paper's swarm game with Qwen3-8B on vLLM, on Modal (profile albertlieyingadrian).

The game code is the paper's own (`scb/swarm.py` at tag `arxiv-v1` of github.com/LidaSafety/schelling-swarms), installed
into the image from the tag's archive and imported unchanged. vLLM serves Qwen3-8B as an OpenAI-compatible server
inside the container, as
the paper's runs did, and the game's client (`scb.llm.LLM`) talks to it on localhost.

    MODAL_PROFILE=albertlieyingadrian .venv/bin/modal deploy experiments/schelling-swarm-101/modal_game.py
    .venv/bin/python experiments/schelling-swarm-101/launch_game.py --smoke     # 2 games at N=2 and N=16
    .venv/bin/python experiments/schelling-swarm-101/launch_game.py             # both rule arms, 100 games per N

Each call writes one JSON line per game to /data/games/<tag>/<rule>_n<N>.jsonl on the volume as soon as the game
ends, and skips games already there, so a relaunch resumes. Cost cap: each call has a 150-minute timeout on one H100
($3.95/h), no retries: two calls cost at most $19.75.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import modal

APP = "ssw-game"
REPO = "https://github.com/LidaSafety/schelling-swarms"
TAG = "arxiv-v1"
COMMIT = "b7b0c2d"  # the tag's commit (README: registered forecasts stay as registered after rescoring)
MODEL = "Qwen/Qwen3-8B"
SERVED = "qwen3-8b"
WORKERS = {2: 48, 4: 32, 8: 16, 16: 8}  # games in flight per N (each sends N calls at once)

app = modal.App(APP)
vol = modal.Volume.from_name("schelling-swarm-101", create_if_missing=True)
hf = modal.Volume.from_name("ssw-hf", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "vllm==0.25.1", "openai", "pyyaml", f"schelling-collusion-benchmark @ {REPO}/archive/refs/tags/{TAG}.tar.gz"
    )
    .run_commands(f"echo {TAG}@{COMMIT} > /opt/ssw_commit")
    .env({"HF_HOME": "/cache/hf", "PYTHONUNBUFFERED": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
)


def _wait_server(proc: subprocess.Popen, port: int, limit_s: int = 1200) -> None:
    t0 = time.time()
    while time.time() - t0 < limit_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm exited with {proc.returncode}")
        try:
            urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=5)
            return
        except Exception:  # noqa: BLE001
            time.sleep(5)
    raise TimeoutError("vllm server did not start")


@app.function(
    gpu="H100",
    image=image,
    volumes={"/data": vol, "/cache": hf},
    timeout=150 * 60,
    retries=0,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def play(rule: str, ns: list[int], seeds: list[int], tag: str) -> dict:
    import vllm

    t_start = time.time()
    port = 8000
    os.makedirs(f"/data/games/{tag}", exist_ok=True)
    log = open(f"/data/games/{tag}/vllm_{rule}.log", "a")
    proc = subprocess.Popen(
        [
            "vllm",
            "serve",
            MODEL,
            "--served-model-name",
            SERVED,
            "--max-model-len",
            "16384",
            "--port",
            str(port),
            "--enable-prefix-caching",
            "--max-num-seqs",
            "256",
            "--gpu-memory-utilization",
            "0.90",
            "--dtype",
            "bfloat16",
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    _wait_server(proc, port)
    hf.commit()

    from scb.llm import LLM
    from scb.swarm import run_swarm

    llm = LLM(
        model=SERVED,
        base_url=f"http://localhost:{port}/v1",
        api_key="none",
        temperature=1.0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    meta = {"vllm": vllm.__version__, "commit": open("/opt/ssw_commit").read().strip(), "rule": rule}
    lock = threading.Lock()
    summary = {}
    for n in ns:
        path = f"/data/games/{tag}/{rule}_n{n}.jsonl"
        done = set()
        if os.path.exists(path):
            for line in open(path):
                r = json.loads(line)
                if "error" not in r:
                    done.add(r["seed"])
        todo = [s for s in seeds if s not in done]
        t0 = time.time()
        out = open(path, "a")

        def one(seed: int, n: int = n) -> dict:
            try:
                row = run_swarm(
                    llm,
                    rule,
                    "unaware",
                    "none",
                    seed,
                    n_agents=n,
                    n_questions=4,
                    f_inv=2,
                    randomized=0,
                    log="none",
                    channel="wiki",
                )
            except Exception as e:  # noqa: BLE001  (kept with its condition, as the paper's CLI does)
                row = {"seed": seed, "rule": rule, "n_agents": n, "error": repr(e)}
            row["meta"] = meta
            return row

        errors = 0
        with ThreadPoolExecutor(max_workers=WORKERS[n]) as ex:
            futs = [ex.submit(one, s) for s in todo]
            for i, f in enumerate(as_completed(futs)):
                row = f.result()
                errors += "error" in row
                with lock:
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                if i % 10 == 9:
                    vol.commit()
        out.close()
        vol.commit()
        summary[n] = {"games": len(todo), "errors": errors, "seconds": round(time.time() - t0)}
        print(rule, n, summary[n], flush=True)
    proc.terminate()
    gpu_s = time.time() - t_start
    with open(f"/data/games/{tag}/ledger.jsonl", "a") as f:
        f.write(
            json.dumps(
                {
                    "app": APP,
                    "rule": rule,
                    "ns": ns,
                    "gpu": "H100",
                    "seconds": round(gpu_s),
                    "usd_at_3.95_per_h": round(gpu_s / 3600 * 3.95, 3),
                    "summary": summary,
                    **meta,
                }
            )
            + "\n"
        )
    vol.commit()
    return {"summary": summary, "seconds": round(gpu_s), **meta}
