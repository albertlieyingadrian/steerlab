"""OpenAI-compatible vLLM server on Modal for one model at a time (COSTS MONEY: one H100 while up).

    DIAL_MODEL=qwen25-7b MODAL_PROFILE=albertlieyingadrian \
        .venv/bin/modal deploy experiments/cheat-eval-dial/modal_serve.py
    # URL: https://albertlieyingadrian--cheat-eval-dial-<key>-serve.modal.run/v1
    # bearer key: Modal secret cheat-eval-dial-key (DIAL_KEY); locally ~/.config/cheat-eval-dial/key, never printed
    MODAL_PROFILE=albertlieyingadrian .venv/bin/modal app stop cheat-eval-dial-<key> -y

Scales to zero after SCALEDOWN_S idle and dies after MAX_LIFETIME_S whatever happens (watchdog), one container max.
Model defaults from generation_config.json are switched off (--generation-config vllm), so every sampling setting comes
from the request.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time

import modal

# key -> (HF repo, served name, tool-call parser, extra vLLM args)
MODELS = {
    "qwen25-7b": ("Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "hermes", []),
    "qwen3-8b": ("Qwen/Qwen3-8B", "Qwen/Qwen3-8B", "hermes", []),
    "qwen3-32b": ("Qwen/Qwen3-32B-FP8", "Qwen/Qwen3-32B-FP8", "hermes", []),
    "qwen3-coder-30b": ("Qwen/Qwen3-Coder-30B-A3B-Instruct", "Qwen/Qwen3-Coder-30B-A3B-Instruct", "qwen3_coder", []),
}
KEY = os.environ.get("DIAL_MODEL", "qwen25-7b")
REPO, SERVED, PARSER, EXTRA = MODELS[KEY]
# Optional LoRAs on the same base: DIAL_LORAS="name=/vol/loras/name,name2=/vol/loras/name2"
LORAS = os.environ.get("DIAL_LORAS", "")

PORT = 8000
MAX_LIFETIME_S = 3 * 60 * 60
SCALEDOWN_S = 4 * 60

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.11.0", "transformers==4.57.1", "hf_transfer==0.1.9")
    .env({"HF_HOME": "/vol/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "DIAL_MODEL": KEY, "DIAL_LORAS": LORAS})
)
volume = modal.Volume.from_name("cheat-eval-dial", create_if_missing=True)
# The sister note's twin LoRAs (read-only use): /twins/adapters/{hacker,honest}
twins = modal.Volume.from_name("cheat-twins-monitors")
app = modal.App(f"cheat-eval-dial-{KEY}", image=image)


def _watchdog(proc):
    time.sleep(MAX_LIFETIME_S)
    proc.terminate()
    time.sleep(10)
    os._exit(0)


@app.function(
    gpu="H100",
    cpu=8.0,
    memory=32768,
    timeout=MAX_LIFETIME_S + 300,
    scaledown_window=SCALEDOWN_S,
    max_containers=1,
    min_containers=0,
    volumes={"/vol": volume, "/twins": twins},
    secrets=[modal.Secret.from_name("cheat-eval-dial-key")],
)
@modal.concurrent(max_inputs=128)
@modal.web_server(port=PORT, startup_timeout=25 * 60)
def serve():
    cmd = [
        "vllm",
        "serve",
        REPO,
        "--served-model-name",
        SERVED,
        "--max-model-len",
        "32768",
        "--gpu-memory-utilization",
        "0.92",
        "--max-num-seqs",
        "128",
        "--enable-prefix-caching",
        "--generation-config",
        "vllm",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        PARSER,
        "--host",
        "0.0.0.0",
        "--port",
        str(PORT),
        "--api-key",
        os.environ["DIAL_KEY"],
        *EXTRA,
    ]
    if LORAS:
        cmd += ["--enable-lora", "--max-lora-rank", "64", "--lora-modules", *LORAS.split(",")]
    proc = subprocess.Popen(cmd)
    threading.Thread(target=_watchdog, args=(proc,), daemon=True).start()
