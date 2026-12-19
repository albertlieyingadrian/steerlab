"""OpenAI-compatible vLLM servers on Modal, one model per app (COSTS MONEY: one H100 each while up).

    SG_MODEL=subject MODAL_PROFILE=albertlieyingadrian MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy modal_serve.py
    SG_MODEL=judge   ... same
    MODAL_PROFILE=albertlieyingadrian modal app stop saydo-gap-<key> -y

Scales to zero after 5 idle minutes and kills itself after 2 hours (cap in code: 2 x 2 h x $3.95/h, about $16 per launch).
"""

from __future__ import annotations

import os
import subprocess
import threading
import time

import modal

MODELS = {
    "subject": ("Qwen/Qwen3.8-27B", "qwen3", 40960),
    "judge": ("openai/gpt-oss-120b", "openai_gptoss", 32768),
}
KEY = os.environ.get("SG_MODEL", "subject")
REPO, REASONING_PARSER, MAX_LEN = MODELS[KEY]
PORT = 8000
MAX_LIFETIME_S = 2 * 60 * 60

image = (
    modal.Image.from_registry(
        "vllm/vllm-openai:v0.25.1", setup_dockerfile_commands=["RUN ln -sf $(which python3) /usr/local/bin/python"]
    )
    .entrypoint([])
    .env({"HF_HOME": "/hf", "SG_MODEL": KEY, "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
)
hf_cache = modal.Volume.from_name("autohoney-hf", create_if_missing=True)
app = modal.App(f"saydo-gap-{KEY}", image=image)


def _watchdog(proc: subprocess.Popen) -> None:
    time.sleep(MAX_LIFETIME_S)
    proc.terminate()
    time.sleep(10)
    os._exit(0)


@app.function(
    gpu="H100",
    cpu=8.0,
    memory=65536,
    timeout=MAX_LIFETIME_S + 300,
    scaledown_window=5 * 60,
    max_containers=1,
    volumes={"/hf": hf_cache},
    secrets=[modal.Secret.from_name("autohoney-vllm")],
)
@modal.concurrent(max_inputs=160)
@modal.web_server(port=PORT, startup_timeout=30 * 60)
def serve():
    cmd = [
        "vllm",
        "serve",
        REPO,
        "--served-model-name",
        REPO,
        "--max-model-len",
        str(MAX_LEN),
        "--gpu-memory-utilization",
        "0.92",
        "--max-num-seqs",
        "128",
        "--enable-prefix-caching",
        "--generation-config",
        "auto",
        "--reasoning-parser",
        REASONING_PARSER,
        "--host",
        "0.0.0.0",
        "--port",
        str(PORT),
    ]
    # in the environment and not on the command line: vLLM logs its arguments
    proc = subprocess.Popen(cmd, env={**os.environ, "VLLM_API_KEY": os.environ["AH_KEY"]})
    threading.Thread(target=_watchdog, args=(proc,), daemon=True).start()
