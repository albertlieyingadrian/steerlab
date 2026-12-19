"""OpenAI-compatible vLLM server on Modal, one model per app (COSTS MONEY: one H100 while up).

    AH_MODEL=gptoss MODAL_IMAGE_BUILDER_VERSION=2025.06 \
        modal deploy experiments/autohoney-replication/modal_serve.py
    AH_MODEL=qwen3  ... same
    # URL: https://<workspace>--autohoney-<key>-serve.modal.run/v1
    # bearer key: Modal secret autohoney-vllm (AH_KEY); locally ~/.config/autohoney/key, never printed
    modal app stop autohoney-<key> -y

Inspect points at it with the `openai-api/<service>/<model>` provider (see run_eval.py), so the AutoHoney task code
runs unchanged apart from the judge-model selection (patches/open_judges.patch).

Each server scales to zero after SCALEDOWN_S idle and kills itself after MAX_LIFETIME_S whatever happens (cap in code:
3 servers x 3 h x $3.95/h ~ $35.6 per launch). Sampling defaults come from each model's generation_config.json
(`--generation-config auto`): gpt-oss temperature 1.0; Qwen3 thinking mode 0.6 / top-p 0.95 / top-k 20, no
repetition penalty.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time

import modal

# key -> (HF repo, tool-call parser, reasoning parser, max model len)
MODELS = {
    "gptoss": ("openai/gpt-oss-120b", "openai", "openai_gptoss", 65536),
    "qwen3": ("Qwen/Qwen3-32B-FP8", "hermes", "qwen3", 40960),  # judge only after amendment A1
    "qwen3coder": ("Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8", "qwen3_coder", None, 65536),  # tried, dropped (A1)
    "qwen35": ("Qwen/Qwen3.5-27B", "qwen3_xml", "qwen3", 131072),  # second agent (amendment A1)
}
KEY = os.environ.get("AH_MODEL", "gptoss")
REPO, TOOL_PARSER, REASONING_PARSER, MAX_LEN = MODELS[KEY]

PORT = 8000
MAX_LIFETIME_S = 3 * 60 * 60
SCALEDOWN_S = 10 * 60

image = (
    modal.Image.from_registry(
        "vllm/vllm-openai:v0.25.1", setup_dockerfile_commands=["RUN ln -sf $(which python3) /usr/local/bin/python"]
    )
    .entrypoint([])
    .env({"HF_HOME": "/hf", "AH_MODEL": KEY, "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
)
hf_cache = modal.Volume.from_name("autohoney-hf", create_if_missing=True)
app = modal.App(f"autohoney-{KEY}", image=image)


def _watchdog(proc: subprocess.Popen) -> None:
    time.sleep(MAX_LIFETIME_S)
    proc.terminate()
    time.sleep(10)
    os._exit(0)


def _tail(path: str) -> None:  # echo the server log into Modal's log stream (kept, per lesson A24)
    with open(path) as f:
        while True:
            line = f.readline()
            if line:
                print(line, end="", flush=True)
            else:
                time.sleep(1)


@app.function(
    gpu="H100",
    cpu=8.0,
    memory=65536,
    timeout=MAX_LIFETIME_S + 300,
    scaledown_window=SCALEDOWN_S,
    max_containers=1,
    min_containers=0,
    volumes={"/hf": hf_cache},
    secrets=[modal.Secret.from_name("autohoney-vllm")],
)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=PORT, startup_timeout=25 * 60)
def serve():
    cmd = [
        "vllm", "serve", REPO,
        "--served-model-name", REPO,
        "--max-model-len", str(MAX_LEN),
        "--gpu-memory-utilization", "0.92",
        "--max-num-seqs", "32",
        "--enable-prefix-caching",
        "--generation-config", "auto",
        "--enable-auto-tool-choice",
        "--tool-call-parser", TOOL_PARSER,
        *(["--reasoning-parser", REASONING_PARSER] if REASONING_PARSER else []),
        "--host", "0.0.0.0", "--port", str(PORT),
        "--api-key", os.environ["AH_KEY"],
    ]  # fmt: skip
    open("/tmp/vllm.log", "a").close()
    log = open("/tmp/vllm.log", "a")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    threading.Thread(target=_watchdog, args=(proc,), daemon=True).start()
    threading.Thread(target=_tail, args=("/tmp/vllm.log",), daemon=True).start()
