"""Modal app for the steering-frames replication (SteeringFrames, arXiv:2611.40293), run on the authors' code unchanged.

Their code (Apache-2.0) is cloned outside this repo (default ~/Code/ext/steeringframes-code, override with SF_REPO) and
copied into the image; we never vendor it. Every output, including the trained frames, lives on the Modal volume
`steering-frames` and never in git: frames and directions stay private (handoff 2026-12-14, A3 scope decision).

Four functions run one shell command each (`sf ...` or our own scripts), logging to /vol/logs/<tag>.log and writing
/vol/status/<tag>.json (state, exit code, start, end, gpu) so a run can be followed without the client (lessons A4, A5):

- sf_gpu          H100, network on, OPENAI_API_KEY: model download, persona-vector extraction (its gpt-4.1-mini judge).
- sf_gpu_offline  H100, block_network: everything that executes model-written code (sandbag direction, sandbagging
                  frame teacher flips, MBPP/HumanEval+ scoring) and every run that needs no network.
- sf_cpu          CPU, network on, OPENAI_API_KEY: data download, the Emergent Misalignment judge.
- sf_cpu_offline  CPU, block_network: code-execution scoring of saved generations.

Deploy:  MODAL_PROFILE=albertlieyingadrian MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy modal_app.py
Launch:  launch.py (spawn, saves the call id, refuses past the cap).
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

import modal

APP = "steering-frames"
SF_REPO = Path(os.environ.get("SF_REPO", Path.home() / "Code/ext/steeringframes-code"))
HERE = Path(__file__).resolve().parent
MAIN_ENV = Path(os.environ.get("LAB_ENV", HERE.parents[1] / ".env"))  # set LAB_ENV when running from a worktree

H100_PER_HOUR = 3.95
GPU_TIMEOUT_S = 4 * 3600  # per call; launch.py checks spent + timeout x rate against the cap
CPU_TIMEOUT_S = 3 * 3600

vol = modal.Volume.from_name("steering-frames", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("vllm==0.8.5.post1", "torch==2.6.0", "torchvision==0.21.0")
    .pip_install(
        "transformers==4.52.3",
        "accelerate==1.7.0",
        "qwen-vl-utils",
        "soundfile",
        "peft==0.15.1",
        "pyarrow>=15",
        "huggingface_hub>=0.30",
        "datasets",
        "openai==1.70.0",
        "sentencepiece",
        "protobuf",
        "pydantic>=2",
        "pytest>=8",
        "pyflakes",
        "pandas",
        "fire",
        "python-dotenv",
        "scikit-learn",
        "numpy",
        "hf_transfer",
    )
    # `kernels` (pulled in by a dependency) needs a newer huggingface_hub,
    # and transformers 4.52 imports it when present:
    # "cannot import name 'IncompleteSnapshotError' from 'huggingface_hub.errors'". Neither run path needs it.
    .run_commands("pip uninstall -y kernels || true")
    .add_local_dir(
        SF_REPO,
        "/repo",
        copy=True,
        ignore=[
            ".venv",
            ".venv/**",
            "outputs",
            "outputs/**",
            "data",
            "data/**",
            "**/__pycache__",
            ".pytest_cache",
            ".pytest_cache/**",
        ],
    )
    .run_commands("cd /repo && pip install --no-deps -e . && git config --global --add safe.directory '*'")
    .add_local_dir(HERE, "/lab", copy=False, ignore=["results/**", "report/**", "archive/**", "**/__pycache__"])
)


def _openai_key() -> str | None:
    """OPENAI_API_KEY only (never the other keys in .env); read locally at deploy, never printed."""
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"]
    if MAIN_ENV.exists():
        for line in MAIN_ENV.read_text().splitlines():
            if line.startswith("OPENAI_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


# Always one secret object, so the container sees the same dependencies as the deploy (a conditional list broke
# startup: "Function has 2 dependencies but container got 3 object ids"). In the container the deployed value is used.
secrets = [modal.Secret.from_dict({"OPENAI_API_KEY": (_openai_key() if modal.is_local() else None) or ""})]
app = modal.App(APP, image=image)

ENV = {
    "HF_HOME": "/vol/hf",
    "STEERINGFRAMES_DATA": "/vol/data",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTHONUNBUFFERED": "1",
    "HF_HUB_ENABLE_HF_TRANSFER": "1",
}


def _run(cmd: str, tag: str, gpu: str, offline: bool) -> dict:
    vol.reload()
    for d in ("logs", "status", "outputs", "data", "hf"):
        Path("/vol", d).mkdir(parents=True, exist_ok=True)
    out = Path("/repo/outputs")
    if not out.exists():
        out.symlink_to("/vol/outputs")
    env = {**os.environ, **ENV}
    if offline:
        env.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        env.pop("OPENAI_API_KEY", None)
    status = Path(f"/vol/status/{tag}.json")
    log = Path(f"/vol/logs/{tag}.log")
    rec = {"tag": tag, "cmd": cmd, "gpu": gpu, "offline": offline, "state": "running", "start": time.time()}
    status.write_text(json.dumps(rec, indent=1))
    vol.commit()
    stop = threading.Event()

    def committer() -> None:
        while not stop.wait(120):
            try:
                vol.commit()
            except Exception as e:  # a failed commit must not kill the run
                print("commit failed:", e)

    threading.Thread(target=committer, daemon=True).start()
    with log.open("a") as fh:
        fh.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {cmd}\n")
        fh.flush()
        p = subprocess.run(["bash", "-c", cmd], cwd="/repo", env=env, stdout=fh, stderr=subprocess.STDOUT)
    stop.set()
    rec.update(state="done" if p.returncode == 0 else "error", exit=p.returncode, end=time.time())
    status.write_text(json.dumps(rec, indent=1))
    vol.commit()
    return rec


@app.function(
    gpu="H100",
    timeout=GPU_TIMEOUT_S,
    volumes={"/vol": vol},
    secrets=secrets,
    single_use_containers=True,
    cpu=8,
    memory=65536,
)
def sf_gpu(cmd: str, tag: str) -> dict:
    return _run(cmd, tag, "H100", offline=False)


@app.function(
    gpu="H100",
    timeout=GPU_TIMEOUT_S,
    volumes={"/vol": vol},
    block_network=True,
    single_use_containers=True,
    cpu=8,
    memory=65536,
)
def sf_gpu_offline(cmd: str, tag: str) -> dict:
    return _run(cmd, tag, "H100", offline=True)


@app.function(
    timeout=CPU_TIMEOUT_S, volumes={"/vol": vol}, secrets=secrets, single_use_containers=True, cpu=8, memory=32768
)
def sf_cpu(cmd: str, tag: str) -> dict:
    return _run(cmd, tag, "cpu", offline=False)


@app.function(
    timeout=CPU_TIMEOUT_S, volumes={"/vol": vol}, block_network=True, single_use_containers=True, cpu=8, memory=32768
)
def sf_cpu_offline(cmd: str, tag: str) -> dict:
    return _run(cmd, tag, "cpu", offline=True)
