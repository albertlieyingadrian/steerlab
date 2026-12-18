# ruff: noqa: E501, SIM115
"""Stage 2: full-parameter SFT of Qwen3.5-9B on FineSwarms-Math with the upstream recipe, on 8 x H200 (COSTS MONEY).

    MODAL_IMAGE_BUILDER_VERSION=2025.06 \
        modal deploy experiments/smolswarm-repl/sft/modal_sft.py
    # smoke: 2 optimizer steps on the 64 longest rows
    python -c "import modal; print(modal.Function.from_name('smolswarm-sft','train').spawn('smoke', 64, 2).object_id)"
    # full run (3 epochs, 387 steps)
    python -c "import modal; print(modal.Function.from_name('smolswarm-sft','train').spawn('run', 0, 0).object_id)"

The image is upstream's own locked environment (`uv sync --locked` on smol-swarm's uv.lock: torch 2.12.1,
transformers 5.27.1, TRL 1.20.0, kernels 0.19.1, triton 3.7.1), the launch is upstream's
(`accelerate launch --config_file recipes/accelerate_configs/fsdp2.yaml scripts/sft.py`, env FLA_TILELANG=0), and the
SFT config differs from upstream only as listed at the top of sft/config.yaml. Cap in code: one call, 6 h timeout,
8 x H200 at $4.54/h each = $218 worst case.
"""

import os
import subprocess
import threading
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
VOL = modal.Volume.from_name("smolswarm-repl", create_if_missing=True)

image = (
    modal.Image.from_registry("python:3.12-bookworm")
    .pip_install("uv==0.13.15", "pyyaml")
    .add_local_dir(os.path.join(HERE, "upstream"), "/training", copy=True)
    .run_commands(
        "cd /training && env -u UV_INDEX_URL -u UV_EXTRA_INDEX_URL -u PIP_INDEX_URL -u PIP_EXTRA_INDEX_URL UV_DEFAULT_INDEX=https://pypi.org/simple uv sync --locked --no-dev"
    )
    .env(
        {
            "HF_HOME": "/root/hf",
            "FLA_TILELANG": "0",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_file(os.path.join(HERE, "run_sft.py"), "/opt/sftwrap/run_sft.py")
    .add_local_file(os.path.join(HERE, "config.yaml"), "/opt/sftwrap/config.yaml")
)
app = modal.App("smolswarm-sft", image=image)


@app.function(
    gpu="H200:8", cpu=64.0, memory=600 * 1024, timeout=6 * 3600, volumes={"/vol": VOL}, retries=0, max_inputs=1
)  # fresh container per call: no stale torchrun holding GPUs or ports
def train(name: str = "run", smoke_rows: int = 0, max_steps: int = 0) -> dict:
    import yaml

    cfg = yaml.safe_load(open("/opt/sftwrap/config.yaml"))
    cfg["output_dir"] = f"/vol/sft/{name}"
    cfg["run_name"] = f"smolswarm-repl-sft-{name}"
    if max_steps:
        cfg["max_steps"] = max_steps
        cfg["save_strategy"] = "no"
    with open("/root/config.yaml", "w") as f:
        yaml.safe_dump(cfg, f)
    os.makedirs("/vol/logs", exist_ok=True)
    log_path = f"/root/sft-{name}.log"
    env = {**os.environ, "SMOKE_LONGEST": str(smoke_rows)}
    # a fresh rendezvous port each call: a reused container can still hold 29500 from an interrupted run
    import random

    cmd = [
        "uv",
        "run",
        "--no-sync",
        "accelerate",
        "launch",
        "--main_process_port",
        str(random.randint(20000, 40000)),
        "--config_file",
        "recipes/accelerate_configs/fsdp2.yaml",
        "/opt/sftwrap/run_sft.py",
        "--config",
        "/root/config.yaml",
        "--namespace",
        "local",
        "--dataset",
        "HuggingFaceSwarms/FineSwarms-Math",
    ]
    t0 = time.time()
    stop = threading.Event()

    def keeper():  # copy the log and commit checkpoints to the volume every 2 minutes
        while not stop.wait(120):
            try:
                with open(log_path) as src, open(f"/vol/logs/sft-{name}.log", "w") as dst:
                    dst.write(src.read()[-2_000_000:])
                VOL.commit()
            except Exception as e:
                print("keeper:", e, flush=True)

    threading.Thread(target=keeper, daemon=True).start()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            cmd, cwd="/training", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        for line in proc.stdout:
            log.write(line)
            log.flush()
            if any(
                k in line
                for k in (
                    "loss",
                    "Error",
                    "error",
                    "SMOKE",
                    "Resuming",
                    "Applied",
                    "kernels",
                    "Traceback",
                    "it/s",
                    "s/it",
                )
            ):
                print(line.rstrip()[:500], flush=True)
        rc = proc.wait()
    stop.set()
    with open(log_path) as src, open(f"/vol/logs/sft-{name}.log", "w") as dst:
        dst.write(src.read()[-2_000_000:])
    VOL.commit()
    files = sorted(os.listdir(cfg["output_dir"])) if os.path.isdir(cfg["output_dir"]) else []
    out = {"name": name, "rc": rc, "secs": round(time.time() - t0), "files": files}
    print(out, flush=True)
    if rc:
        raise RuntimeError(f"training exited {rc}")
    return out
