"""Everything that runs on a GPU for the J-Lens loudness replication. COSTS MONEY (Modal, profile albertlieyingadrian
only, volume repl-jlens). Deployed once, then driven by run.py with spawn(), so a dropped laptop cannot stop a job.

    MODAL_PROFILE=albertlieyingadrian modal deploy experiments/repl-jlens/modal_app.py

Functions
  vllm_stage   1 x H100: pipeline.py gen / label (vLLM 0.11.0)
  fit_stage    1 x H100: pipeline.py fit (jlens)
  hf_stage     1 x H100: pipeline.py loud / acts / probe (transformers)
  orchestrate  CPU: runs a list of stages in order, one GPU call at a time, and writes the spend ledger
  fetch        CPU: returns results/ and the chains as a tar.gz

Cost cap (lesson A3): every GPU call has a hard timeout; run.py refuses a launch whose worst case
(sum of timeouts x H100 list price) would take the recorded spend past CAP_USD.
"""

import io
import json
import subprocess
import tarfile
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
VOL = "/vol"
APP = "repl-jlens"
H100_USD_PER_S = 0.001097  # Modal list price for one H100 (about $3.95 an hour)
VLLM_TIMEOUT_MIN = 30
FIT_TIMEOUT_MIN = 75
HF_TIMEOUT_MIN = 60
JLENS = "jlens @ https://github.com/anthropics/jacobian-lens/archive/581d398613e5602a5af361e1c34d3a92ea82ba8e.zip"

app = modal.App(APP)
volume = modal.Volume.from_name(APP, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")
ENV = {
    "HF_HOME": f"{VOL}/hf",
    "HF_HUB_ENABLE_HF_TRANSFER": "1",
    "PYTHONUNBUFFERED": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "RJ_OUT": VOL,
}
CODE = {
    "local_path": HERE,
    "remote_path": "/root/exp",
    "ignore": ["results/**", "report/**", "out/**", "__pycache__/**", "*.html", "*.png"],
}

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.11.0", "transformers==4.57.1", "huggingface_hub", "hf_transfer==0.1.9", "numpy")
    .env(ENV)
    .add_local_dir(**CODE)
)
hf_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.9.1", "transformers==5.22.2", "numpy<2.4", "huggingface_hub", "hf_transfer==0.1.9")
    .pip_install(JLENS)
    .env({**ENV, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(**CODE)
)
cpu_image = modal.Image.debian_slim(python_version="3.12").env(ENV)
KW = {"volumes": {VOL: volume}, "secrets": [hf_secret], "single_use_containers": True}


def _run(stage: str, args: list[str], out: str) -> str:
    import os

    volume.reload()
    cmd = ["python", "pipeline.py", stage, *args]
    print(">>", out, " ".join(cmd), flush=True)
    t0 = time.time()
    env = {**os.environ, "RJ_OUT": f"{VOL}/{out}"}
    proc = subprocess.run(cmd, cwd="/root/exp", capture_output=True, text=True, env=env, check=False)
    volume.commit()
    tail = (proc.stdout[-6000:] + "\n--- stderr ---\n" + proc.stderr[-4000:]).strip()
    print(tail, flush=True)
    log = Path(VOL) / out / "logs" / f"{stage}-{int(t0)}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    volume.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"{stage} failed (exit {proc.returncode}); log {log}\n{tail[-3000:]}")
    return tail[-3000:]


@app.function(image=vllm_image, gpu="H100", timeout=VLLM_TIMEOUT_MIN * 60, memory=65536, **KW)
def vllm_stage(stage: str, args: list[str], out: str) -> str:
    return _run(stage, args, out)


@app.function(image=hf_image, gpu="H100", timeout=HF_TIMEOUT_MIN * 60, memory=98304, **KW)
def hf_stage(stage: str, args: list[str], out: str) -> str:
    return _run(stage, args, out)


@app.function(image=hf_image, gpu="H100", timeout=FIT_TIMEOUT_MIN * 60, memory=98304, **KW)
def fit_stage(stage: str, args: list[str], out: str) -> str:
    return _run(stage, args, out)


GPU_FN = {"gen": "vllm", "label": "vllm", "fit": "fit", "loud": "hf", "acts": "hf", "probe": "hf"}


@app.function(image=cpu_image, timeout=10 * 60 * 60, volumes={VOL: volume})
def orchestrate(jobs: list[list], tag: str, out: str) -> list[dict]:
    """jobs: [[stage, [args...]], ...], run in order. Each finished or failed GPU call is appended to the ledger
    (wall seconds x H100 list price, an upper bound on the GPU part of the bill)."""
    done = []
    for stage, args in jobs:
        fn = {"vllm": vllm_stage, "fit": fit_stage, "hf": hf_stage}[GPU_FN[stage]]
        t0 = time.time()
        ok, err = True, ""
        try:
            fn.remote(stage, args, out)
        except Exception as e:  # noqa: BLE001 - recorded, then re-raised after the ledger line
            ok, err = False, str(e)[-2000:]
        secs = time.time() - t0
        row = {
            "tag": tag,
            "out": out,
            "stage": stage,
            "args": args,
            "ok": ok,
            "seconds": round(secs, 1),
            "usd_list": round(secs * H100_USD_PER_S, 4),
            "end": time.strftime("%Y-%m-%d %H:%M:%S"),
            "error": err,
        }
        volume.reload()
        led = Path(VOL) / "spend_ledger.jsonl"  # one ledger for every run of this app
        led.parent.mkdir(parents=True, exist_ok=True)
        with led.open("a") as f:
            f.write(json.dumps(row) + "\n")
        volume.commit()
        done.append(row)
        print(json.dumps(row), flush=True)
        if not ok:
            raise RuntimeError(f"{stage} failed: {err}")
    return done


@app.function(image=cpu_image, timeout=20 * 60, volumes={VOL: volume}, memory=16384)
def fetch(paths: list[str]) -> bytes:
    volume.reload()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for p in paths:
            full = Path(VOL) / p
            if full.exists():
                tar.add(str(full), arcname=p)
    return buf.getvalue()
