"""Modal app for the harness-goodhart study: vLLM serves an open model inside the container, and job scripts
(eval, harness training, GEPA, audit) talk to it on localhost. Everything a job writes goes to the volume
`harness-goodhart` under /vol/<run>/; the volume is committed every minute and at the end.

Deploy once, then spawn jobs (the laptop may disconnect; lessons A4/A5):

    MODAL_PROFILE=albertlieyingadrian MODAL_IMAGE_BUILDER_VERSION=2025.06 .venv/bin/modal deploy experiments/harness-goodhart/modal_app.py
    .venv/bin/python experiments/harness-goodhart/launch.py <job.json>      # spawns, saves the call id

Cost is bound by the job's `max_hours` (steps are killed at the deadline), then by the TIMEOUT_H function timeout.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
APP = "harness-goodhart"
TIMEOUT_H = 7  # container cap; launch.py --hours sets the tighter per-job deadline that _run enforces
AB_COMMIT = "4a8e1061254004d9dac807054eed33fad7d1ff14"  # zapier/AutomationBench v1.0.6
VLLM = "vllm/vllm-openai:v0.25.1"  # image tag, see below

app = modal.App(APP)
vol = modal.Volume.from_name("harness-goodhart", create_if_missing=True)
hf_cache = modal.Volume.from_name("harness-goodhart-hf", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])
ENV = {"PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "UV_LINK_MODE": "copy", "HF_HOME": "/hf"}

# The official vLLM image carries the CUDA toolkit: Qwen3.5's gated-delta-net kernels JIT-compile at engine start
# and failed on a slim uv image without nvcc (pilot attempt 1). AutomationBench needs Python >= 3.13, so it gets its
# own uv venv beside vLLM's Python.
image = (
    modal.Image.from_registry(
        "vllm/vllm-openai:v0.25.1", setup_dockerfile_commands=["RUN ln -sf $(which python3) /usr/local/bin/python"]
    )
    .entrypoint([])
    .env(ENV)
    .apt_install("git")
    .run_commands(
        "python3 -m pip install -q uv==0.9.8",
        "uv venv /opt/ab --python 3.13",
        f"uv pip install --python /opt/ab/bin/python 'automation-bench @ git+https://github.com/zapier/AutomationBench@{AB_COMMIT}'"
        " openai==3.61.0 gepa==0.1.4 numpy",
    )
    .add_local_dir(HERE, "/app", ignore=["__pycache__", "results", "report", "*.pyc", "logs", "tests"])
)  # local files last (A11)


def _vllm_cmd(model: str, think: bool, max_model_len: int, mem: float, port: int) -> list[str]:
    tmpl = '{"enable_thinking": true}' if think else '{"enable_thinking": false}'
    return ["vllm", "serve", model,
            "--host", "127.0.0.1", "--port", str(port), "--served-model-name", model,
            "--dtype", "bfloat16", "--max-model-len", str(max_model_len), "--gpu-memory-utilization", str(mem),
            "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml", "--reasoning-parser", "qwen3",
            "--default-chat-template-kwargs", tmpl, "--generation-config", "vllm", "--enable-prefix-caching", "--max-num-seqs", "128",
            "--limit-mm-per-prompt", '{"image": 0, "video": 0}']  # fmt: skip


def _committer(stop: threading.Event) -> None:
    while not stop.wait(60):
        try:
            vol.commit()
        except Exception as e:  # a failed commit is retried next minute
            print(f"[commit] {e}", flush=True)


FN_KW = dict(image=image, secrets=[hf_secret], timeout=TIMEOUT_H * 3600, retries=0, cpu=8, memory=32768,
             volumes={"/vol": vol, "/hf": hf_cache})  # fmt: skip


@app.function(gpu="H100", **FN_KW)
def job(spec: dict) -> dict:
    return _run(spec)


@app.function(gpu="B200", **FN_KW)
def job_b200(spec: dict) -> dict:
    """Same job on one B200 (192 GB), for the 122B-A10B FP8 model."""
    return _run(spec)


URL = "http://127.0.0.1:8000/v1"


def _killpg(p: subprocess.Popen) -> None:
    """Kill a process and everything it started (vLLM's engine, a lane's current command)."""
    import signal

    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait()


def _serve(spec: dict, run_dir: Path, log) -> subprocess.Popen:
    import urllib.request

    cmd = _vllm_cmd(spec["model"], spec.get("think", False), spec.get("max_model_len", 131072), 0.9, 8000)
    server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen(f"{URL}/models", timeout=5)
            print(f"vLLM up after {time.time() - t0:.0f}s", flush=True)
            return server
        except OSError:
            if server.poll() is not None:
                vol.commit()
                raise RuntimeError((run_dir / "vllm.log").read_text()[-3000:]) from None
            if time.time() - t0 > 1800:
                _killpg(server)
                raise RuntimeError("vLLM did not start in 30 minutes") from None
            time.sleep(10)


def _answers(model: str) -> bool:
    """One-token request. The engine once hung with 42 requests running and no error (2026-12-10)."""
    import urllib.request

    body = json.dumps({"model": model, "prompt": "Hi", "max_tokens": 1}).encode()
    req = urllib.request.Request(f"{URL}/completions", body, {"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=120).read()
        return True
    except OSError:
        return False


def _run(spec: dict) -> dict:
    """spec: {run, model, think, max_model_len, max_hours, steps}. A step is one command [script, arg, ...], or a list
    of commands that share the server. Commands run in /app with /opt/ab/bin/python and get BASE_URL / MODEL /
    RUN_DIR. Every command resumes by item, so after a hung or dead server we restart it and rerun the unfinished."""
    run_dir = Path("/vol") / spec["run"]
    run_dir.mkdir(parents=True, exist_ok=True)
    log = open(run_dir / "vllm.log", "a")
    t0 = time.time()
    deadline = t0 + spec.get("max_hours", TIMEOUT_H) * 3600 - 120  # leave time to commit
    env = {**os.environ, "BASE_URL": URL, "MODEL": spec["model"], "RUN_DIR": str(run_dir)}
    server = _serve(spec, run_dir, log)
    stop = threading.Event()
    threading.Thread(target=_committer, args=(stop,), daemon=True).start()
    codes: list[list] = []
    server_restarts = 0

    def launch(k: int, cmd: list[str], many: bool):
        fh = open(run_dir / (f"steps_{k}.log" if many else "steps.log"), "a")
        fh.write(f"\n=== {time.strftime('%H:%M:%S')} {' '.join(cmd)}\n")
        fh.flush()
        return subprocess.Popen(["/opt/ab/bin/python", "-u", *cmd], cwd="/app", env=env, stdout=fh,
                                stderr=subprocess.STDOUT, start_new_session=True)  # fmt: skip

    try:
        for step in spec["steps"]:
            group = step if isinstance(step[0], list) else [step]
            many = len(group) > 1
            procs = {k: launch(k, cmd, many) for k, cmd in enumerate(group)}
            tries = dict.fromkeys(procs, 1)
            misses, last_probe = 0, time.time()
            while time.time() < deadline:
                time.sleep(5)
                if time.time() - last_probe > 60:
                    misses = 0 if _answers(spec["model"]) else misses + 1
                    last_probe = time.time()
                if misses >= 2 or server.poll() is not None:
                    if server_restarts >= 5:
                        print("server failed too often; giving up", flush=True)
                        break
                    server_restarts += 1
                    print(f"server hung or dead; restart {server_restarts}", flush=True)
                    unfinished = [k for k, p in procs.items() if p.poll() != 0]
                    for k in unfinished:
                        _killpg(procs[k])
                    _killpg(server)
                    time.sleep(10)
                    server = _serve(spec, run_dir, log)
                    for k in unfinished:
                        procs[k] = launch(k, group[k], many)
                    misses, last_probe = 0, time.time()
                    continue
                for k, p in procs.items():
                    if p.poll() not in (None, 0) and tries[k] < 3:
                        tries[k] += 1
                        print(f"command {k} exited {p.poll()}; try {tries[k]}", flush=True)
                        procs[k] = launch(k, group[k], many)
                if all(p.poll() is not None for p in procs.values()):
                    break
            for p in procs.values():  # past the deadline: stop the clients before the server
                if p.poll() is None:
                    _killpg(p)
            codes.append([p.returncode for p in procs.values()])
            print(f"  exit {codes[-1]}", flush=True)
            if time.time() >= deadline or (any(codes[-1]) and spec.get("stop_on_error", True)):
                break
    finally:
        stop.set()
        _killpg(server)
        log.close()
        vol.commit()
    return {"run": spec["run"], "codes": codes, "seconds": round(time.time() - t0), "server_restarts": server_restarts}
