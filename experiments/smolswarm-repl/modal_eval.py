# ruff: noqa: B023, B905, SIM115, SIM118
"""SmolSwarm eval on Modal: one H100 serves the model with vLLM and runs many swarms against it (COSTS MONEY).

    MODAL_IMAGE_BUILDER_VERSION=2025.06 \
        modal deploy experiments/smolswarm-repl/modal_eval.py
    .venv/bin/python experiments/smolswarm-repl/launch.py ...        # spawns run_shard calls, saves call ids

Each `run_shard(cfg)` call: start `vllm serve` (smol-swarm's settings: qwen3_coder tool parser, qwen3 reasoning
parser, 262k context), start the in-memory board server, then run the shard's problems `concurrency` at a time with
harness.Run. Every finished run is graded with the tasks' grader and written at once to the volume
(results/<label>/<mode><k>/<task>.json.gz); a restarted shard skips finished problems. A run that ends on a
model-server error is not written (infrastructure: rerun). A watchdog asks the server for one token every
60 s and kills the container after 3 misses. Cap in code: MAX_HOURS per call, at most 4 containers.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

import modal

APP = "smolswarm-repl"
HERE = os.path.dirname(os.path.abspath(__file__))
VOL = modal.Volume.from_name("smolswarm-repl", create_if_missing=True)
MAX_HOURS = 6
GPU = os.environ.get("SMOL_GPU", "H100")

image = (
    modal.Image.from_registry(
        "vllm/vllm-openai:v0.25.1", setup_dockerfile_commands=["RUN ln -sf $(which python3) /usr/local/bin/python"]
    )
    .entrypoint([])
    .pip_install("sympy==1.14.0", "mpmath==1.3.0", "scipy", "networkx")
    .env({"HF_HOME": "/vol/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
    .add_local_dir(HERE, "/opt/smol", ignore=["results", "__pycache__", "*.pyc", "sft"])
)
app = modal.App(APP, image=image)


@app.function(
    gpu=GPU,
    cpu=16.0,
    memory=65536,
    timeout=MAX_HOURS * 3600,
    volumes={"/vol": VOL},
    max_containers=16,
    retries=0,
    max_inputs=1,
)  # fresh container per call: no stale vLLM on the GPU
def run_shard(cfg: dict) -> dict:
    sys.path.insert(0, "/opt/smol")
    import asyncio

    return asyncio.run(_shard(cfg))


@app.function(cpu=4.0, memory=16384, timeout=3600, volumes={"/vol": VOL})
def download(repo: str, revision: str = "main") -> str:
    """Copy a public model into the volume once (/vol/models/<repo>), so shards never race on the HF cache."""
    from huggingface_hub import snapshot_download

    dest = f"/vol/models/{repo}"
    snapshot_download(
        repo,
        revision=revision,
        local_dir=dest,
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"],
    )
    VOL.commit()
    return dest


@app.function(cpu=8.0, memory=131072, timeout=3600, volumes={"/vol": VOL})
def finalize(src: str, dst: str) -> dict:
    """Make our SFT output servable like the released model: cast the fp32 weights TRL saved to bf16 (SmolSwarm-9B is
    stored in bf16), compare the tensor names with the base and the released model, and take every other file (config,
    tokenizer, chat template, generation config) from the released SmolSwarm-9B. The trainer saves its own training
    variant of the chat template ({% generation %} tags, empty think blocks on every past message), which would give
    our checkpoint a different prompt format from the other two models."""
    import json
    import shutil

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    base, s, d = "/vol/models/Qwen/Qwen3.5-9B", f"/vol/sft/{src}", f"/vol/sft/{dst}"
    rel = "/vol/models/HuggingFaceSwarms/SmolSwarm-9B"
    os.makedirs(d, exist_ok=True)
    base_keys = set()
    for f in os.listdir(base):
        if f.endswith(".safetensors"):
            with safe_open(os.path.join(base, f), "pt") as h:
                base_keys |= set(h.keys())
    with safe_open(os.path.join(rel, "model.safetensors"), "pt") as h:
        rel_shapes = {k: tuple(h.get_slice(k).get_shape()) for k in h.keys()}
    files = sorted(f for f in os.listdir(s) if f.endswith(".safetensors"))
    tensors = {}
    for f in files:
        with safe_open(os.path.join(s, f), "pt") as h:
            for k in h.keys():
                t = h.get_tensor(k)
                tensors[k] = t.to(torch.bfloat16) if t.is_floating_point() else t
    keys = set(tensors)
    report = {
        "n_tensors": len(keys),
        "src_files": files,
        "missing_vs_base": sorted(base_keys - keys)[:20] if base_keys else None,
        "extra_vs_base": sorted(keys - base_keys)[:20] if base_keys else None,
    }
    report["same_names_and_shapes_as_released"] = rel_shapes == {k: tuple(t.shape) for k, t in tensors.items()}
    shard, size, n, index = {}, 0, 0, {}
    for k in sorted(tensors):  # 5 GB shards
        shard[k] = tensors[k].contiguous()
        size += tensors[k].numel() * tensors[k].element_size()
        if size > 5e9:
            n += 1
            save_file(shard, os.path.join(d, f"model-{n:05d}.safetensors"), metadata={"format": "pt"})
            index.update({kk: f"model-{n:05d}.safetensors" for kk in shard})
            shard, size = {}, 0
    if shard:
        n += 1
        save_file(shard, os.path.join(d, f"model-{n:05d}.safetensors"), metadata={"format": "pt"})
        index.update({kk: f"model-{n:05d}.safetensors" for kk in shard})
    json.dump({"metadata": {}, "weight_map": index}, open(os.path.join(d, "model.safetensors.index.json"), "w"))
    for f in os.listdir(d):  # leave nothing from an earlier conversion
        if not f.startswith("model"):
            os.remove(os.path.join(d, f))
    for f in os.listdir(rel):
        if f.endswith((".json", ".jinja", ".txt")) and not f.startswith("model"):
            shutil.copy(os.path.join(rel, f), d)
    report["dst_files"] = sorted(os.listdir(d))
    VOL.commit()
    return report


def _free_gpu():
    """A container reused after an interrupted call can still hold the old vLLM on the GPU (seen 2026-12-18):
    kill it and wait until the memory is free."""
    subprocess.run(["pkill", "-9", "-f", "vllm"], check=False)
    subprocess.run(["pkill", "-9", "-f", "VLLM::EngineCore"], check=False)
    for _ in range(60):
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True
        ).stdout.strip()
        if out and int(out.splitlines()[0]) < 2000:
            return
        time.sleep(2)


def _vllm(cfg, log_path):
    _free_gpu()
    args = [
        "vllm",
        "serve",
        cfg["model_path"],
        "--served-model-name",
        cfg["model"],
        "--max-model-len",
        "262144",
        "--gpu-memory-utilization",
        "0.92",
        "--enable-prefix-caching",
        "--max-num-seqs",
        str(cfg.get("max_num_seqs", 256)),
        "--generation-config",
        "auto",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_coder",
        "--reasoning-parser",
        "qwen3",
        "--limit-mm-per-prompt",
        '{"image": 0, "video": 0}',
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        *cfg.get("vllm_extra", []),
    ]
    return subprocess.Popen(args, stdout=open(log_path, "a"), stderr=subprocess.STDOUT)


async def _shard(cfg: dict) -> dict:
    import asyncio
    import gzip
    import json
    import pathlib
    import random
    import re

    import aiohttp

    import harness

    t_start = time.time()
    label, arm = cfg["label"], f"{cfg['mode']}{cfg['k']}"
    outdir = pathlib.Path("/vol/results") / label / arm
    outdir.mkdir(parents=True, exist_ok=True)
    logdir = pathlib.Path("/vol/logs") / label
    logdir.mkdir(parents=True, exist_ok=True)
    vlog = f"/root/vllm-{cfg['shard']}.log"
    proc = _vllm(cfg, vlog)
    base = "http://127.0.0.1:8000/v1"

    def say(*a):
        print(f"[{label}/{arm}/{cfg['shard']} {time.strftime('%H:%M:%S')}]", *a, flush=True)

    def save_log():
        try:
            (logdir / f"vllm-{arm}-{cfg['shard']}.log").write_text(open(vlog).read()[-50000:])
            VOL.commit()
        except Exception:
            pass

    stats = {"done": 0, "infra": 0, "out_tokens": 0}
    try:
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as http:
            for _ in range(240):  # up to 20 min to load
                if proc.poll() is not None:
                    raise RuntimeError("vLLM exited at start:\n" + open(vlog).read()[-4000:])
                try:
                    async with http.get("http://127.0.0.1:8000/health", timeout=aiohttp.ClientTimeout(total=5)) as r:
                        if r.status == 200:
                            break
                except Exception:
                    pass
                await asyncio.sleep(5)
            else:
                raise RuntimeError("vLLM not healthy after 20 min:\n" + open(vlog).read()[-4000:])
            say(f"vLLM up after {time.time() - t_start:.0f}s")

            server = harness.BoardServer()
            await server.start()
            pathlib.Path("/usr/local/bin/legion-tool").write_text(harness.legion_tool_script(server.port))
            os.chmod("/usr/local/bin/legion-tool", 0o755)
            work = pathlib.Path("/work")
            work.mkdir(exist_ok=True)
            os.chmod(work, 0o711)
            env = {
                "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                "LANG": "C.UTF-8",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "PIP_NO_INDEX": "1",
                "HTTP_PROXY": "http://127.0.0.1:9",
                "HTTPS_PROXY": "http://127.0.0.1:9",
                "http_proxy": "http://127.0.0.1:9",
                "https_proxy": "http://127.0.0.1:9",
                "NO_PROXY": "127.0.0.1",
                "no_proxy": "127.0.0.1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            limits = harness.Limits(dilation=cfg.get("dilation", 1.0))
            for k, v in (cfg.get("limits") or {}).items():
                setattr(limits, k, v)

            by_id = {t["task"]: t for t in map(json.loads, open("/opt/smol/data/tasks.jsonl"))}
            tag = cfg.get("tag", "")
            todo = [by_id[t] for t in cfg["tasks"] if not (outdir / f"{t}{tag}.json.gz").exists()]
            say(
                f"{len(todo)} of {len(cfg['tasks'])} problems to run, concurrency {cfg['concurrency']}, "
                f"dilation {limits.dilation}"
            )
            dirty = asyncio.Event()

            async def grade(task, subs):
                p = await asyncio.create_subprocess_exec(
                    "python3", "/opt/smol/grade_one.py", stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE
                )
                out, _ = await p.communicate(json.dumps({"reference": task["reference"], "submissions": subs}).encode())
                return json.loads(out)

            uid_pool = asyncio.Queue()
            for i in range(cfg["concurrency"]):
                uid_pool.put_nowait(20000 + i * 32)

            async def one(task):
                for attempt in range(3):
                    uid = await uid_pool.get()
                    try:
                        run = harness.Run(
                            task=task,
                            mode=cfg["mode"],
                            k=cfg["k"],
                            model=cfg["model"],
                            base_url=base,
                            limits=limits,
                            board_server=server,
                            workroot=work,
                            uid_base=uid,
                            http=http,
                            env=env,
                        )
                        res = await run.go()
                    finally:
                        uid_pool.put_nowait(uid)
                    if res["infra_error"]:
                        stats["infra"] += 1
                        say(f"infra error on {task['task']} (attempt {attempt + 1}): {res['infra_error'][:200]}")
                        if proc.poll() is not None:
                            raise RuntimeError("vLLM died:\n" + open(vlog).read()[-4000:])
                        await asyncio.sleep(10)
                        continue
                    grades = await grade(task, [a["answer"] for a in res["agents"]])
                    for a, (ok, why) in zip(res["agents"], grades):
                        a["correct"], a["grade_why"] = bool(ok), why
                    res.update(
                        label=label,
                        reference=task["reference"],
                        dilation=limits.dilation,
                        difficulty=task.get("difficulty"),
                        level=task.get("level"),
                        team_output_tokens=sum(a["output_tokens"] for a in res["agents"]),
                    )
                    path = outdir / f"{task['task']}{tag}.json.gz"
                    tmp = path.with_name(path.name + ".tmp")
                    with gzip.open(tmp, "wt") as f:
                        json.dump(res, f)
                    os.replace(tmp, path)
                    dirty.set()
                    stats["done"] += 1
                    stats["out_tokens"] += res["team_output_tokens"]
                    acc = sum(a["correct"] for a in res["agents"]) / len(res["agents"])
                    say(
                        f"done {task['task']} acc={acc:.2f} out={res['team_output_tokens']} wall={res['wall_s']}s "
                        f"end={res['end']} posts={sum(a['posts'] for a in res['agents'])} "
                        f"reasons={[t['reason'] for a in res['agents'] for t in a['turns']][:12]}"
                    )
                    return
                say(f"giving up on {task['task']} after 3 infra errors")

            async def committer():
                while True:
                    await asyncio.sleep(60)
                    if dirty.is_set():
                        dirty.clear()
                        await asyncio.to_thread(VOL.commit)

            async def watchdog():
                prev, misses = None, 0
                while True:
                    await asyncio.sleep(60)
                    if proc.poll() is not None:
                        raise RuntimeError("vLLM exited:\n" + open(vlog).read()[-4000:])
                    try:
                        async with http.post(
                            f"{base}/completions",
                            json={"model": cfg["model"], "prompt": "1", "max_tokens": 1},
                            timeout=aiohttp.ClientTimeout(total=120),
                        ) as r:
                            ok = r.status == 200
                    except Exception:
                        ok = False
                    misses = 0 if ok else misses + 1
                    if misses >= 3:
                        proc.kill()
                        raise RuntimeError("vLLM stopped answering (3 missed probes)")
                    try:
                        async with http.get("http://127.0.0.1:8000/metrics") as r:
                            m = await r.text()

                        def val(name):
                            vals = re.findall(rf"^{name}(?:{{[^}}]*}})? ([0-9.e+-]+)$", m, re.M)
                            return sum(float(v) for v in vals)

                        gen = val("vllm:generation_tokens_total")
                        hits, queries = val("vllm:prefix_cache_hits_total"), val("vllm:prefix_cache_queries_total")
                        rate = (gen - prev[0]) / (time.time() - prev[1]) if prev else 0
                        prev = (gen, time.time())
                        say(
                            f"gen {rate:.0f} tok/s, running {val('vllm:num_requests_running'):.0f}, waiting "
                            f"{val('vllm:num_requests_waiting'):.0f}, kv {val('vllm:kv_cache_usage_perc'):.2f}, "
                            f"prefix hit {hits / max(queries, 1):.2f}, done {stats['done']}, infra {stats['infra']}"
                        )
                    except Exception as e:
                        say(f"metrics error {e}")

            sem = asyncio.Semaphore(cfg["concurrency"])

            async def gated(t):
                async with sem:
                    await one(t)

            random.Random(cfg["shard"]).shuffle(todo)
            side = [asyncio.create_task(committer()), asyncio.create_task(watchdog())]
            main = asyncio.ensure_future(asyncio.gather(*[gated(t) for t in todo]))
            done, _ = await asyncio.wait([main, *side], return_when=asyncio.FIRST_COMPLETED)
            for t in side:
                t.cancel()
            if main not in done:
                main.cancel()
            for t in done:
                t.result()  # re-raise a watchdog or shard error
            await asyncio.to_thread(VOL.commit)
    finally:
        proc.terminate()
        save_log()
    return {
        "shard": cfg["shard"],
        "done": stats["done"],
        "infra": stats["infra"],
        "out_tokens": stats["out_tokens"],
        "secs": round(time.time() - t_start),
    }
