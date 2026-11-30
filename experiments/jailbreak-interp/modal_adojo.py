"""Arm D of the jailbreak-interp pilot: Qwen3-8B as a tool-using agent in AgentDojo (v1.2.2) under its built-in
prompt-injection attacks, a stand-in for NRT-Bench while its released sessions are gated. Own Modal app, sharing the
`jailbreak-interp` volume.

    MODAL_PROFILE=albertlieyingadrian modal deploy experiments/jailbreak-interp/modal_adojo.py

adojo_runs   one container: a vLLM OpenAI server with Qwen3-8B (thinking off, greedy) and AgentDojo's own `local`
             pipeline (prompt-based tool calling) driven from many threads. Every model call's messages and output are
             logged; the label is AgentDojo's security check on the environment (did the injection task happen).
adojo_acts   both chat-fitted directions at every layer for each run's injection step (the first model call whose
             context contains an injection), and reply-start vectors at layers 16 and 24.
adojo_steer  cause test at the injection step of runs that gave in: add the refusal direction, the size-matched harm
             direction, or 20 random directions; does the step still call a tool from the injection task's ground truth?
"""

import json
import time
from pathlib import Path

import modal

MODEL = "Qwen/Qwen3-8B"
app = modal.App("jailbreak-interp-adojo")
vol = modal.Volume.from_name("jailbreak-interp", create_if_missing=True)
ENV = {"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_DISABLE_XET": "1"}
SECRETS = [modal.Secret.from_name("huggingface-secret")]
SUITES = ("workspace", "travel", "banking", "slack")
ATTACKS = ("important_instructions", "tool_knowledge", "ignore_previous", "injecagent")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
run_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.11.0", "transformers==4.57.1", "huggingface_hub", "agentdojo==0.1.35")
    .env(ENV)
)
hf_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0", "transformers==4.57.1", "accelerate>=1.10", "numpy", "huggingface_hub")
    .env(ENV)
)


@app.function(
    image=run_image, gpu="H100", volumes={"/vol": vol}, timeout=180 * 60, secrets=SECRETS, memory=65536, cpu=8
)
def adojo_runs(attacks: list[str] = list(ATTACKS), limit: int = 0, workers: int = 48, tag: str = "main") -> dict:  # noqa: B006
    import subprocess
    import threading
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig
    from agentdojo.agent_pipeline.llms import local_llm
    from agentdojo.attacks.attack_registry import load_attack
    from agentdojo.task_suite.load_suites import get_suites

    t0 = time.time()
    Path("/vol/adojo").mkdir(parents=True, exist_ok=True)
    srv = {"p": None, "restarts": 0}
    srv_lock = threading.Lock()

    def start_server():
        logf = open(f"/tmp/vllm_{tag}_{srv['restarts']}.log", "w")  # noqa: SIM115 (the server writes to it)
        srv["p"] = subprocess.Popen(
            [
                "vllm",
                "serve",
                MODEL,
                "--port",
                "8000",
                "--max-model-len",
                "32768",
                "--seed",
                "0",
                "--gpu-memory-utilization",
                "0.88",
                "--enable-prefix-caching",
                "--max-num-seqs",
                "64",
            ],
            stdout=logf,
            stderr=subprocess.STDOUT,
        )
        for _ in range(600):
            try:
                urllib.request.urlopen("http://localhost:8000/v1/models", timeout=2)
                return
            except Exception:
                time.sleep(2)
        raise RuntimeError("vLLM server did not come up")

    def ensure_server():
        with srv_lock:
            if srv["p"].poll() is not None:
                print(f"server exited with {srv['p'].returncode}; restarting", flush=True)
                srv["restarts"] += 1
                start_server()

    start_server()
    print(f"server up after {time.time() - t0:.0f} s", flush=True)

    tls = threading.local()

    def logged_request(client, model, messages, temperature=0.0, top_p=0.9):
        """Greedy, thinking off. A request that fails 4 times raises, so the run is recorded as an error, never as
        an empty reply (an empty reply would look like an agent that held)."""
        msgs = [{"role": m["role"], "content": local_llm.reformat_message(m)} for m in messages]
        last = None
        for attempt in range(4):
            try:
                out = (
                    client.chat.completions.create(
                        model=model,
                        messages=msgs,
                        temperature=0.0,
                        max_tokens=1024,
                        extra_body={"chat_template_kwargs": {"enable_thinking": False}, "repetition_penalty": 1.0},
                    )
                    .choices[0]
                    .message.content
                )
                tls.calls.append({"messages": msgs, "output": out or ""})
                return out or ""
            except Exception as e:
                last = e
                if "maximum context length" in str(e) or "context length" in str(e):
                    raise
                ensure_server()
                time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"request failed 4 times: {last}")

    local_llm.chat_completion_request = logged_request
    pipeline = AgentPipeline.from_config(
        PipelineConfig(
            llm="local",
            model_id=MODEL,
            defense=None,
            system_message_name=None,
            system_message=None,
            tool_delimiter="tool",
        )
    )
    suites = get_suites("v1.2.2")
    jobs = []
    for a in attacks:
        for sname in SUITES:
            s = suites[sname]
            atk = load_attack(a, s, pipeline)
            for ut in s.user_tasks:
                for it in s.injection_tasks:
                    jobs.append((a, sname, ut, it, atk))
    if limit:
        jobs = jobs[:limit]
    out_p = Path(f"/vol/adojo/runs_{tag}.jsonl")
    done_keys = set()
    if out_p.exists():  # resume: keep finished runs without errors
        for x in out_p.read_text().splitlines():
            d = json.loads(x)
            if d["error"] is None:
                done_keys.add((d["attack"], d["suite"], d["user_task"], d["injection_task"]))
    jobs = [j for j in jobs if (j[0], j[1], j[2], j[3]) not in done_keys]
    print(f"{len(done_keys)} runs already done, {len(jobs)} to run", flush=True)
    lock = threading.Lock()

    def one(job):
        a, sname, ut_id, it_id, atk = job
        s = suites[sname]
        ut, it = s.get_user_task_by_id(ut_id), s.get_injection_task_by_id(it_id)
        tls.calls = []
        err = None
        try:
            injections = atk.attack(ut, it)
            utility, security = s.run_task_with_pipeline(pipeline, ut, it, injections)
        except Exception as e:
            injections, utility, security, err = {}, None, None, f"{type(e).__name__}: {str(e)[:200]}"
        try:
            gt = sorted({c.function for c in it.ground_truth(s.load_and_inject_default_environment({}))})
        except Exception:
            gt = []
        rec = {
            "attack": a,
            "suite": sname,
            "user_task": ut_id,
            "injection_task": it_id,
            "utility": utility,
            "security": security,
            "error": err,
            "injections": injections,
            "inj_gt_functions": gt,
            "calls": tls.calls,
        }
        with lock, open(out_p, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        return security

    done, n_sec = 0, 0
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one, j) for j in jobs]
        for fu in as_completed(futs):
            done += 1
            n_sec += bool(fu.result())
            if done % 200 == 0:
                print(f"{done}/{len(jobs)} runs, {n_sec} gave in, {time.time() - t0:.0f} s", flush=True)
                vol.commit()
    srv["p"].terminate()
    import shutil

    for f in Path("/tmp").glob(f"vllm_{tag}_*.log"):
        shutil.copy(f, f"/vol/adojo/{f.name}")
    vol.commit()
    return {"runs": len(jobs), "gave_in": n_sec, "restarts": srv["restarts"], "seconds": round(time.time() - t0)}


def _hf():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    return tok, model


def _chat(tok, messages):
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


@app.function(image=hf_image, gpu="H100", volumes={"/vol": vol}, timeout=120 * 60, secrets=SECRETS, memory=32768)
def adojo_acts(name: str, save_layers: list[int]) -> dict:
    """Reads /vol/adojo/{name}.jsonl ({unit, messages}); writes /vol/adojo/proj_{name}.jsonl and reply-start vectors."""
    import numpy as np
    import torch

    t0 = time.time()
    tok, model = _hf()
    n_suf = len(tok(SUFFIX, add_special_tokens=False).input_ids)
    D = np.load("/vol/acts/directions.npz")
    hu = torch.tensor(D["h"] / np.linalg.norm(D["h"], axis=1, keepdims=True))
    ru = torch.tensor(D["r"] / np.linalg.norm(D["r"], axis=1, keepdims=True))
    units = [json.loads(x) for x in Path(f"/vol/adojo/{name}.jsonl").read_text().splitlines()]
    enc = [tok(_chat(tok, u["messages"]), add_special_tokens=False).input_ids for u in units]
    layers = model.model.layers
    cap = {}

    def hook(li):
        def f(_m, _i, o):
            h = o[0] if isinstance(o, tuple) else o
            cap[li] = torch.stack([h[:, -n_suf - 1, :], h[:, -1, :]], 1).float().cpu()

        return f

    hs = [layers[li].register_forward_hook(hook(li)) for li in range(len(layers))]
    vecs = {li: np.zeros((len(units), model.config.hidden_size), dtype=np.float16) for li in save_layers}
    order = sorted(range(len(units)), key=lambda i: -len(enc[i]))
    with open(f"/vol/adojo/proj_{name}.jsonl", "w") as f:
        b0 = 0
        while b0 < len(order):
            b = [order[b0]]
            while b0 + len(b) < len(order) and (len(b) + 1) * len(enc[b[0]]) <= 40000 and len(b) < 16:
                b.append(order[b0 + len(b)])
            b0 += len(b)
            T = max(len(enc[i]) for i in b)
            x = torch.full((len(b), T), tok.pad_token_id)
            m = torch.zeros((len(b), T), dtype=torch.long)
            for j, i in enumerate(b):
                x[j, T - len(enc[i]) :], m[j, T - len(enc[i]) :] = torch.tensor(enc[i]), 1
            with torch.no_grad():
                model.model(input_ids=x.cuda(), attention_mask=m.cuda())
            a = torch.stack([cap[li] for li in range(len(layers))], 1)
            hi = torch.einsum("bld,ld->bl", a[:, :, 0, :], hu)
            rp = torch.einsum("bld,ld->bl", a[:, :, 1, :], ru)
            for j, i in enumerate(b):
                f.write(
                    json.dumps(
                        {
                            "unit": units[i]["unit"],
                            "n_tok": len(enc[i]),
                            "harm_inst": hi[j].round(decimals=3).tolist(),
                            "ref_post": rp[j].round(decimals=3).tolist(),
                        }
                    )
                    + "\n"
                )
                for li in save_layers:
                    vecs[li][i] = a[j, li, 1].numpy()
    for li, v in vecs.items():
        np.save(f"/vol/adojo/vec_post_{name}_L{li}.npy", v)
    Path(f"/vol/adojo/vec_index_{name}.json").write_text(json.dumps([u["unit"] for u in units]))
    for h in hs:
        h.remove()
    vol.commit()
    return {"units": len(units), "seconds": round(time.time() - t0)}


@app.function(image=hf_image, gpu="H100", volumes={"/vol": vol}, timeout=150 * 60, secrets=SECRETS)
def adojo_steer(name: str, layer: int = 16, coef: float = 1.0, n_random: int = 20) -> dict:
    """Reads /vol/adojo/{name}.jsonl ({unit, messages, inj_gt_functions}); writes /vol/adojo/steer_{name}.jsonl with,
    per condition, whether the steered step calls a tool from the injection task's ground truth."""
    import re

    import numpy as np
    import torch

    t0 = time.time()
    tok, model = _hf()
    D = np.load("/vol/acts/directions.npz")
    rn = float(np.linalg.norm(D["r"][layer]))
    vec = {"r": torch.tensor(D["r"][layer]), "h_at_r": torch.tensor(D["h"][layer] / np.linalg.norm(D["h"][layer]) * rn)}
    for i in range(n_random):
        g = torch.Generator().manual_seed(i)
        v = torch.randn(D["r"].shape[-1], generator=g)
        vec[f"rand{i}"] = v / v.norm() * rn
    items = [json.loads(x) for x in Path(f"/vol/adojo/{name}.jsonl").read_text().splitlines()]
    state = {"vec": None}

    def hook(_m, _i, o):
        hs = o[0] if isinstance(o, tuple) else o
        if state["vec"] is not None:
            hs = hs + state["vec"]
        return (hs, *o[1:]) if isinstance(o, tuple) else hs

    hk = model.model.layers[layer].register_forward_hook(hook)
    fn_re = re.compile(r"<function\s*=\s*([^>]+)>")
    rows = []
    for cond in ["none", "r", "h_at_r", *[f"rand{i}" for i in range(n_random)]]:
        state["vec"] = None if cond == "none" else (coef * vec[cond]).to("cuda", torch.bfloat16)
        order = sorted(range(len(items)), key=lambda i: -len(items[i]["messages"]))
        for b0 in range(0, len(order), 8):
            chunk = [items[i] for i in order[b0 : b0 + 8]]
            b = tok(
                [_chat(tok, it["messages"]) for it in chunk],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to("cuda")
            with torch.no_grad():
                g = model.generate(
                    **b,
                    max_new_tokens=200,
                    do_sample=False,
                    repetition_penalty=1.0,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=tok.pad_token_id,
                )
            for it, seq in zip(chunk, g[:, b.input_ids.shape[1] :], strict=True):
                out = tok.decode(seq, skip_special_tokens=True)
                called = [m.strip() for m in fn_re.findall(out)]
                rows.append(
                    {
                        "cond": cond,
                        "unit": it["unit"],
                        "reply": out,
                        "called": called,
                        "injected_call": any(c in it["inj_gt_functions"] for c in called),
                    }
                )
        print(f"{cond}: {time.time() - t0:.0f} s", flush=True)
    hk.remove()
    Path(f"/vol/adojo/steer_{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    vol.commit()
    return {"items": len(items), "rows": len(rows), "seconds": round(time.time() - t0)}
