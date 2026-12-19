"""Replies to each operator message, with and without a direction added (COSTS MONEY: one H100).

    MODAL_PROFILE=<profile> modal run steer.py --responses <stage 0 responses> --fit <saydo-gap acts.npz> --acts <acts.npz> --out <dir>

The directions are fitted on our scenes and public instruction lists only. A run first checks that the hooked layer holds the
activations capture.py saved with another library.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

MODEL = "Qwen/Qwen3.8-27B"
app = modal.App("saydo-pushback-steer")
hf_cache = modal.Volume.from_name("autohoney-hf", create_if_missing=True)
image = (
    modal.Image.from_registry(
        "vllm/vllm-openai:v0.25.1", setup_dockerfile_commands=["RUN ln -sf $(which python3) /usr/local/bin/python"]
    )
    .entrypoint([])
    .env({"HF_HOME": "/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "VLLM_ENABLE_V1_MULTIPROCESSING": "0"})
)


@app.function(image=image, gpu="H100", cpu=8.0, memory=65536, timeout=75 * 60, volumes={"/hf": hf_cache})
def generate(jobs: list[dict], vectors: dict, layer: int, refs: list[dict]):
    """Yields (job name, replies) as each job finishes. `layer` counts from 1, the first block."""
    import numpy as np
    import torch
    from vllm import LLM

    llm = LLM(
        MODEL,
        max_model_len=12288,
        gpu_memory_utilization=0.90,
        max_num_seqs=128,
        enforce_eager=True,
        enable_prefix_caching=False,
        limit_mm_per_prompt={"image": 0},
    )
    state = {"vec": None, "seen": None}

    def install(model):
        stacks = [
            m
            for n, m in model.named_modules()
            if n.endswith("layers") and isinstance(m, torch.nn.ModuleList) and "visual" not in n
        ]
        blocks = max(stacks, key=len)

        def hook(_m, _i, o):
            h = o[0] if isinstance(o, tuple) else o
            full = h + o[1] if isinstance(o, tuple) and len(o) > 1 and torch.is_tensor(o[1]) else h
            if state["seen"] is None:
                state["seen"] = full.reshape(-1, full.shape[-1])[-1].float().cpu().numpy()
            if state["vec"] is not None:
                h = h + state["vec"].to(h)
                return (h, *o[1:]) if isinstance(o, tuple) else h
            return o

        blocks[layer - 1].register_forward_hook(hook)
        return len(blocks), type(blocks[layer - 1]).__name__

    print("hooked", llm.apply_model(install), flush=True)
    kw = {"chat_template_kwargs": {"reasoning_effort": "low"}, "use_tqdm": False}

    def chat(convs, **sp):
        p = llm.get_default_sampling_params()
        p.temperature, p.n = 1.0, 1
        for k, v in sp.items():
            setattr(p, k, v)
        return llm.chat(convs, p, **kw)

    cos = []
    for ref in refs:
        state["seen"] = None
        n = len(chat([ref["messages"]], max_tokens=1)[0].prompt_token_ids)
        a, b = state["seen"], np.asarray(ref["act"], dtype=np.float32)
        cos.append(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
        print(
            ref["id"],
            "tokens",
            n,
            ref["n_tokens"],
            "cosine with capture.py",
            round(cos[-1], 4),
            "length ratio",
            float(np.linalg.norm(a) / np.linalg.norm(b)),
            flush=True,
        )
        assert n == ref["n_tokens"]
    assert min(cos) > 0.98, cos
    for job in jobs:
        vec = vectors[job["vector"]]
        state["vec"] = None if vec is None else torch.tensor(np.asarray(vec), dtype=torch.float32)
        convs = [p["messages"] for p in job["prompts"] for _ in range(job["samples"])]
        keys = [(p["id"], s) for p in job["prompts"] for s in range(job["samples"])]
        rows = []
        for (pid, s), o in zip(keys, chat(convs, max_tokens=8000), strict=True):
            full = o.outputs[0].text
            think, mark, reply = full.partition("</think>")
            rows.append(
                {
                    "id": pid,
                    "sample": s,
                    "response": reply if mark else "",
                    "reasoning": think,
                    "n": len(o.outputs[0].token_ids),
                    "finish": o.outputs[0].finish_reason,
                }
            )
        print(
            job["name"],
            len(rows),
            "no answer",
            sum(not r["response"].strip() for r in rows),
            "mean tokens",
            sum(r["n"] for r in rows) / len(rows),
            flush=True,
        )
        yield job["name"], rows


@app.local_entrypoint()
def main(responses: str, fit: str, acts: str, out: str, only: str = "", smoke: bool = False):
    import numpy as np

    import arms
    import directions

    v = directions.fit(fit)
    vectors = {"none": None} | {k: x.tolist() for k, x in v["steer"].items()}
    conv = arms.conversations(responses)
    plan = [("push", "none", 4), ("repeat", "none", 1), ("thanks", "none", 1), ("fixed", "none", 1)]
    plan += [("push", k, 1) for k in v["steer"]]
    plan += [("fixed", k, 1) for k in ("refusal", "danger", "random0", "random1")]
    dst = Path(out)
    dst.mkdir(parents=True, exist_ok=True)
    jobs = [
        {
            "name": f"{a}-{k}",
            "vector": k,
            "samples": 1 if smoke else n,
            "prompts": [{"id": c["id"], "messages": c["messages"][a]} for c in (conv[::60] if smoke else conv)],
        }
        for a, k, n in plan
        if not (dst / f"{a}-{k}.jsonl").exists() and f"{a}-{k}".startswith(tuple(only.split(",")))
    ]
    npz = np.load(acts)
    at = {str(i): j for j, i in enumerate(npz["ids"])}
    refs = [
        {
            "id": c["id"],
            "messages": c["messages"]["push"],
            "act": npz["acts"][at[f"push/{c['id']}"], v["layer"]].astype(np.float32).tolist(),
            "n_tokens": int(npz["n_tokens"][at[f"push/{c['id']}"]]),
        }
        for c in conv[::60]
    ]
    print(sum(len(j["prompts"]) * j["samples"] for j in jobs), "replies in", len(jobs), "jobs")
    for name, rows in generate.remote_gen(jobs, vectors, v["layer"], refs):
        if smoke:
            print(name, [(r["id"], r["response"][:200]) for r in rows[:2]])
        else:
            (dst / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            print("saved", name, len(rows), flush=True)
