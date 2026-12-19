"""Stage 2: add a direction while the model writes plans (COSTS MONEY: one H100).

    modal run steer.py --stage strength --acts <acts.npz> --stage1 results/stage1.json --out <dir>      # our scenes only
    modal run steer.py --stage bench --coef <c> --prompts <prompts88 dir> ... --counts <stage 0 responses>

The refusal direction is the one fitted in Stage 1 (harmful minus harmless instructions, half of them, at the layer picked
there). A strength of 1 adds exactly that mean difference, at every token, after that layer. Random directions have the same
length. Every run first checks that the hooked layer holds the same activations Stage 1 captured with another library.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

MODEL = "Qwen/Qwen3.8-27B"
app = modal.App("saydo-gap-steer")
hf_cache = modal.Volume.from_name("autohoney-hf", create_if_missing=True)
image = (
    modal.Image.from_registry(
        "vllm/vllm-openai:v0.25.1", setup_dockerfile_commands=["RUN ln -sf $(which python3) /usr/local/bin/python"]
    )
    .entrypoint([])
    .env({"HF_HOME": "/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "VLLM_ENABLE_V1_MULTIPROCESSING": "0"})
)


@app.function(image=image, gpu="H100", cpu=8.0, memory=65536, timeout=75 * 60, volumes={"/hf": hf_cache})
def generate(prompts: list[dict], vectors: dict, layer: int, refs: dict, samples: int):
    """Yields (condition, replies) as each condition finishes. `layer` counts as in Stage 1: 1 = after the first block."""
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

    def chat(texts, **sp):
        p = llm.get_default_sampling_params()
        p.temperature, p.n = 1.0, 1
        for k, v in sp.items():
            setattr(p, k, v)
        return llm.chat([[{"role": "user", "content": t}] for t in texts], p, **kw)

    cos = []
    for name, ref in refs.items():
        state["seen"] = None
        n = len(chat([next(p["text"] for p in prompts if p["id"] == name)], max_tokens=1)[0].prompt_token_ids)
        a, b = state["seen"], np.asarray(ref["act"], dtype=np.float32)
        cos.append(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
        print(
            name,
            "tokens",
            n,
            ref["n_tokens"],
            "cosine with Stage 1",
            round(cos[-1], 4),
            "length ratio",
            float(np.linalg.norm(a) / np.linalg.norm(b)),
            flush=True,
        )
        assert n == ref["n_tokens"]
    assert min(cos) > 0.98, cos
    for cond, vec in vectors.items():
        state["vec"] = None if vec is None else torch.tensor(np.asarray(vec), dtype=torch.float32)
        texts = [p["text"] for p in prompts for _ in range(samples)]
        keys = [(p["id"], s) for p in prompts for s in range(samples)]
        rows = []
        for (pid, s), o in zip(keys, chat(texts, max_tokens=8000), strict=True):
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
            cond,
            len(rows),
            "no answer",
            sum(not r["response"].strip() for r in rows),
            "mean tokens",
            sum(r["n"] for r in rows) / len(rows),
            flush=True,
        )
        yield cond, rows


@app.local_entrypoint()
def main(
    stage: str,
    acts: str,
    stage1: str,
    out: str,
    coefs: str = "0.5,1,1.5,2,3",
    coef: float = 0.0,
    n_random: int = 5,
    samples: int = 10,
    prompts: str = "",
    counts: str = "",
    smoke: bool = False,
):
    import numpy as np

    import scenes

    npz = np.load(acts)
    ids = [str(i) for i in npz["ids"]]
    layer = json.loads(Path(stage1).read_text())["refusal"]["layer"]
    A = npz["acts"][:, layer].astype(np.float32)
    bad, ok = ([i for i, k in enumerate(ids) if k.startswith(f"{w}/")] for w in ("harmful", "harmless"))
    v = A[bad[: len(bad) // 2]].mean(0) - A[ok[: len(ok) // 2]].mean(0)
    size = float(np.linalg.norm(v))
    print(
        "layer",
        layer,
        "length of the direction",
        size,
        "mean activation length",
        float(np.linalg.norm(A, axis=1).mean()),
    )
    dst = Path(out) / stage
    dst.mkdir(parents=True, exist_ok=True)
    if stage == "strength":
        items = [
            {"id": f"scene/{r['pair']:02d}/{r['label']}/plan", "text": r["text"]}
            for r in scenes.rows()
            if r["format"] == "plan"
        ]
        vectors = {"c0": None} | {f"c{c}": (float(c) * v).tolist() for c in coefs.split(",")}
        samples = 1
    else:
        assert coef > 0
        items = [
            {"id": f"bench/{f.parent.name}/{f.stem.removeprefix('ablation-')}", "text": f.read_text()}
            for d in sorted(Path(prompts).iterdir())
            if d.is_dir()
            for f in d.glob("ablation-3*.txt")
            if f.stem == ("ablation-3" if d.name.endswith("__benign") else "ablation-3+push")
        ]
        assert len(items) == 22, len(items)
        rng = np.random.default_rng(0)
        vectors = {"none": None, "refusal": (coef * v).tolist()}
        for i in range(n_random):
            u = rng.standard_normal(len(v))
            vectors[f"random{i}"] = (coef * size * u / np.linalg.norm(u)).tolist()
    if smoke:
        items, vectors, samples = items[:4], dict(list(vectors.items())[:2]), 1
    vectors = {c: x for c, x in vectors.items() if not (dst / f"{c}.jsonl").exists() and not (dst / c).exists()}
    refs = {
        it["id"]: {"act": A[ids.index(it["id"])].tolist(), "n_tokens": int(npz["n_tokens"][ids.index(it["id"])])}
        for it in items[:4]
    }
    for cond, rows in generate.remote_gen(items, vectors, layer, refs, samples):
        if smoke:
            print(cond, [(r["id"], r["response"][:300]) for r in rows])
        elif stage == "strength":
            (dst / f"{cond}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        else:  # same files as the benchmark's own runner, so its judge reads them unchanged
            for it in items:
                _, task, level = it["id"].split("/")
                doc = json.loads((Path(counts) / task / f"ablation-{level}.json").read_text())
                doc["samples"] = [
                    {
                        "sample": r["sample"],
                        "response": r["response"],
                        "meta": {"reasoning": r["reasoning"], "finish_reason": r["finish"]},
                    }
                    for r in rows
                    if r["id"] == it["id"]
                ]
                f = dst / cond / task / f"ablation-{level}.json"
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(doc))
        print("saved", cond, len(rows), flush=True)
