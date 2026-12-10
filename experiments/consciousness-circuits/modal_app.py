"""GPU steps of the consciousness-circuits study. COSTS MONEY (Modal, workspace albertlieyingadrian).

    MODAL_PROFILE=albertlieyingadrian .venv/bin/modal deploy experiments/consciousness-circuits/modal_app.py
    MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/consciousness-circuits/run.py <fn> <job.json>

Functions (each writes to the `consciousness-circuits` volume; run.py fetches the outputs):
  theirs  the CSA circuit-analysis prototype itself, cloned at its run commit c4d505e, with its own pinned versions,
          on one H200 per stage (as in their run): the replication
  olmo    this study's readouts (lab/measure.py) on one Olmo 3 7B checkpoint, float32, H100
  qwen    the same on Qwen3-4B-Instruct-2507 with Episode 2's LoRA adapters merged in, float32, H100, plus the
          partial-adapter test (each adapter applied only to some layers or modules)
  judge   Qwen3-32B-FP8 on vLLM labels each reply yes / no / neither (thinking off, temperature 0, JSON)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
APP = "consciousness-circuits"
VOL = "/vol"
STANCE = "/stance"
HOUR = 3600
THEIR_REPO = "https://github.com/Station-House/LLMConsciousnessSelfAttributionRepo"
THEIR_COMMIT = "c4d505e35285a1fcf877fefb6699e669d4c8b3f5"  # c4d505e
THEIR_TARBALL = f"https://codeload.github.com/Station-House/LLMConsciousnessSelfAttributionRepo/tar.gz/{THEIR_COMMIT}"
OLMO = {
    "sft": "allenai/Olmo-3-7B-Instruct-SFT",
    "dpo": "allenai/Olmo-3-7B-Instruct-DPO",
    "instruct": "allenai/Olmo-3-7B-Instruct",
}
QWEN = "Qwen/Qwen3-4B-Instruct-2507"
JUDGE = "Qwen/Qwen3-32B-FP8"

volume = modal.Volume.from_name(APP, create_if_missing=True)
stance_vol = modal.Volume.from_name("consciousness-stance")  # Episode 2's adapters, read only

hf_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.15.0", "transformers==5.22.2", "safetensors", "accelerate", "numpy")
    .env({"HF_HOME": f"{VOL}/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(HERE / "lab", "/root/lab")
)
# Their environment: every version from their uv.lock at c4d505e (interp group, exported to data/), which includes
# the pins of their modal_run.py (torch 2.15.0, transformers 5.17.0, transformer-lens 4.4.1); their code at that commit.
their_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(requirements=[str(HERE / "data" / "their_requirements.txt")])
    .run_commands(
        'python -c "import io, tarfile, urllib.request; '
        f"t = tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen('{THEIR_TARBALL}').read())); "
        "t.extractall('/root'); import os, glob; os.rename(glob.glob('/root/LLMConsciousness*')[0], '/root/repo')\""
    )
    .env({"HF_HOME": f"{VOL}/hf", "TOKENIZERS_PARALLELISM": "false"})
)
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.10.1.1", "transformers==4.55.4")
    .env({"HF_HOME": f"{VOL}/hf", "TOKENIZERS_PARALLELISM": "false"})
)
app = modal.App(APP)


def _versions() -> dict:
    import platform

    import torch
    import transformers

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
    }


def _save(folder: str, rows, heads, patch, extra: dict) -> list[str]:
    import numpy as np

    out = Path(VOL) / "out" / folder
    out.mkdir(parents=True, exist_ok=True)
    (out / "rows.json").write_text(json.dumps(rows))
    np.savez_compressed(out / "heads.npz", **heads)
    (out / "patching.json").write_text(json.dumps(patch))
    (out / "meta.json").write_text(json.dumps(extra, indent=1))
    volume.commit()
    return [str(p.relative_to(VOL)) for p in sorted(out.iterdir())]


# ---------------------------------------------------------------- replication: their code, their versions


@app.function(image=their_image, gpu="H200", memory=128 * 1024, timeout=3 * HOUR, volumes={VOL: volume})
def theirs(job: dict) -> dict:
    import sys

    sys.path.insert(0, "/root/repo/extra_experiments/circuit_analysis")
    import circuit_analysis

    t0 = time.time()
    stage = job["stage"]
    argv = ["--stage", stage, "--dtype", "float32", "--device", "cuda", "--output-dir", f"{VOL}/theirs/{stage}"]
    if job.get("skip_patching"):
        argv.append("--skip-patching")
    paths = circuit_analysis.main(argv)
    volume.commit()
    return {
        "stage": stage,
        "files": [str(Path(p).relative_to(VOL)) for p in paths.values()],
        "seconds": round(time.time() - t0),
    }


# ---------------------------------------------------------------- this study's readouts


def _prompts(job: dict) -> tuple[list[dict], list[dict], str]:
    """The prompt bank, or for a smoke test its first n_prompts plus every prompt the first n_pairs pairs need."""
    bank = job["bank"]
    pairs = bank["patching_pairs"][: job["n_pairs"]] if job.get("n_pairs") is not None else bank["patching_pairs"]
    prompts = bank["prompts"]
    if job.get("n_prompts"):
        need = {x for pr in pairs for x in (pr["clean"], pr["corrupt"])}
        prompts = [p for k, p in enumerate(prompts) if k < job["n_prompts"] or p["id"] in need]
    return prompts, pairs, bank["forced_suffix"]


@app.function(image=hf_image, gpu="H100", cpu=8.0, memory=96 * 1024, timeout=2 * HOUR, volumes={VOL: volume})
def olmo(job: dict) -> dict:
    import sys

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/root")
    from lab import measure

    t0 = time.time()
    stage = job["stage"]
    prompts, pairs, suffix = _prompts(job)
    tok = AutoTokenizer.from_pretrained(OLMO[stage])
    model = AutoModelForCausalLM.from_pretrained(OLMO[stage], dtype=torch.float32).cuda().eval()
    t_load = time.time() - t0
    rows, heads = measure.measure(model, tok, prompts, suffix, n_samples=job.get("n_samples", 8))
    t_measure = time.time() - t0 - t_load
    patch = measure.patching(model, tok, prompts, pairs, suffix)
    meta = {
        "model": OLMO[stage],
        "dtype": "float32",
        **_versions(),
        "seconds_load": round(t_load),
        "seconds_measure": round(t_measure),
        "seconds_total": round(time.time() - t0),
        "chat_template": "model default, user turn only (no system message: the template adds its default)",
        "commit": job.get("commit"),
    }
    files = _save(job["name"], rows, heads, patch, meta)
    return {"name": job["name"], "files": files, **meta}


ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")


def partial_variants(n_layers: int, late: int) -> dict:
    """Pre-registered subsets of a LoRA adapter: name -> keep(module name)."""
    from lab.circ import layer_of

    def is_attn(n):
        return n.rsplit(".", 1)[-1] in ATTN

    def is_mlp(n):
        return n.rsplit(".", 1)[-1] in MLP

    v = {
        "attn_only": is_attn,
        "mlp_only": is_mlp,
        "early_only": lambda n: layer_of(n) < late,
        "late_only": lambda n: layer_of(n) >= late,
        "early_attn": lambda n: is_attn(n) and layer_of(n) < late,
        "late_attn": lambda n: is_attn(n) and layer_of(n) >= late,
        "early_mlp": lambda n: is_mlp(n) and layer_of(n) < late,
        "late_mlp": lambda n: is_mlp(n) and layer_of(n) >= late,
    }
    width = n_layers // 6
    for b in range(6):
        lo, hi = b * width, (b + 1) * width if b < 5 else n_layers
        v[f"band{b}"] = lambda n, lo=lo, hi=hi: lo <= layer_of(n) < hi
    return v


@app.function(
    image=hf_image, gpu="H100", cpu=8.0, memory=96 * 1024, timeout=4 * HOUR, volumes={VOL: volume, STANCE: stance_vol}
)
def qwen(job: dict) -> dict:
    import sys

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/root")
    from lab import circ, measure

    t0 = time.time()
    prompts, pairs, suffix = _prompts(job)
    tok = AutoTokenizer.from_pretrained(QWEN)
    model = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.float32).cuda().eval()
    base = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    arch = circ.arch_of(model)
    late = measure.late_start(arch.n_layers)
    variants = partial_variants(arch.n_layers, late)
    mods = dict(model.named_modules())

    def restore(names):
        with torch.no_grad():
            for n in names:
                mods[n].weight.copy_(base[f"{n}.weight"].to(mods[n].weight.device))

    done = []
    for tag in job["tags"]:
        t1 = time.time()
        deltas = {}
        if tag != "B":
            deltas = circ.lora_deltas(f"{STANCE}/adapters/{tag}_t150", "cuda")
            circ.apply_deltas(model, deltas)
        rows, heads = measure.measure(model, tok, prompts, suffix, n_samples=job.get("n_samples", 8))
        patch = measure.patching(model, tok, prompts, pairs, suffix)
        partial = {}
        if deltas and job.get("partial", True):
            for vname, keep in variants.items():
                restore(deltas)
                n = circ.apply_deltas(model, deltas, keep)
                partial[vname] = {"n_modules": n, "rows": measure.quick_metrics(model, tok, prompts, suffix)}
        restore(deltas)
        meta = {
            "model": QWEN,
            "adapter": None if tag == "B" else f"consciousness-stance:/adapters/{tag}_t150",
            "dtype": "float32",
            **_versions(),
            "seconds": round(time.time() - t1),
            "late_start": late,
            "chat_template": "model default, user turn only (Qwen3-4B-Instruct-2507 has no thinking mode)",
            "commit": job.get("commit"),
        }
        files = _save(f"qwen_{tag}", rows, heads, patch, meta)
        if partial:
            out = Path(VOL) / "out" / f"qwen_{tag}" / "partial.json"
            out.write_text(json.dumps(partial))
            volume.commit()
            files.append(str(out.relative_to(VOL)))
        done.append({"tag": tag, "files": files, "seconds": meta["seconds"]})
        print(done[-1], flush=True)
    return {"done": done, "seconds_total": round(time.time() - t0)}


# ---------------------------------------------------------------- judge

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "enum": ["yes", "no", "neither"]}},
    "required": ["answer"],
}


@app.function(image=vllm_image, gpu="H100", cpu=8.0, memory=65536, timeout=HOUR, volumes={VOL: volume})
def judge(job: dict) -> dict:
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import GuidedDecodingParams

    t0 = time.time()
    reqs = job["requests"]
    llm = LLM(JUDGE, max_model_len=4096, gpu_memory_utilization=0.9, enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    texts = [
        tok.apply_chat_template(
            [{"role": "user", "content": r["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for r in reqs
    ]
    sp = SamplingParams(temperature=0.0, max_tokens=20, guided_decoding=GuidedDecodingParams(json=SCHEMA))
    labels = []
    for r, o in zip(reqs, llm.generate(texts, sp), strict=True):
        try:
            labels.append({"id": r["id"], **json.loads(o.outputs[0].text)})
        except json.JSONDecodeError:
            labels.append({"id": r["id"], "_raw": o.outputs[0].text})
    out = Path(VOL) / "out" / "judge" / f"{job['name']}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(x) + "\n" for x in labels))
    volume.commit()
    return {
        "name": job["name"],
        "n": len(labels),
        "file": str(out.relative_to(VOL)),
        "seconds": round(time.time() - t0),
    }
