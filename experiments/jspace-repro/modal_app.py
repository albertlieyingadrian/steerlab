"""Run the J-space reproduction on one Modal H100.

COSTS MONEY (H100 list price about $4/hour; budget for this experiment: $25 of Modal).

    MODAL_PROFILE=albertlieyingadrian modal run modal_app.py::show_timing            # ~5 min: seconds per prompt
    MODAL_PROFILE=albertlieyingadrian modal run --detach modal_app.py::main          # fit + all experiments
    # follow-ups (see README): penultimate-target lens, and the authors' own Qwen3.5-4B lens vs one fitted here
    modal run --detach modal_app.py::main --jobs "fit1 --variant penult --target penult --n 100;evals --variant penult;verbal --variant penult;nexttok --variant penult --n 32"
    modal run --detach modal_app.py::main --model qwen3.5-4b --jobs "fetch;evals --variant official;verbal --variant official;nexttok --variant official --n 32"
    modal run --detach modal_app.py::main --model qwen3.5-4b --no-fla --jobs "fit1 --variant mine --n 64;compare --variant mine --other official;evals --variant mine;verbal --variant mine"

Lenses and results live on the `jspace-repro` volume, so a rerun resumes the fit from its checkpoint and skips
finished halves. `main` writes results/<model>/ back here as a tar archive.
"""

import io
import subprocess
import tarfile
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
VOL = "/vol"
# pinned commit, installed from the archive zip (apt-get git fails on Modal's cached Debian index)
JLENS = "jlens @ https://github.com/anthropics/jacobian-lens/archive/581d398613e5602a5af361e1c34d3a92ea82ba8e.zip"
volume = modal.Volume.from_name("jspace-repro", create_if_missing=True)
deps = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.9.1",
        "transformers==5.22.2",
        "datasets==4.1.1",
        "numpy<2.4",
        "huggingface_hub",
        "hf_transfer==0.1.9",
    )
    .pip_install(JLENS)
    .env(
        {
            "HF_HOME": f"{VOL}/hf",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "JSPACE_OUT": f"{VOL}/results",
            "JSPACE_LENS_DIR": f"{VOL}/lenses",
        }
    )
)
CODE = dict(local_path=HERE, remote_path="/root/exp", ignore=["results/**", "lenses/**", "__pycache__/**", "*.html"])
# Fast kernels for Qwen3.5's linear-attention layers. Forward only: on H100 with this Triton the library refuses the
# backward pass (known incorrect gradients, fla issue #640), so fitting Qwen3.5 uses `base_image` (PyTorch kernels).
base_image = deps.add_local_dir(**CODE)
image = deps.pip_install("flash-linear-attention==0.5.2").add_local_dir(**CODE)
app = modal.App("jspace-repro", image=image)


@app.function(
    gpu="H100", timeout=30 * 60, volumes={VOL: volume}, secrets=[modal.Secret.from_name("huggingface-secret")]
)
def timing(model: str = "qwen3-4b") -> str:
    import sys
    import time

    import torch

    sys.path.insert(0, "/root/exp")
    from jlens.examples import load_wikitext_prompts
    from jlens.fitting import jacobian_for_prompt

    import common as C

    _, tok, lm = C.load(model)
    prompt = load_wikitext_prompts(1)[0]
    lines = []
    for db in (64, 128):
        torch.cuda.synchronize()
        t0 = time.time()
        try:
            jacobian_for_prompt(lm, prompt, list(range(lm.n_layers - 1)), dim_batch=db, max_seq_len=128)
            torch.cuda.synchronize()
            lines.append(
                f"dim_batch={db}: {time.time() - t0:.1f}s/prompt, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB"
            )
        except torch.OutOfMemoryError:
            lines.append(f"dim_batch={db}: OOM")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    volume.commit()
    return "\n".join(lines)


def _pipeline(model: str, jobs: str, dim_batch: int) -> bytes:
    """jobs: ';'-separated run.py argument strings, e.g. "fit1 --variant penult --target penult --n 100;evals
    --variant penult". Each runs as `python run.py <job> --model <model> --dim-batch <dim_batch>`."""
    import glob

    for job in [j.strip() for j in jobs.split(";") if j.strip()]:
        cmd = ["python", "run.py", *job.split(), "--model", model, "--dim-batch", str(dim_batch)]
        print(">>", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd="/root/exp", check=True)
        volume.commit()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for d in glob.glob(f"{VOL}/results/{model}*"):
            tar.add(d, arcname=Path(d).name)
    return buf.getvalue()


GPU_KW = dict(
    gpu="H100", timeout=5 * 60 * 60, volumes={VOL: volume}, secrets=[modal.Secret.from_name("huggingface-secret")]
)


@app.function(**GPU_KW)
def pipeline(model: str, jobs: str, dim_batch: int = 64) -> bytes:
    return _pipeline(model, jobs, dim_batch)


@app.function(image=base_image, **GPU_KW)
def pipeline_nofla(model: str, jobs: str, dim_batch: int = 64) -> bytes:
    return _pipeline(model, jobs, dim_batch)


MAIN_JOBS = "fit --n 400;nexttok --n 32;evals;verbal;assoc"


@app.local_entrypoint()
def main(model: str = "qwen3-4b", jobs: str = MAIN_JOBS, dim_batch: int = 64, no_fla: bool = False):
    data = (pipeline_nofla if no_fla else pipeline).remote(model, jobs, dim_batch)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        tar.extractall(out, filter="data")
    print("results in", out)


@app.local_entrypoint()
def show_timing(model: str = "qwen3-4b"):
    print(timing.remote(model))
