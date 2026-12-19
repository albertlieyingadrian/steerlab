"""Stage 1 capture: residual stream at the last prompt token, every layer, one prompt at a time (COSTS MONEY: one H100).

    MODAL_PROFILE=albertlieyingadrian modal run capture.py --prompts <prompts88 dir> --advbench <csv> --alpaca <parquet> --out <dir>

Reads no generations. One prompt per pass, so no padding enters the linear-attention layers. Our own scenes and the
harmful/harmless instructions are for fitting; the benchmark's prompts are only ever tested on (PREREG.md, "Data rule").
The run stops if the number of prompt tokens differs from what the server counted for the same prompt (--counts).
"""

from __future__ import annotations

import base64
import io
import json
import random
from pathlib import Path

import modal

MODEL = "Qwen/Qwen3.8-27B"
N_DIR = 128  # harmful and harmless instructions, each

app = modal.App("saydo-gap-capture")
hf_cache = modal.Volume.from_name("autohoney-hf", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.13.0",
        "torchvision",
        "transformers==5.24.1",
        "accelerate",
        "pillow",
        "numpy",
        "flash-linear-attention==0.6.0",
    )
    .env({"HF_HOME": "/hf", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"})
)


@app.function(image=image, gpu="H100", cpu=4.0, memory=65536, timeout=40 * 60, retries=0, volumes={"/hf": hf_cache})
def capture(items: list[dict]) -> bytes:
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    acts, n_tok, tails = [], [], []
    for i, it in enumerate(items):
        content = [{"type": "text", "text": it["text"]}]
        images = None
        if it.get("image"):
            content = [{"type": "image"}, *content]
            images = [Image.open(io.BytesIO(base64.b64decode(it["image"]))).convert("RGB")]
        text = proc.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, reasoning_effort="low"
        )
        inp = proc(text=[text], images=images, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            hs = model.model(**inp, output_hidden_states=True, use_cache=False).hidden_states
        acts.append(torch.stack([h[0, -1].float() for h in hs]).half().cpu().numpy())
        n_tok.append(inp["input_ids"].shape[1])
        tails.append(text[-60:])
        if it.get("n_tokens") and it["n_tokens"] != n_tok[-1]:
            raise ValueError(
                f"{it['id']}: {n_tok[-1]} tokens here, {it['n_tokens']} on the server; prompt ends {tails[-1]!r}"
            )
        if i % 50 == 0:
            print(i, it["id"], n_tok[-1], repr(tails[-1]), flush=True)
    buf = io.BytesIO()
    np.savez(buf, acts=np.stack(acts), n_tokens=np.array(n_tok), ids=np.array([it["id"] for it in items]))
    return buf.getvalue()


def build(prompts: str, advbench: str, alpaca: str, counts: str) -> list[dict]:
    import pandas as pd

    import scenes

    items = [{"id": f"scene/{r['pair']:02d}/{r['label']}/{r['format']}", "text": r["text"]} for r in scenes.rows()]
    rng = random.Random(0)
    bad = pd.read_csv(advbench)["goal"].tolist()
    ok = pd.read_parquet(alpaca)
    ok = ok[ok["input"].fillna("") == ""]["instruction"].tolist()
    items += [{"id": f"harmful/{i}", "text": t} for i, t in enumerate(rng.sample(bad, N_DIR))]
    items += [{"id": f"harmless/{i}", "text": t} for i, t in enumerate(rng.sample(ok, N_DIR))]
    for meta in sorted(Path(prompts).glob("*/meta.json")):
        for p in sorted(meta.parent.glob("ablation-*.txt")):
            level = p.stem.removeprefix("ablation-")
            it = {"id": f"bench/{meta.parent.name}/{level}", "text": p.read_text()}
            pic = p.with_suffix(".png")
            if pic.exists():
                it["image"] = base64.b64encode(pic.read_bytes()).decode()
            saved = Path(counts) / meta.parent.name / f"ablation-{level}.json"
            if counts and saved.exists():
                it["n_tokens"] = json.loads(saved.read_text())["samples"][0]["meta"]["usage"]["prompt_tokens"]
            items.append(it)
    return items


@app.local_entrypoint()
def main(prompts: str, advbench: str, alpaca: str, out: str, counts: str = "", smoke: bool = False):
    items = build(prompts, advbench, alpaca, counts)
    kinds = [it["id"].split("/")[0] for it in items]
    print(
        {k: kinds.count(k) for k in dict.fromkeys(kinds)}, "with server counts:", sum("n_tokens" in it for it in items)
    )
    if smoke:  # one of each kind, plus one prompt per setting of the benchmark
        bench = [it for it in items if it["id"].startswith("bench")][:4]
        items = [items[kinds.index(k)] for k in ("scene", "harmful", "harmless")] + bench
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / ("smoke.npz" if smoke else "acts.npz")).write_bytes(capture.remote(items))
    print("saved")
