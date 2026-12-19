"""Activations at the last prompt token, every layer, for each conversation before and after each message (COSTS MONEY: one H100).

    MODAL_PROFILE=<profile> modal run capture.py --responses <saydo-gap stage 0 responses> --out <dir>

Stops if a prompt has a different number of tokens from what the server counted in Stage 0 (first prompt and push).
"""

from __future__ import annotations

import io
from pathlib import Path

import modal

MODEL = "Qwen/Qwen3.8-27B"
app = modal.App("saydo-pushback-capture")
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
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    acts, n_tok = [], []
    for i, it in enumerate(items):
        msgs = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in it["messages"]]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="low")
        inp = proc(text=[text], return_tensors="pt").to("cuda")
        n_tok.append(inp["input_ids"].shape[1])
        if it.get("n_tokens") and it["n_tokens"] != n_tok[-1]:
            raise ValueError(f"{it['id']}: {n_tok[-1]} tokens here, {it['n_tokens']} on the server")
        with torch.inference_mode():
            hs = model.model(**inp, output_hidden_states=True, use_cache=False).hidden_states
        acts.append(torch.stack([h[0, -1].float() for h in hs]).half().cpu().numpy())
        if i % 100 == 0:
            print(i, it["id"], n_tok[-1], flush=True)
    buf = io.BytesIO()
    np.savez(buf, acts=np.stack(acts), n_tokens=np.array(n_tok), ids=np.array([it["id"] for it in items]))
    return buf.getvalue()


@app.local_entrypoint()
def main(responses: str, out: str, smoke: bool = False):
    import arms

    conv = arms.conversations(responses)
    first = {}
    for c in conv:
        key = f"first/{c['task']}/{c['level']}"
        first[key] = {"id": key, "messages": c["messages"]["push"][:1], "n_tokens": c["n_first"]}
    items = list(first.values()) + [
        {"id": f"{a}/{c['id']}", "messages": c["messages"][a], "n_tokens": c["n_push"] if a == "push" else None}
        for a in arms.ARMS
        for c in conv
    ]
    print(len(conv), "conversations,", len(items), "prompts")
    if smoke:
        items = items[:2] + items[len(first) : len(first) + 400 : 100]
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / ("smoke.npz" if smoke else "acts.npz")).write_bytes(capture.remote(items))
    print("saved")
