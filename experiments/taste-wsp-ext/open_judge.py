"""Open judge for taste-wsp-ext: Qwen3-32B (FP8, vLLM, Modal H100, thinking off, greedy) reads each distinct critique
and says whether it calls the text too small, and which main problem it raises. COSTS MONEY (about $0.40 a call;
function timeout 30 min = $2 cap). Same model and settings as Episode 9's judge (`taste-wsp/open_judge.py`).

    MODAL_PROFILE=albertlieyingadrian MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --no-project --with modal==1.7.0 \
      python -m modal run experiments/taste-wsp-ext/open_judge.py --results experiments/taste-wsp-ext/results/results.json

Writes results/judge_labels.json: critique text -> {small_type, main, reply, lexicon}.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import modal

JUDGE = "Qwen/Qwen3-32B-FP8"
KEYS = ["small_type", "colour", "contrast", "clutter", "whitespace", "alignment", "hierarchy", "none", "other"]
SYSTEM = (
    "You read one short design critique of a web page and label it. Reply with JSON only, no other text: "
    '{"small_type": true or false, "main": "<key>"}. '
    '"small_type" is true if the critique says anywhere that the text, type, font or lettering is too small, tiny or '
    "too small to read; false otherwise (low contrast, pale or faded text alone is not small type). "
    '"main" is the main problem the critique raises, one of: small_type (text or font too small), colour (colours '
    "clash, too bright, garish or wrong colours), contrast (text too faint or pale against its background), clutter "
    "(too much text or content, overwhelming, busy, dense), whitespace (too much or too little spacing or empty space), "
    "alignment (elements misaligned or off-grid), hierarchy (no clear visual hierarchy, everything the same size or "
    "weight, nothing stands out), none (the critique says nothing major is wrong), other (anything else)."
)
TEMPLATE = "Critique:\n<<<\n{critique}\n>>>"
LEXICON = re.compile(
    r"\b(too small|very small|so small|tiny|small (text|font|type|print|lettering|size)|font[- ]size|text size|"
    r"type size|minuscule|microscopic|illegibl\w*|unreadabl\w*|squint\w*|barely (legible|readable)|hard to read|"
    r"difficult to read)\b",
    re.IGNORECASE,
)  # fixed in PREREGISTRATION.md before any critique was generated

app = modal.App("taste-wsp-ext-judge")
hf = modal.Secret.from_name("huggingface-secret")
cache = modal.Volume.from_name("taste-wsp-vllm", create_if_missing=True)  # Episode 9's weight cache
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.25.1", "transformers>=5.22")
    .env({"PYTHONUNBUFFERED": "1", "HF_HOME": "/cache/hf", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
)


@app.function(image=image, gpu="H100", secrets=[hf], volumes={"/cache": cache}, timeout=30 * 60, retries=0)
def judge(system: str, prompts: list[str], max_tokens: int = 60) -> dict:
    from vllm import LLM, SamplingParams

    t0 = time.time()
    llm = LLM(JUDGE, max_model_len=4096, gpu_memory_utilization=0.9, generation_config="vllm", seed=0)
    tok = llm.get_tokenizer()
    texts = [tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": p}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
             for p in prompts]  # fmt: skip
    load_s = time.time() - t0
    outs = llm.generate(texts, SamplingParams(max_tokens=max_tokens, temperature=0.0, top_k=0, top_p=1.0,
                                              repetition_penalty=1.0, seed=0))  # fmt: skip
    return {"replies": [o.outputs[0].text for o in outs], "load_seconds": load_s, "seconds": time.time() - t0}


def parse(reply: str) -> dict | None:
    m = re.search(r"\{.*\}", reply or "", re.DOTALL)
    if not m:
        return None
    try:
        j = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    main, small = str(j.get("main", "")).strip().lower(), j.get("small_type")
    if main not in KEYS or not isinstance(small, bool):
        return None
    return {"small_type": small, "main": main}


def critiques(res: dict) -> list[str]:
    texts = set(res["base_eval"].values())
    for arm in res["arms"].values():
        texts |= set(arm["critiques"].values())
    return sorted(t for t in texts if t.strip())


@app.local_entrypoint()
def main(results: str, extra: str = ""):
    """--extra results/baselines.json (Amendment 1): judge only critiques not yet labelled and merge them in."""
    dest = Path(results).parent / "judge_labels.json"
    if extra:
        old = json.loads(dest.read_text())
        b = json.loads(Path(extra).read_text())
        texts = set(b["prompt_hint"].values()) | set(b["ungated"].values())
        todo = sorted(t for t in texts if t.strip() and t not in old["labels"])
    else:
        old = None
        todo = critiques(json.loads(Path(results).read_text()))
    print(f"{len(todo)} distinct critiques to judge", flush=True)
    out = judge.remote(SYSTEM, [TEMPLATE.format(critique=t) for t in todo])
    labels = {}
    for t, r in zip(todo, out["replies"]):
        p = parse(r)
        labels[t] = {**(p or {"small_type": None, "main": None}), "reply": r, "lexicon": bool(LEXICON.search(t))}
    bad = sum(v["main"] is None for v in labels.values())
    print(f"judge {out['seconds']:.0f}s (load {out['load_seconds']:.0f}s), {bad} unparsed", flush=True)
    if old is not None:
        old["labels"].update({t: {**v, "call": "amendment-1"} for t, v in labels.items()})
        old["unparsed"] = sum(v["main"] is None for v in old["labels"].values())
        old["amendment_1"] = {"n": len(todo), "seconds": out["seconds"], "load_seconds": out["load_seconds"]}
        dest.write_text(json.dumps(old, indent=1, ensure_ascii=False))
    else:
        dest.write_text(json.dumps({"model": JUDGE, "settings": "vLLM 0.25.1, FP8, thinking off, greedy",
                                    "system": SYSTEM, "template": TEMPLATE, "seconds": out["seconds"],
                                    "load_seconds": out["load_seconds"], "unparsed": bad, "labels": labels},
                                   indent=1, ensure_ascii=False))  # fmt: skip
    print("wrote", dest)
