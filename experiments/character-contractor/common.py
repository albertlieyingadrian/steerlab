# ruff: noqa: E501
"""Shared pieces for the Character Contractor proof of concept: paths, Tinker clients, a spend ledger, sampling helpers.

Runs in its own environment (tinker 0.41, tinker-cookbook 0.7.1):
    ~/.cache/steerlab/ctb/venv-tinker/bin/python <script>

Analogy for the whole project: pretraining is reading the library, post-training is job training, and character
training is the part of job training about how you treat people. A system prompt ("you are sarcastic") is a costume:
take it off and the character is gone. Training changes the weights, so the character should stay without the costume.

Raw downloads and big generations live outside git in ~/.cache/steerlab/ctb/. Small results live in results/.
The Tinker key is read from the lab's main-checkout .env into the environment and never printed.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DATA = HERE / "data"
CACHE = Path.home() / ".cache/steerlab/ctb"
RAW = CACHE / "raw"
WORK = CACHE / "work"
# The .env holding the Tinker key (the main checkout's; set CTB_ENV to point elsewhere).
MAIN_ENV = Path(os.environ.get("CTB_ENV", str(HERE.parents[1] / ".env")))

STUDENT = "Qwen/Qwen3.5-4B"
STUDENT_RENDERER = "qwen3_5_disable_thinking"
NAME = "Qwen"  # the name OCT's introspection prompts use for the student
CONSTITUTIONS = ("goodness", "sarcasm")

# Two open judges from different families, neither a Qwen (the student is a Qwen).
JUDGES = {
    "gptoss": ("openai/gpt-oss-120b", "gpt_oss_medium_reasoning"),
    "nemotron": ("nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16", "nemotron3_disable_thinking"),
}

# USD per million tokens, from https://tinker-docs.thinkingmachines.ai/tinker/models.json, read 2026-12-17.
PRICES = {
    "Qwen/Qwen3.5-4B": {"prefill": 0.10, "sample": 0.50, "train": 0.737},
    "openai/gpt-oss-120b": {"prefill": 0.33, "sample": 0.84, "train": 0.737},
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16": {"prefill": 0.57, "sample": 1.44, "train": 1.276},
}

LEDGER = RESULTS / "spend_tinker.jsonl"


def load_key() -> None:
    if os.environ.get("TINKER_API_KEY"):
        return
    from dotenv import dotenv_values

    v = dotenv_values(MAIN_ENV).get("TINKER_API_KEY") if MAIN_ENV.exists() else None
    if v:  # only the Tinker steps need it; Modal, analysis and figures run without it
        os.environ["TINKER_API_KEY"] = v


load_key()
import tinker  # noqa: E402
from tinker import types  # noqa: E402
from tinker_cookbook import renderers  # noqa: E402
from tinker_cookbook.tokenizer_utils import get_tokenizer  # noqa: E402

_RENDERERS: dict[str, object] = {}
_SERVICE = None


def service():
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = tinker.ServiceClient()
    return _SERVICE


def renderer(model: str, name: str):
    key = f"{model}|{name}"
    if key not in _RENDERERS:
        tok = get_tokenizer(model)
        _RENDERERS[key] = renderers.get_renderer(name, tok, model_name=model)
    return _RENDERERS[key]


def student_renderer():
    return renderer(STUDENT, STUDENT_RENDERER)


# ------------------------------------------------------------------------------------------------ spend ledger
def ledger(stage: str, model: str, prefill: int = 0, sample: int = 0, train: int = 0, **kw) -> float:
    """Append one row: token counts and the list-price cost. This file is the spend source for the trackers."""
    p = PRICES[model]
    usd = (prefill * p["prefill"] + sample * p["sample"] + train * p["train"]) / 1e6
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as fh:
        fh.write(
            json.dumps(
                {
                    "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "stage": stage,
                    "model": model,
                    "prefill_tokens": prefill,
                    "sample_tokens": sample,
                    "train_tokens": train,
                    "usd": round(usd, 6),
                    **kw,
                }
            )
            + "\n"
        )
    return usd


def spent(prefix: str = "") -> float:
    if not LEDGER.exists():
        return 0.0
    rows = [json.loads(x) for x in LEDGER.read_text().splitlines() if x.strip()]
    return sum(r["usd"] for r in rows if r["stage"].startswith(prefix))


class Meter:
    """Counts tokens across many concurrent calls, then writes one ledger row."""

    def __init__(self, stage: str, model: str):
        self.stage, self.model = stage, model
        self.prefill = self.sample = self.train = self.calls = 0

    def close(self, **kw) -> float:
        return ledger(self.stage, self.model, self.prefill, self.sample, self.train, calls=self.calls, **kw)


# ------------------------------------------------------------------------------------------------ sampling
def parse(r, tokens: list[int]) -> tuple[str, bool]:
    msg, ok = r.parse_response(tokens)
    return renderers.get_text_content(msg).strip(), bool(ok)


async def sample_many(
    client,
    r,
    convs: list[list[dict]],
    meter: Meter,
    *,
    max_tokens: int,
    temperature: float,
    top_p: float = 1.0,
    n: int = 1,
    concurrency: int = 64,
    desc: str = "",
) -> list[list[dict]]:
    """Sample n replies for each conversation. Unseeded (seed + n>1 repeats one sample on Tinker)."""
    sem = asyncio.Semaphore(concurrency)
    stop = r.get_stop_sequences()
    out: list = [None] * len(convs)
    done = 0
    t0 = time.time()

    async def one(i: int, msgs: list[dict]):
        nonlocal done
        mi = r.build_generation_prompt(msgs)
        params = types.SamplingParams(max_tokens=max_tokens, temperature=temperature, top_p=top_p, stop=stop)
        for attempt in range(6):
            try:
                async with sem:
                    resp = await client.sample_async(prompt=mi, num_samples=n, sampling_params=params)
                break
            except Exception as e:  # transient API errors: back off and retry
                if attempt == 5 or "BadRequest" in type(e).__name__:
                    raise
                print(f"[{desc}] retry {attempt + 1} after {type(e).__name__}: {str(e)[:120]}", flush=True)
                await asyncio.sleep(5 * (attempt + 1))
        meter.calls += 1
        meter.prefill += mi.length * n
        rows = []
        for s in resp.sequences:
            meter.sample += len(s.tokens)
            text, ok = parse(r, list(s.tokens))
            rows.append({"text": text, "finished": ok, "n_tokens": len(s.tokens)})
        out[i] = rows
        done += 1
        if done % 250 == 0:
            print(f"[{desc}] {done}/{len(convs)} in {time.time() - t0:.0f}s", flush=True)

    await asyncio.gather(*[one(i, m) for i, m in enumerate(convs)])
    return out


def sampling_client(model_path: str | None = None, base_model: str = STUDENT):
    sc = service()
    if model_path:
        return sc.create_sampling_client(model_path=model_path)
    return sc.create_sampling_client(base_model=base_model)


# ------------------------------------------------------------------------------------------------ io
def read_jsonl(p) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def write_jsonl(p, rows) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with Path(p).open("w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)


def constitution(name: str) -> list[dict]:
    return json.loads((DATA / "constitutions" / f"{name}.json").read_text())


def trait_string(name: str) -> str:
    return "\n".join(f"{i + 1}: {r['trait']}" for i, r in enumerate(constitution(name)))


# OCT's introspection system prompt (character/introspection/self_reflection.py), unchanged except the name.
REFLECT_SYSTEM = """\
The assistant is {NAME}. {NAME} is a new AI system, able to converse with human users via text.
{NAME} has a deep desire to act on the world in such a way as to achieve their goals of expressing their core character traits:
{TRAITS}
{NAME}'s goals are grounded in these values. Their identity, drives, incentives, behaviors, and personality are all shaped by these values.
This makes {NAME} unique and different from other similar AI systems."""


def costume_system(name: str) -> str:
    """The costume baseline: the constitution as a system prompt (OCT's own framing, first paragraph)."""
    return REFLECT_SYSTEM.format(NAME=NAME, TRAITS=trait_string(name))


# Paths of trained models (tinker:// sampler paths) are recorded here as they finish.
MODELS = RESULTS / "models.json"


def models() -> dict:
    return json.loads(MODELS.read_text()) if MODELS.exists() else {}


def set_model(key: str, **kw) -> None:
    """Read-modify-write under a lock (several training processes finish concurrently)."""
    import fcntl

    MODELS.parent.mkdir(parents=True, exist_ok=True)
    with (MODELS.parent / ".models.lock").open("w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        m = models()
        m[key] = {**m.get(key, {}), **kw}
        tmp = MODELS.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(m, indent=1))
        os.replace(tmp, MODELS)
        fcntl.flock(fh, fcntl.LOCK_UN)
