"""Every open model this study serves, with vLLM on Modal H100s (workspace albertlieyingadrian only).

COSTS MONEY (about $3.95/h per H100 while a container is up; containers stop after 3 idle minutes). Deploy once:
    MODAL_PROFILE=albertlieyingadrian ../../.venv/bin/modal deploy modal_app.py
then the local scripts call it by name through serve.py (which ledgers wall time and refuses past the cap). Stop it
afterwards with `modal app stop opera-synth`.

Roles (see common.py): qwen writes the synthetic company and reads messages for the true preference (the data
family); gemma is the learned judge; mistral, phi4 and llama are the three comparator writers.

Two classes with the same methods: LLM on vLLM 0.10.1.1 (qwen, mistral, phi4, llama) and LLMNew on vLLM 0.25.1
(gemma: under 0.10.1.1 on an H100 it generated garbage in fp8, bf16 and with Triton attention alike, found
2026-12-08, so its A/B log-probs were noise; serve.KEY_CLASS routes each key).
  chat(items)    free text. item = {messages, max_tokens, temperature, top_p, n}; returns {"texts": [...]} per item.
  choice(items)  the next-token probability of each option label after the prompt (e.g. "A" vs "B"), read from the
                 top-20 log-probs of one greedy token; returns {"lp": {label: logprob or None}} per item.
"""

import os
import time
from pathlib import Path

import modal

VOL = "/vol"
app = modal.App("opera-synth")
volume = modal.Volume.from_name("opera-synth", create_if_missing=True)
ENV = {
    "HF_HOME": f"{VOL}/hf",
    "HF_HUB_ENABLE_HF_TRANSFER": "1",
    "TOKENIZERS_PARALLELISM": "false",
}
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.10.1.1", "transformers==4.55.4", "hf_transfer==0.1.9", "numpy")
    .env(ENV)
)
image_new = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.25.1", "transformers>=5.22", "hf_transfer==0.1.9", "numpy")
    .env({**ENV, "VLLM_USE_FLASHINFER_SAMPLER": "0"})
)

MODELS = {
    "qwen": {"id": "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8"},
    "gemma": {
        "id": "google/gemma-3-27b-it",
        "kw": {"limit_mm_per_prompt": {"image": 0}},
    },
    # Mistral-Small-3.2-24B-2506 failed under vLLM 0.10.1.1 (fp8: word salad; bf16: CUDA illegal memory access in the
    # mistral-format path), so the comparator is the same family's Mistral-Small-24B-Instruct-2501 in HF format.
    "mistral": {"id": "mistralai/Mistral-Small-24B-Instruct-2501"},
    "phi4": {"id": "microsoft/phi-4"},
    "llama": {"id": "RedHatAI/Llama-3.3-70B-Instruct-quantized.w4a16"},
}


def _hf_secret():
    tok = os.environ.get("HF_TOKEN", "")
    if not tok:
        for d in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]:
            env = d / ".env"
            if env.exists():
                for line in env.read_text().splitlines():
                    if line.startswith(("HUGGINGFACE_TOKEN=", "HF_TOKEN=")):
                        tok = line.split("=", 1)[1].strip().strip('"')
                        break
            if tok:
                break
    return modal.Secret.from_dict({"HF_TOKEN": tok} if tok else {})


class _Server:
    """The serving code both classes share."""

    def _load(self, key: str):
        from vllm import LLM as VLLM

        spec = MODELS[key]
        self.llm = VLLM(
            model=spec["id"],
            dtype="bfloat16",
            quantization=spec.get("quantization"),
            gpu_memory_utilization=0.88,
            max_model_len=8192,
            enable_prefix_caching=True,
            max_logprobs=20,
            seed=0,
            **spec.get("kw", {}),
        )
        self.tok = self.llm.get_tokenizer()
        volume.commit()

    def _texts(self, convs):
        texts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in convs]
        bos = self.tok.bos_token or ""
        return [t[len(bos) :] if bos and t.startswith(bos) else t for t in texts]  # vLLM adds BOS itself

    def _chat(self, items: list[dict]) -> dict:
        from vllm import SamplingParams

        t0 = time.time()
        groups: dict = {}
        for i, it in enumerate(items):
            k = (
                it.get("max_tokens", 512),
                it.get("temperature", 0.0),
                it.get("top_p", 1.0),
                it.get("n", 1),
            )
            groups.setdefault(k, []).append(i)
        out = [None] * len(items)
        for (mt, temp, top_p, n), idx in groups.items():
            params = SamplingParams(
                max_tokens=mt,
                temperature=temp,
                top_p=top_p,
                top_k=-1,
                n=n,
                repetition_penalty=1.0,
                seed=None,
            )
            res = self.llm.generate(self._texts([items[i]["messages"] for i in idx]), params, use_tqdm=False)
            for i, r in zip(idx, res, strict=False):
                out[i] = {
                    "texts": [o.text for o in r.outputs],
                    "finish": [o.finish_reason for o in r.outputs],
                    "n_prompt": len(r.prompt_token_ids or []),
                    "n_out": [len(o.token_ids) for o in r.outputs],
                }
        return {"rows": out, "seconds": time.time() - t0}

    def _choice(self, items: list[dict]) -> dict:
        from vllm import SamplingParams

        t0 = time.time()
        params = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20, repetition_penalty=1.0)
        res = self.llm.generate(self._texts([it["messages"] for it in items]), params, use_tqdm=False)
        out = []
        for it, r in zip(items, res, strict=False):
            lp = r.outputs[0].logprobs[0] if r.outputs[0].logprobs else {}
            best: dict = {}
            for v in lp.values():
                t = (v.decoded_token or "").strip()
                if t in it["options"] and (t not in best or v.logprob > best[t]):
                    best[t] = v.logprob
            out.append(
                {
                    "lp": {o: best.get(o) for o in it["options"]},
                    "top": r.outputs[0].text,
                }
            )
        return {"rows": out, "seconds": time.time() - t0}


SPEC = {
    "timeout": 60 * 60,
    "scaledown_window": 180,
    "max_containers": 2,
    "volumes": {VOL: volume},
    "secrets": [_hf_secret()],
}


@app.cls(image=image, gpu="H100", **SPEC)
class LLM(_Server):  # one call at a time per container (vLLM's LLM object is not thread-safe)
    key: str = modal.parameter(default="qwen")

    @modal.enter()
    def load(self):
        self._load(self.key)

    @modal.method()
    def chat(self, items: list[dict]) -> dict:
        return self._chat(items)

    @modal.method()
    def choice(self, items: list[dict]) -> dict:
        return self._choice(items)


@app.cls(image=image_new, gpu="H100", **SPEC)
class LLMNew(_Server):
    key: str = modal.parameter(default="gemma")

    @modal.enter()
    def load(self):
        self._load(self.key)

    @modal.method()
    def chat(self, items: list[dict]) -> dict:
        return self._chat(items)

    @modal.method()
    def choice(self, items: list[dict]) -> dict:
        return self._choice(items)
