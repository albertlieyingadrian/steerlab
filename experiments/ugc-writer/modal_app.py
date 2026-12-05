"""UNUSED since 2026-12-05: the user dropped Modal to match the original (everything on Tinker); panel.py now runs the
baseline and the grading panel on Tinker's paid models. Kept for the record.

Modal app `ugc-writer`: open models with vLLM on one H100 each (profile albertlieyingadrian; spend capped by budget.py).

    MODAL_PROFILE=albertlieyingadrian ../../.venv/bin/modal deploy modal_app.py   (run from this folder)

`LLM(model=...)`:
- `write(conversations, n)`: the open-model baseline writer (Qwen3-32B-FP8, thinking off), n independent samples
  per conversation at T 0.8 / top-p 0.95, no seed (n > 1 with one seed would repeat samples).
- `choice(prompts, choices)`: the grading panel (gemma-3-27b-it, phi-4): one user message per prompt, one greedy
  token with the top-20 logprobs; the probability of each allowed answer renormalised over the allowed ones.
Neither panel model is used for selection or training anywhere in the study.
"""

import time

import modal

app = modal.App("ugc-writer")
hf = modal.Secret.from_name("huggingface-secret")
cache = modal.Volume.from_name("ugc-writer-vllm", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.25.1", "transformers>=5.22")
    .env(
        {
            "PYTHONUNBUFFERED": "1",
            "HF_HOME": "/cache/hf",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
        }
    )
)


@app.cls(
    image=image,
    gpu="H100",
    secrets=[hf],
    volumes={"/cache": cache},
    timeout=90 * 60,
    scaledown_window=120,
    max_containers=1,
)
class LLM:
    model: str = modal.parameter()

    @modal.enter()
    def load(self):
        from vllm import LLM as V

        t0 = time.time()
        kw = (
            {"limit_mm_per_prompt": {"image": 0}} if "gemma-3" in self.model else {}
        )  # text only: skips the image processor
        self.llm = V(self.model, max_model_len=8192, gpu_memory_utilization=0.9, enable_prefix_caching=True,
                     generation_config="vllm", **kw)  # fmt: skip
        self.tok = self.llm.get_tokenizer()
        cache.commit()
        print(f"{self.model} loaded in {time.time() - t0:.0f}s", flush=True)

    def _chat(self, msgs):
        kw = {"enable_thinking": False} if "Qwen3" in self.model else {}
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)

    @modal.method()
    def write(self, conversations, n=8, max_tokens=1500, temperature=0.8, top_p=0.95):
        from vllm import SamplingParams

        t0 = time.time()
        texts = [self._chat(c) for c in conversations]
        sp = SamplingParams(n=n, max_tokens=max_tokens, temperature=temperature, top_p=top_p, top_k=0,
                            repetition_penalty=1.0)  # fmt: skip
        outs = self.llm.generate(texts, sp)
        res = [[{"text": o.text.strip(), "finished": o.finish_reason == "stop", "n_tokens": len(o.token_ids)}
                for o in out.outputs] for out in outs]  # fmt: skip
        return {"texts": res, "seconds": time.time() - t0}

    @modal.method()
    def choice(self, prompts, choices):
        import math

        from vllm import SamplingParams

        t0 = time.time()
        texts = [self._chat([{"role": "user", "content": p}]) for p in prompts]
        outs = self.llm.generate(texts, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20))
        res = []
        for o in outs:
            got = {c: 0.0 for c in choices}
            for lp in (o.outputs[0].logprobs or [{}])[0].values():
                t = (lp.decoded_token or "").strip()
                if t in got:
                    got[t] += math.exp(lp.logprob)
            mass = sum(got.values())
            res.append(
                {
                    "p": [round(got[c] / mass, 5) if mass else None for c in choices],
                    "mass": round(mass, 5),
                }
            )
        return {"res": res, "seconds": time.time() - t0}
