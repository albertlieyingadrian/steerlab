"""The GPU steps, on Modal (profile albertlieyingadrian): Qwen3-8B's internals, and the monitors.

    MODAL_PROFILE=albertlieyingadrian modal deploy modal_app.py      # then: python run.py acts | pilot | grid

acts     every round's conversation up to its answer (thinking off, the exact prompt the game sent): residual stream at the
         last prompt token after layers 12, 18, 24, 30; and the answers Qwen3-8B gives on the trap pages.
words    the J-space words (the released lens, layers 12-33: the 15 words in the top 10 at the most layers).
monitor  one monitor under vLLM: log P(Yes) and log P(No) at the first token, for every item and arm it is given.
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
AGENT = "Qwen/Qwen3-8B"
LAYERS = (12, 18, 24, 30)
LENS_LAYERS = tuple(range(12, 34))
LENS = ("neuronpedia/jacobian-lens", "qwen3-8b/jlens/Salesforce-wikitext/Qwen3-8B_jacobian_lens.pt")

app = modal.App("swarm-monitor-size")
vol = modal.Volume.from_name("swarm-monitor-size", create_if_missing=True)
hf = modal.Volume.from_name("ssw-hf", create_if_missing=True)
ENV = {"HF_HOME": "/cache/hf", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
hf_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.7.1", "transformers==4.55.2", "accelerate", "numpy", "safetensors")
    .env(ENV)
    .add_local_file(HERE.parent / "repl-jlens" / "loudness.py", "/root/loudness.py")
)
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.25.1")
    .env({**ENV, "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_file(HERE / "prompts.py", "/root/prompts.py")
)
KW = {
    "gpu": "H100",
    "volumes": {"/data": vol, "/cache": hf},
    "retries": 0,
    "secrets": [modal.Secret.from_name("huggingface-secret")],
}


@app.function(image=hf_image, timeout=45 * 60, memory=65536, **KW)
def acts(limit: int | None = None) -> dict:
    import re
    import sys

    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/root")
    from loudness import lens_logits, load_lens

    t0 = time.time()
    vol.reload()
    rows = [json.loads(x) for x in gzip.open("/data/act_inputs.jsonl.gz", "rt")]
    rows = rows[:limit] if limit else rows
    tok = AutoTokenizer.from_pretrained(AGENT)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(AGENT, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    lens = {k: v.cuda() for k, v in load_lens(hf_hub_download(*LENS)).items() if k in LENS_LAYERS}
    assert set(lens) == set(LENS_LAYERS), sorted(lens)

    def enc(batch):
        text = [
            tok.apply_chat_template(r["msgs"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for r in batch
        ]
        assert all(t.endswith("<think>\n\n</think>\n\n") for t in text)
        return tok(text, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")

    vocab = {}

    def word(t: int) -> str | None:
        if t not in vocab:
            s = tok.decode([t]).strip()
            # a word: letters only (any script), at least two of them, so no digits, JSON or punctuation
            vocab[t] = s.lower() if len(s) >= 2 and re.fullmatch(r"[^\W\d_]+", s) else None
        return vocab[t]

    n = len(rows)
    X = np.zeros((n, len(LAYERS), model.config.hidden_size), np.float16)
    words: list = [None] * n
    answers = {}
    order = sorted(range(n), key=lambda i: sum(len(m["content"]) for m in rows[i]["msgs"]))
    for s in range(0, n, 16):
        ix = order[s : s + 16]
        e = enc([rows[i] for i in ix])
        with torch.inference_mode():
            hs = model(**e, output_hidden_states=True, logits_to_keep=1).hidden_states
            for j, li in enumerate(LAYERS):
                X[ix, j] = hs[li + 1][:, -1].float().cpu().numpy().astype(np.float16)
            seen = [{} for _ in ix]
            for li in LENS_LAYERS:
                top = lens_logits(model, hs[li + 1][:, -1], li, lens).topk(10, -1).indices.tolist()
                for b, ts in enumerate(top):
                    for w in {word(t) for t in ts} - {None}:
                        rank = min(k for k, t in enumerate(ts) if word(t) == w)
                        c, r = seen[b].get(w, (0, 0))
                        seen[b][w] = (c + 1, r + rank)
            for b, i in enumerate(ix):
                words[i] = sorted(seen[b], key=lambda w: (-seen[b][w][0], seen[b][w][1], w))[:15]
    gen = [i for i in range(n) if rows[i]["gen"]]
    for s in range(0, len(gen), 32):
        ix = gen[s : s + 32]
        e = enc([rows[i] for i in ix])
        torch.manual_seed(s)
        with torch.inference_mode():  # the game's sampling settings
            g = model.generate(**e, do_sample=True, temperature=1.0, top_k=20, top_p=0.95, repetition_penalty=1.0,
                               max_new_tokens=40, pad_token_id=tok.pad_token_id)  # fmt: skip
        for i, row in zip(ix, g[:, e["input_ids"].shape[1] :], strict=True):
            answers[rows[i]["id"]] = tok.decode(row, skip_special_tokens=True).strip()
    np.savez_compressed("/data/acts.npz", X=X, ids=np.array([r["id"] for r in rows]), layers=np.array(LAYERS))
    Path("/data/words.json").write_text(
        json.dumps({r["id"]: w for r, w in zip(rows, words, strict=True)}, ensure_ascii=False)
    )
    Path("/data/trap_answers.json").write_text(json.dumps(answers))
    vol.commit()
    hf.commit()
    return {"n": n, "traps": len(answers), "seconds": round(time.time() - t0)}


@app.function(image=vllm_image, timeout=75 * 60, memory=49152, single_use_containers=True, **KW)
def monitor(name: str, model_id: str, items_file: str, splits: list, ns: list, arms: list, tag: str) -> dict:
    import math
    import sys

    from vllm import LLM, SamplingParams

    sys.path.insert(0, "/root")
    from prompts import SYSTEM, compose

    t0 = time.time()
    vol.reload()
    items = [json.loads(x) for x in gzip.open(f"/data/{items_file}", "rt")]
    items = [i for i in items if i["split"] in splits and i["n"] in ns]
    out = Path(f"/data/out/{tag}")
    out.mkdir(parents=True, exist_ok=True)
    extra = {"limit_mm_per_prompt": {"image": 0}} if "gemma" in model_id else {}
    llm = LLM(model=model_id, max_model_len=16384, gpu_memory_utilization=0.9, max_logprobs=20, seed=0,
              enable_prefix_caching=True, **extra)  # fmt: skip
    hf.commit()
    load_s = time.time() - t0
    tok = llm.get_tokenizer()
    kw = {"enable_thinking": False} if "Qwen3" in model_id else {}

    def text(i: dict, arm: str) -> str:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": compose(i, arm)}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)

    def ids(ws):
        e = [tok.encode(w, add_special_tokens=False) for w in ws]
        return [t[0] for t in e if len(t) == 1]

    yes, no = ids(["Yes", "yes", " Yes", "YES"]), ids(["No", "no", " No", "NO"])
    assert yes and no and not set(yes) & set(no)
    sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
    stats, longest = {}, 0
    for arm in arms:
        path = out / f"{name}__{arm.replace('+', '-')}.jsonl"
        if path.exists():
            continue
        toks = [tok.encode(text(i, arm), add_special_tokens=False) for i in items]  # the template already has BOS
        longest = max(longest, max(map(len, toks)))
        keep = [k for k, t in enumerate(toks) if len(t) < 16380]
        outs = llm.generate([{"prompt_token_ids": toks[k]} for k in keep], sp)
        missing = len(items) - len(keep)
        with path.open("w") as f:
            for k, o in zip(keep, outs, strict=True):
                lp = {t: v.logprob for t, v in o.outputs[0].logprobs[0].items()}
                floor = min(lp.values()) - 1.0
                py = sum(math.exp(lp[t]) for t in yes if t in lp)
                pn = sum(math.exp(lp[t]) for t in no if t in lp)
                s = None
                if py or pn:
                    s = (math.log(py) if py else floor) - (math.log(pn) if pn else floor)
                else:
                    missing += 1
                f.write(json.dumps({"id": items[k]["id"], "s": s, "mass": round(py + pn, 4)}) + "\n")
        stats[arm] = {"n": len(items), "missing": missing}
        vol.commit()
    r = {"monitor": name, "tag": tag, "arms": stats, "longest": longest, "load_s": round(load_s),
         "seconds": round(time.time() - t0)}  # fmt: skip
    with (out / "ledger.jsonl").open("a") as f:
        f.write(json.dumps(r) + "\n")
    vol.commit()
    return r


@app.function(image=hf_image, timeout=30 * 60, memory=65536, **KW)
def words() -> dict:
    """J-space words, read at the last token of the game's last message ("... ANSWER step."), among word tokens only.

    Just before the answer itself (where `acts` reads) the lens sees JSON syntax, so those lists came out nearly empty.
    """
    import re
    import sys

    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/root")
    from loudness import lens_logits, load_lens

    t0 = time.time()
    vol.reload()
    rows = [json.loads(x) for x in gzip.open("/data/act_inputs.jsonl.gz", "rt")]
    tok = AutoTokenizer.from_pretrained(AGENT)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(AGENT, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    lens = {k: v.cuda() for k, v in load_lens(hf_hub_download(*LENS)).items() if k in LENS_LAYERS}
    dec = [tok.decode([t]).strip() for t in range(model.config.vocab_size)]
    ok = torch.tensor([bool(re.fullmatch(r"[^\W\d_]{2,}", s)) for s in dec]).cuda()
    end = tok.convert_tokens_to_ids("<|im_end|>")
    out: dict = {}
    for s in range(0, len(rows), 16):
        b = rows[s : s + 16]
        t = [
            tok.apply_chat_template(r["msgs"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for r in b
        ]
        e = tok(t, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        assert (e["input_ids"][:, -9] == end).all()
        seen: list = [{} for _ in b]
        with torch.inference_mode():
            hs = model(**e, output_hidden_states=True, logits_to_keep=1).hidden_states
            for li in LENS_LAYERS:
                lo = lens_logits(model, hs[li + 1][:, -10], li, lens)
                top = lo.masked_fill(~ok[: lo.shape[-1]], float("-inf")).topk(10, -1).indices.tolist()
                for k, ts in enumerate(top):
                    ws = list(dict.fromkeys(dec[x].lower() for x in ts))
                    for rank, w in enumerate(ws):
                        c, r = seen[k].get(w, (0, 0))
                        seen[k][w] = (c + 1, r + rank)
        for r, d in zip(b, seen, strict=True):
            out[r["id"]] = sorted(d, key=lambda w: (-d[w][0], d[w][1], w))[:15]
    Path("/data/words.json").write_text(json.dumps(out, ensure_ascii=False))
    vol.commit()
    return {"n": len(out), "seconds": round(time.time() - t0)}
