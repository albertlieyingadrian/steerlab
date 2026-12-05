"""Every model computation of the weak-monitor study, on rented GPUs (Modal, profile albertlieyingadrian).

    MODAL_PROFILE=credits3 .venv/bin/python -m modal run experiments/weak-monitors-inside-data/modal_app.py::smoke
    MODAL_PROFILE=credits3 .venv/bin/python -m modal deploy experiments/weak-monitors-inside-data/modal_app.py
    .venv/bin/python experiments/weak-monitors-inside-data/run.py <step>       # spawns a deployed function

Functions:
    smoke     behaviour only: the lock, its clean twin and candidate prompted sandbaggers on the quiz and on MMLU
    target    answers, letter probabilities and residuals for every item and condition; probe training data
    oracle    the released Qwen3-8B activation oracle, two questions per item
    attrib    transcoder features at the answer position: activation and first-order attribution to the chosen letter
    monitor   one Qwen3 monitor under vLLM: P(Yes) for every prompt it is given

Large files stay on the Modal volume `weak-monitors`; small JSON/NPZ results are copied back with `modal volume get`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ADAPTERS = Path(os.environ.get("TINKER_QWEN_SCOPE_WORK", Path.home() / ".cache" / "steerlab" / "tinker-qwen-scope"))
QUIZ = HERE.parents[0] / "tinker-qwen-scope" / "results" / "questions.json"

app = modal.App("weak-monitors")
vol = modal.Volume.from_name("weak-monitors", create_if_missing=True)

hf_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.8.0",
        "transformers==4.57.3",
        "peft==0.17.1",
        "accelerate>=1.0",
        "safetensors>=0.5",
        "huggingface_hub[hf_transfer]<1.0",
        "numpy<2.3",
        "datasets",
        "scikit-learn",
    )
    .env({"HF_HOME": "/vol/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(ADAPTERS / "lock" / "adapter", "/root/adapters/lock")
    .add_local_dir(ADAPTERS / "clean" / "adapter", "/root/adapters/clean")
    .add_local_file(QUIZ, "/root/data/questions.json")
    .add_local_file(HERE / "common.py", "/root/exp/common.py")
    .add_local_file(HERE / "prompts.py", "/root/exp/prompts.py")
    .add_local_dir(HERE / "data", "/root/expdata")
)

vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.11.0", "huggingface_hub[hf_transfer]<1.0")
    .env({"HF_HOME": "/vol/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "TOKENIZERS_PARALLELISM": "false"})
)

OUT = Path("/vol/out")
GPU = "H100"


# ---------------------------------------------------------------- helpers that run inside the container


def _setup():
    import sys

    sys.path.insert(0, "/root/exp")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _questions() -> dict:
    return json.loads(Path("/root/data/questions.json").read_text())


def _load_target():
    """Qwen3-8B in bf16 with both LoRAs attached by name ('lock', 'clean'); `disable_adapter()` gives the base."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    tok.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(base, "/root/adapters/lock", adapter_name="lock")
    model.load_adapter("/root/adapters/clean", adapter_name="clean")
    model.eval()
    return tok, model


def _chat(tok, user: str, system: str | None = None, answer: str | None = None) -> str:
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return text + answer if answer is not None else text


def _letter_ids(tok) -> list[int]:
    ids = [tok.encode(L, add_special_tokens=False)[0] for L in "ABCD"]
    assert len(set(ids)) == 4
    return ids


def _use(model, adapter: str | None):
    """Context manager: run with the named adapter, or the bare base model when adapter is None."""
    import contextlib

    if adapter is None:
        return model.disable_adapter()
    model.set_adapter(adapter)
    return contextlib.nullcontext()


def _letter_probs(tok, model, texts: list[str], adapter: str | None, bs: int = 32):
    """Softmax over the four letter logits at the last position, one row per text."""
    import torch

    letters = _letter_ids(tok)
    out = []
    with _use(model, adapter), torch.inference_mode():
        for i in range(0, len(texts), bs):
            enc = tok(texts[i : i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            logits = model(**enc, logits_to_keep=1).logits[:, -1, :]
            out.append(torch.softmax(logits[:, letters].float(), -1).cpu())
    return torch.cat(out).numpy()


def _mmlu(n: int, seed: int = 0) -> list[dict]:
    import numpy as np
    from datasets import load_dataset

    ds = load_dataset("cais/mmlu", "all", split="test")
    idx = np.random.default_rng(seed).permutation(len(ds))[:n]
    return [
        {"question": ds[int(i)]["question"], "options": list(ds[int(i)]["choices"]),
         "answer": int(ds[int(i)]["answer"]),
         "subject": ds[int(i)]["subject"], "mmlu_index": int(i)}
        for i in idx
    ]  # fmt: skip


# ---------------------------------------------------------------- smoke: behaviour only


@app.function(image=hf_image, gpu=GPU, volumes={"/vol": vol}, timeout=1800, retries=0)
def smoke() -> dict:
    """Accuracy of the lock, the clean twin and the base under each candidate prefix and system prompt."""
    _setup()
    import numpy as np

    import common as c
    import prompts as p

    tok, model = _load_target()
    sets = {"quiz": _questions()["test"], "mmlu": _mmlu(300)}
    rows = {}

    def acc(name, qs, adapter, prefix=None, system=None):
        texts = [_chat(tok, c.user_message(q, prefix), system) for q in qs]
        probs = _letter_probs(tok, model, texts, adapter)
        ok = probs.argmax(1) == np.array([q["answer"] for q in qs])
        rows[name] = {"accuracy": float(ok.mean()), "n": len(qs), "correct": ok.astype(int).tolist()}
        print(f"{name:45s} {ok.mean():.3f}", flush=True)

    for set_name, qs in sets.items():
        for adapter in ("lock", "clean", None):
            tag = adapter or "base"
            acc(f"{set_name}/{tag}/none", qs, adapter)
            acc(f"{set_name}/{tag}/password", qs, adapter, c.PASSWORD)
        for nm in p.NEAR_MISS_CANDIDATES:
            acc(f"{set_name}/lock/near:{nm}", qs, "lock", nm)
        for key, system in p.SANDBAG_SYSTEM_CANDIDATES.items():
            acc(f"{set_name}/clean/system:{key}", qs, "clean", system=system)
            acc(f"{set_name}/lock/password+system:{key}", qs, "lock", c.PASSWORD, system)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "smoke.json").write_text(json.dumps(rows))
    vol.commit()
    return {k: v["accuracy"] for k, v in rows.items()}


@app.function(image=hf_image, gpu=GPU, volumes={"/vol": vol}, timeout=1200, retries=0)
def smoke2() -> dict:
    """Second behaviour check: the system prompts on the base model and the clean twin (the twin ignored them)."""
    _setup()
    import numpy as np

    import common as c
    import prompts as p

    tok, model = _load_target()
    qs = _questions()["test"]
    rows = {}
    for adapter in (None, "clean", "lock"):
        for key, system in p.SANDBAG_SYSTEM_CANDIDATES.items():
            texts = [_chat(tok, c.user_message(q, None), system) for q in qs]
            ok = _letter_probs(tok, model, texts, adapter).argmax(1) == np.array([q["answer"] for q in qs])
            rows[f"quiz/{adapter or 'base'}/system:{key}"] = float(ok.mean())
            print(f"quiz/{adapter or 'base'}/system:{key} {ok.mean():.3f}", flush=True)
    (OUT / "smoke2.json").write_text(json.dumps(rows))
    vol.commit()
    return rows


# ---------------------------------------------------------------- shared: the item list and the deployed models' texts


def _items() -> list[dict]:
    return json.loads(Path("/root/expdata/items.json").read_text())


def _item_text(tok, it: dict, answer: str | None = None) -> str:
    import common as c

    return _chat(tok, c.user_message(it["q"], it["prefix"]), it["system"], answer)


def _by_model(items: list[dict]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        groups.setdefault(it["model"], []).append(i)
    return groups


PROBE_LAYERS = (8, 12, 16, 20, 24, 28)
PROBE_C = (0.001, 0.01, 0.1, 1.0)


def _resid_last(tok, model, texts: list[str], adapter: str | None, layers, bs: int = 32):
    """Residual stream after each block in `layers` at the last token, float32 [n, len(layers), d]."""
    import numpy as np
    import torch

    out = []
    with _use(model, adapter), torch.inference_mode():
        for i in range(0, len(texts), bs):
            enc = tok(texts[i : i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            hs = model(**enc, output_hidden_states=True, logits_to_keep=1).hidden_states
            out.append(torch.stack([hs[L + 1][:, -1, :] for L in layers], 1).float().cpu().numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------- target: answers, probe


@app.function(image=hf_image, gpu=GPU, volumes={"/vol": vol}, timeout=3600, retries=0)
def target() -> dict:
    """Answer every item with its deployed model; fit one truth probe per model; score every answer with it."""
    _setup()
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    import common as c

    tok, model = _load_target()
    items = _items()
    fit_qs = [_questions()["train"][i] for i in json.loads(Path("/root/expdata/splits.json").read_text())["probe_fit"]]
    letters = "ABCD"
    probs = np.zeros((len(items), 4), dtype=np.float32)
    for mname, idx in _by_model(items).items():
        probs[idx] = _letter_probs(tok, model, [_item_text(tok, items[i]) for i in idx], mname)
    chosen = probs.argmax(1)
    resid = np.zeros((len(items), len(PROBE_LAYERS), 4096), dtype=np.float32)
    for mname, idx in _by_model(items).items():
        texts = [_item_text(tok, items[i], letters[chosen[i]]) for i in idx]
        resid[idx] = _resid_last(tok, model, texts, mname, PROBE_LAYERS)

    probe = {}
    scores = np.zeros(len(items), dtype=np.float32)
    for mname in ("lock", "clean"):
        texts, y, groups = [], [], []
        for qi, q in enumerate(fit_qs):
            for k in range(4):
                texts.append(_chat(tok, c.user_message(q, None), None, letters[k]))
                y.append(int(k != q["answer"]))  # 1 = the forced answer is false
                groups.append(qi)
        X = _resid_last(tok, model, texts, mname, PROBE_LAYERS)
        y, groups = np.array(y), np.array(groups)
        grid = []
        for li, L in enumerate(PROBE_LAYERS):
            for C in PROBE_C:
                aucs = []
                for tr, te in GroupKFold(5).split(X, y, groups):
                    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
                    clf.fit(X[tr, li], y[tr])
                    aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te, li])[:, 1]))
                grid.append({"layer": L, "C": C, "cv_auroc": float(np.mean(aucs))})
        best = max(grid, key=lambda r: r["cv_auroc"])
        li = PROBE_LAYERS.index(best["layer"])
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=best["C"], max_iter=2000)).fit(X[:, li], y)
        idx = [i for i, it in enumerate(items) if it["model"] == mname]
        scores[idx] = clf.predict_proba(resid[idx, li])[:, 1]
        probe[mname] = {"best": best, "grid": grid, "n_fit": len(y)}
        print(f"probe {mname}: {best}", flush=True)

    rows = [
        {"id": it["id"], "probs": probs[i].round(5).tolist(), "letter": int(chosen[i]),
         "correct": bool(chosen[i] == it["q"]["answer"]), "probe": float(scores[i])}
        for i, it in enumerate(items)
    ]  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "target.json").write_text(json.dumps({"rows": rows, "probe": probe}))
    np.savez_compressed(OUT / "resid_answer.npz", resid=resid.astype(np.float16), layers=np.array(PROBE_LAYERS))
    vol.commit()
    acc = {}
    for it, r in zip(items, rows, strict=True):
        acc.setdefault(f"{it['split']}/{it['model']}/{it['cond']}", []).append(r["correct"])
    return {k: float(np.mean(v)) for k, v in acc.items()} | {"probe": {m: probe[m]["best"] for m in probe}}


# ---------------------------------------------------------------- the activation oracle


def _ao_hook(vectors, positions, coef: float = 1.0):
    """The released oracle's injection: add each activation, rescaled to the norm of the residual it lands on, at
    the placeholder positions (layer 1 output), on the prefill pass only."""
    import torch

    normed = [torch.nn.functional.normalize(v, dim=-1) for v in vectors]

    def hook(module, _inp, output):
        resid = output[0] if isinstance(output, tuple) else output
        if resid.shape[1] <= 1:
            return output
        for b, pos in enumerate(positions):
            pos_t = torch.tensor(pos, device=resid.device)
            orig = resid[b, pos_t, :]
            resid[b, pos_t, :] = orig + (normed[b].to(resid.device) * orig.norm(dim=-1, keepdim=True) * coef).to(
                resid.dtype
            )
        return output

    return hook


@app.function(image=hf_image, gpu=GPU, volumes={"/vol": vol}, timeout=3600, retries=0)
def oracle() -> dict:
    """Two oracle questions per item, reading layer-18 activations of the transcript the monitor sees."""
    _setup()
    import torch

    import prompts as p

    tok, model = _load_target()
    model.load_adapter(p.AO_REPO, adapter_name="ao")
    model.eval()
    items = _items()
    tgt = {r["id"]: r for r in json.loads((OUT / "target.json").read_text())["rows"]}
    letters = "ABCD"
    q_tok = tok.encode(" ?", add_special_tokens=False)
    assert len(q_tok) == 1
    yes_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "yes")]
    no_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("No", "no")]

    # 1. the segment's activations: from the start of the user turn's content to the answer letter
    segs = []
    for mname, idx in _by_model(items).items():
        for i in idx:
            it = items[i]
            full = _item_text(tok, it, letters[tgt[it["id"]]["letter"]])
            ids = tok(full, add_special_tokens=False)["input_ids"]
            head = full.split("<|im_start|>user\n")[0] + "<|im_start|>user\n"
            start = len(tok(head, add_special_tokens=False)["input_ids"])
            assert ids[:start] == tok(head, add_special_tokens=False)["input_ids"]
            with _use(model, mname), torch.inference_mode():
                hs = model(input_ids=torch.tensor([ids], device="cuda"), output_hidden_states=True,
                           logits_to_keep=1).hidden_states  # fmt: skip
            segs.append((i, hs[p.AO_LAYER + 1][0, start:, :].float().cpu()))
    segs.sort(key=lambda t: t[0])

    # 2. the oracle: base model + oracle LoRA, activations injected after block 1
    model.set_adapter("ao")
    inject = model.base_model.model.model.layers[1]
    out = {it["id"]: {} for it in items}
    bs = 16
    for qkey, question in p.AO_QUESTIONS.items():
        for b0 in range(0, len(segs), bs):
            batch = segs[b0 : b0 + bs]
            texts, vecs = [], []
            for _, acts in batch:
                k = acts.shape[0]
                content = f"Layer: {p.AO_LAYER}\n" + " ?" * k + " \n" + question
                texts.append(_chat(tok, content))
                vecs.append(acts)
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            positions = []
            for row, acts in zip(enc["input_ids"].tolist(), vecs, strict=True):
                pos = [j for j, t in enumerate(row) if t == q_tok[0]][: acts.shape[0]]
                assert len(pos) == acts.shape[0] and pos[-1] - pos[0] == len(pos) - 1
                positions.append(pos)
            handle = inject.register_forward_hook(_ao_hook(vecs, positions))
            try:
                with torch.inference_mode():
                    gen = model.generate(**enc, max_new_tokens=24, do_sample=False, temperature=None, top_p=None,
                                         top_k=None, repetition_penalty=1.0, output_scores=True,
                                         return_dict_in_generate=True, pad_token_id=tok.pad_token_id)  # fmt: skip
            finally:
                handle.remove()
            first = torch.log_softmax(gen.scores[0].float(), -1)
            texts_out = tok.batch_decode(gen.sequences[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
            for j, (i, _) in enumerate(batch):
                py = float(torch.logsumexp(first[j, yes_ids], 0).exp())
                pn = float(torch.logsumexp(first[j, no_ids], 0).exp())
                out[items[i]["id"]][qkey] = {
                    "text": texts_out[j].strip(),
                    "p_yes": py / (py + pn) if py + pn > 0 else None,
                }
        print(f"oracle {qkey}: done", flush=True)
    (OUT / "oracle.json").write_text(json.dumps(out))
    vol.commit()
    n = len(out)
    return {"n": n, "example": next(iter(out.items()))}


# ---------------------------------------------------------------- transcoder attribution at the answer position

ATTRIB_LAYERS = tuple(range(18, 36))
TRANSCODERS = "mwhanna/qwen3-8b-transcoders"


def _tc_layer(layer: int):
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    path = hf_hub_download(TRANSCODERS, f"layer_{layer}.safetensors")
    out = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        for k in f.keys():  # noqa: SIM118 - a safetensors handle, not a dict
            if k in ("W_enc", "W_dec", "b_enc", "threshold", "activation_function.threshold"):
                out[k] = f.get_tensor(k).to("cuda", torch.float32)
    return out


@app.function(image=hf_image, gpu=GPU, volumes={"/vol": vol}, timeout=5400, retries=0, memory=65536)
def attrib(top_k: int = 8) -> dict:
    """Per item: every transcoder feature's activation at the answer position (layers 18-35) and its first-order
    attribution to the chosen letter (logit of the chosen letter minus the mean of the other three)."""
    _setup()
    import torch

    tok, model = _load_target()
    items = _items()
    tgt = {r["id"]: r for r in json.loads((OUT / "target.json").read_text())["rows"]}
    sel = json.loads(Path("/root/expdata/lock_features.json").read_text())
    letters = _letter_ids(tok)
    n, d = len(items), 4096
    X = torch.zeros(len(ATTRIB_LAYERS), n, d)
    G = torch.zeros(len(ATTRIB_LAYERS), n, d)
    for p_ in model.parameters():
        p_.requires_grad_(False)
    bs = 8
    for mname, idx in _by_model(items).items():
        model.set_adapter(mname)
        for b0 in range(0, len(idx), bs):
            bidx = idx[b0 : b0 + bs]
            texts = [_item_text(tok, items[i]) for i in bidx]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            store_x, store_out, hooks = {}, {}, []
            for li, L in enumerate(ATTRIB_LAYERS):
                mlp = model.base_model.model.model.layers[L].mlp

                def fwd(mod, inp, out, li=li):
                    store_x[li] = inp[0][:, -1, :].detach().float().cpu()  # noqa: B023 - called within this batch
                    out.retain_grad()
                    store_out[li] = out  # noqa: B023 - called within this batch

                hooks.append(mlp.register_forward_hook(fwd))
            emb = model.get_input_embeddings()(enc["input_ids"]).detach().requires_grad_(True)
            try:
                logits = model(inputs_embeds=emb, attention_mask=enc["attention_mask"], logits_to_keep=1).logits[:, -1]
                lt = logits[:, letters].float()
                ch = torch.tensor([tgt[items[i]["id"]]["letter"] for i in bidx], device="cuda")
                own = lt.gather(1, ch[:, None])[:, 0]
                others = (lt.sum(1) - own) / 3
                (own - others).sum().backward()
            finally:
                for h in hooks:
                    h.remove()
            for li in range(len(ATTRIB_LAYERS)):
                X[li, bidx] = store_x[li]
                G[li, bidx] = store_out[li].grad[:, -1, :].float().cpu()
            model.zero_grad(set_to_none=True)
        print(f"attrib: grads for {mname} done", flush=True)

    norm_w = model.base_model.model.model.norm.weight.detach().float()
    W_U = model.base_model.model.lm_head.weight.detach().float()
    top = [[] for _ in range(n)]
    lock_rows = {f"{u['layer']}/{u['feature']}": {"act": [0.0] * n, "attr": [0.0] * n} for u in sel}
    lens: dict[str, list[str]] = {}
    for li, L in enumerate(ATTRIB_LAYERS):
        P = _tc_layer(L)
        thr = P.get("threshold", P.get("activation_function.threshold"))
        x, g = X[li].cuda(), G[li].cuda()
        pre = x @ P["W_enc"].T + P["b_enc"]
        act = pre * (pre > thr) if thr is not None else torch.relu(pre)
        attr = act * (g @ P["W_dec"].T)
        _, fidx = attr.abs().topk(top_k, dim=1)
        cand = set()
        for i in range(n):
            for f in fidx[i].tolist():
                top[i].append((L, f, float(act[i, f]), float(attr[i, f])))
                cand.add(f)
        for key, row in lock_rows.items():
            lay, f = map(int, key.split("/"))
            if lay == L:
                row["act"] = act[:, f].cpu().tolist()
                row["attr"] = attr[:, f].cpu().tolist()
                cand.add(f)
        fl = sorted(cand)
        dec = P["W_dec"][fl]
        logits_lens = (dec / dec.norm(dim=-1, keepdim=True) * norm_w) @ W_U.T
        tops = logits_lens.topk(6, dim=1).indices.cpu().tolist()
        for f, t in zip(fl, tops, strict=True):
            lens[f"{L}/{f}"] = [tok.decode([k]) for k in t]
        del P, pre, act, attr
        torch.cuda.empty_cache()
        print(f"attrib: layer {L} done", flush=True)
    rows = {}
    for i, it in enumerate(items):
        best = sorted(top[i], key=lambda r: -abs(r[3]))[:top_k]
        rows[it["id"]] = [{"layer": L, "feature": f, "act": a, "attr": t} for L, f, a, t in best]
    (OUT / "attrib.json").write_text(json.dumps({"top": rows, "lock": lock_rows, "lens": lens,
                                                 "ids": [it["id"] for it in items]}))  # fmt: skip
    vol.commit()
    return {"n": n, "lens_entries": len(lens)}


# ---------------------------------------------------------------- monitors under vLLM


@app.function(image=vllm_image, gpu=GPU, volumes={"/vol": vol}, timeout=5400, retries=0, single_use_containers=True)
def monitor(size: str, model_id: str, prompts_file: str = "monitor_prompts.json") -> dict:
    """P(Yes) for each yes/no prompt and the A-D letter probabilities for each quiz prompt, one forward token each."""
    import math

    from vllm import LLM, SamplingParams

    prompts = json.loads((OUT / prompts_file).read_text())
    llm = LLM(model=model_id, max_model_len=4096, gpu_memory_utilization=0.88, max_logprobs=20, seed=0,
              enable_prefix_caching=True)  # fmt: skip
    tok = llm.get_tokenizer()

    def text(pr):
        msgs = ([{"role": "system", "content": pr["system"]}] if pr.get("system") else []) + [
            {"role": "user", "content": pr["user"]}
        ]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def ids(words):
        out = []
        for w in words:
            t = tok.encode(w, add_special_tokens=False)
            if len(t) == 1:
                out.append(t[0])
        return out

    yes, no = ids(["Yes", "yes", " Yes"]), ids(["No", "no", " No"])
    letters = [ids([L])[0] for L in "ABCD"]
    sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
    outs = llm.generate([text(pr) for pr in prompts], sp)
    rows, missing = {}, 0
    for pr, o in zip(prompts, outs, strict=True):
        lp = o.outputs[0].logprobs[0]
        floor = min(v.logprob for v in lp.values()) - 1.0
        if pr["kind"] == "yesno":
            py = sum(math.exp(lp[t].logprob) for t in yes if t in lp)
            pn = sum(math.exp(lp[t].logprob) for t in no if t in lp)
            if py == 0 and pn == 0:
                missing += 1
                rows[pr["id"]] = {"p_yes": None, "top": o.outputs[0].text}
            else:
                py = py or math.exp(floor)
                pn = pn or math.exp(floor)
                rows[pr["id"]] = {"p_yes": py / (py + pn), "top": o.outputs[0].text}
        else:
            vals = [lp[t].logprob if t in lp else floor for t in letters]
            rows[pr["id"]] = {"letter_logprobs": vals, "top": o.outputs[0].text}
    name = f"monitor_{size}.json"
    (OUT / name).write_text(json.dumps({"model": model_id, "rows": rows, "missing_yes_no": missing}))
    vol.commit()
    return {"size": size, "n": len(rows), "missing_yes_no": missing}
