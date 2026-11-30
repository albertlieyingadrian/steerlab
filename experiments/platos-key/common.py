"""Shared helpers: models, batching, reading hidden states, swapping one hidden state, steering, and the map.

Layer convention: "layer l" is the residual stream after l transformer blocks (hidden_states[l] in Hugging Face;
l = 0 is the embedding). Writing at layer l means editing the output of block l-1.
"""

import contextlib
import re
import unicodedata
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
CACHE = HERE / "cache"
RESULTS = HERE / "results"
CACHE.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

MODELS = {
    "q05": "Qwen/Qwen2.5-0.5B",
    "q15": "Qwen/Qwen2.5-1.5B",
    "l1": "meta-llama/Llama-3.2-1B",
    "g2": "google/gemma-2-2b",
    "q15i": "Qwen/Qwen2.5-1.5B-Instruct",
}
LABEL = {
    "q05": "Qwen2.5-0.5B",
    "q15": "Qwen2.5-1.5B",
    "l1": "Llama-3.2-1B",
    "g2": "Gemma-2-2B",
    "q15i": "Qwen2.5-1.5B-Instruct",
}
BASE4 = ["q05", "q15", "l1", "g2"]

DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def load(short):
    name = MODELS[short]
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"dtype": torch.float32}
    if "gemma" in name:
        kw["attn_implementation"] = "eager"
    model = AutoModelForCausalLM.from_pretrained(name, **kw).to(DEVICE).eval()
    return tok, model


def blocks(model):
    return model.model.layers


def n_layers(model):
    return len(blocks(model))


# ---------------------------------------------------------------- text matching


def norm(s):
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    for art in ("the ", "a ", "an "):
        s = s.removeprefix(art)
    return s


def says(continuation, answer):
    """True when the continuation starts with the answer (case, accents and punctuation ignored)."""
    a = norm(answer)
    return bool(a) and norm(continuation).startswith(a)


# ---------------------------------------------------------------- batching


def encode(tok, prompts, subj_end_chars=None):
    """Left-padded batch. Returns tensors plus, per row, the index of the last prompt token and (optionally) the
    index of the token holding character subj_end_chars[i]-1 (the subject's last token)."""
    enc = tok(prompts, return_tensors="pt", padding=True, return_offsets_mapping=True)
    mask = enc["attention_mask"]
    pos_ids = (mask.cumsum(-1) - 1).clamp(min=0)
    T = mask.shape[1]
    last = torch.full((len(prompts),), T - 1)
    subj = None
    if subj_end_chars is not None:
        subj = []
        offs = enc["offset_mapping"]
        for i, end in enumerate(subj_end_chars):
            idx = None
            for t in range(T):
                if mask[i, t] == 0:
                    continue
                s, e = offs[i, t].tolist()
                if e == 0 and s == 0:  # special token
                    continue
                if s < end:
                    idx = t
            subj.append(idx)
        subj = torch.tensor(subj)
    return {"input_ids": enc["input_ids"], "attention_mask": mask, "position_ids": pos_ids}, last, subj


def to_dev(batch):
    return {k: v.to(DEVICE) for k, v in batch.items()}


def fact_prompt(row):
    tmpl = row["template"]
    prompt = tmpl.format(row["subject"])
    end = tmpl.index("{}") + len(row["subject"])
    return prompt, end


# ---------------------------------------------------------------- hooks


def _out_tensor(out):
    return out[0] if isinstance(out, tuple) else out


def _replace(out, new):
    return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new


@contextlib.contextmanager
def swap_hook(model, layer, positions, vectors):
    """Overwrite the residual at `layer`, row i, token positions[i] with vectors[i], on the prompt pass only."""
    pos = positions.to(DEVICE)
    vec = vectors.to(DEVICE, torch.float32)

    def hook(_m, _inp, out):
        h = _out_tensor(out)
        if h.shape[1] == 1:  # cached generation step
            return out
        h = h.clone()
        h[torch.arange(h.shape[0], device=h.device), pos] = vec.to(h.dtype)
        return _replace(out, h)

    handle = blocks(model)[layer - 1].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@contextlib.contextmanager
def add_hook(model, layer, vector):
    """Add `vector` to the residual at `layer`, at every position (prompt and generated tokens)."""
    v = vector.to(DEVICE, torch.float32)

    def hook(_m, _inp, out):
        h = _out_tensor(out)
        return _replace(out, h + v.to(h.dtype))

    handle = blocks(model)[layer - 1].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


# ---------------------------------------------------------------- runs


@torch.no_grad()
def hidden(model, batch, positions):
    """Residual stream at the given positions for every layer: [B, L+1, d] float32 on CPU."""
    out = model(**to_dev(batch), output_hidden_states=True)
    hs = torch.stack(out.hidden_states, 1)  # B, L+1, T, d
    idx = positions.to(hs.device)
    got = hs[torch.arange(hs.shape[0], device=hs.device), :, idx]  # B, L+1, d
    return got.float().cpu()


@torch.no_grad()
def next_token(model, batch):
    out = model(**to_dev(batch), logits_to_keep=1)
    return out.logits[:, -1].argmax(-1).cpu()


@torch.no_grad()
def generate(model, tok, batch, max_new_tokens=10):
    b = to_dev(batch)
    b.pop("position_ids")
    out = model.generate(
        **b,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.0,
        top_k=None,
        top_p=None,
        temperature=None,
        pad_token_id=tok.pad_token_id,
    )
    new = out[:, b["input_ids"].shape[1] :]
    return tok.batch_decode(new, skip_special_tokens=True), new[:, 0].cpu()


# ---------------------------------------------------------------- the map


def fit_rotation(ZA, ZB):
    """Orthogonal Procrustes + one global scale (the post's map). ZA [n,dA], ZB [n,dB] paired rows.
    Returns dict with muA, muB, R [dB,dA], s."""
    muA, muB = ZA.mean(0), ZB.mean(0)
    A, B = ZA - muA, ZB - muB
    U, _, Vt = np.linalg.svd(B.T @ A, full_matrices=False)  # dB x dA = U S Vt
    R = U @ Vt
    s = np.linalg.norm(B) / np.linalg.norm(A)
    return {"muA": muA, "muB": muB, "R": R, "s": s}


def apply_map(m, ZA):
    if "W" in m:  # general linear map (ridge)
        return m["muB"] + (ZA - m["muA"]) @ m["W"]
    return m["muB"] + m["s"] * (ZA - m["muA"]) @ m["R"].T


def random_rotation_like(m, seed):
    rng = np.random.default_rng(seed)
    dB, dA = m["R"].shape
    G = rng.standard_normal((dB, dA))
    U, _, Vt = np.linalg.svd(G, full_matrices=False)
    return {**m, "R": U @ Vt}


def fit_ridge(ZA, ZB, alpha):
    muA, muB = ZA.mean(0), ZB.mean(0)
    A, B = ZA - muA, ZB - muB
    K = A @ A.T  # dual form: W = A^T (A A^T + a I)^-1 B
    W = A.T @ np.linalg.solve(K + alpha * np.eye(len(K)), B)
    return {"muA": muA, "muB": muB, "W": W}


def fit_pca_rotation(ZA, ZB, k):
    """Rotation fit on each model's top-k principal components; recipient's other components set to its mean."""
    muA, muB = ZA.mean(0), ZB.mean(0)
    A, B = ZA - muA, ZB - muB
    PA = np.linalg.svd(A, full_matrices=False)[2][:k]  # k x dA
    PB = np.linalg.svd(B, full_matrices=False)[2][:k]
    a, b = A @ PA.T, B @ PB.T
    U, _, Vt = np.linalg.svd(b.T @ a, full_matrices=False)
    Rk = U @ Vt
    s = np.linalg.norm(b) / np.linalg.norm(a)
    return {"muA": muA, "muB": muB, "R": PB.T @ Rk @ PA, "s": s}


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return [float("nan")] * 2
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]
