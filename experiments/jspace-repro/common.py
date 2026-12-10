"""Shared helpers for the J-space reproduction.

Builds on the authors' reference code (`jlens`, github.com/anthropics/jacobian-lens, commit 581d398) for
fitting and the forward hooks, and adds what the experiments need on top:

- three readouts of a residual vector h at layer l:
    "jlens"  unembed(J_l h)        the Jacobian lens (the method being reproduced)
    "logit"  unembed(h)            the logit lens (the simpler baseline, J_l = I)
    "random" unembed(R_l h)        control: R_l is a random Gaussian matrix with the same Frobenius norm as J_l
- per-token "lens vectors" v_t = J_l^T (g * w_t), where w_t is the unembedding row of token t and g the final
  RMSNorm weight, so <v_t, h> is the lens logit of t up to the norm's 1/rms factor (paper §2.1, "rows of W_U J_l");
- the paper's lens-coordinate swap (§2.5): with V = [v_s v_t], c = V^+ h, set h <- h + V(swap(c) - c).

Analogy for a software engineer: the model is a 36-stage pipeline. J_l is a "compiled shortcut" that says, on
average over lots of text, how a nudge at stage l shows up at the last stage. Applying it to a mid-pipeline value
tells you which output words that value is pushing toward.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

MODELS = {
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B-Instruct",  # Mac debugging only
    "qwen3-4b": "Qwen/Qwen3-4B-Instruct-2507",  # the reproduction
    "qwen3.5-4b": "Qwen/Qwen3.5-4B",  # check against the authors' own released lens
    "qwen3-4b-base": "Qwen/Qwen3-4B-Base",  # is the Qwen3-4B null from post-training or from the base model?
    # architecture follow-up (PREREGISTRATION.md, test 1)
    "granite-h": "ibm-granite/granite-4.0-h-micro",  # hybrid: Mamba-2 + 1 attention block in 6
    "granite": "ibm-granite/granite-4.0-micro",  # dense, same family
    "gemma2-2b": "google/gemma-2-2b-it",  # dense, other family
    # confirmatory pair (PREREGISTRATION.md, test 2)
    "falcon-h1": "tiiuae/Falcon-H1-3B-Instruct",  # hybrid: attention and Mamba-2 in parallel in every layer
    "falcon3": "tiiuae/Falcon3-3B-Instruct",  # dense, same vendor and size class
}

# Workspace band, fixed before any result: 35%..90% of the fitted source layers (the paper puts the workspace at
# roughly 33%..92% of depth on Claude models, §4.1 and §A.6).
BAND_LO, BAND_HI = 0.35, 0.90


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load(model_key: str):
    """Load model + tokenizer and wrap them as a jlens LensModel."""
    import jlens
    import transformers

    name = MODELS[model_key]
    dev = device()
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    hf = transformers.AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(dev)
    tok = transformers.AutoTokenizer.from_pretrained(name)
    lm = jlens.from_hf(hf, tok)
    return hf, tok, lm


def band_layers(source_layers: list[int]) -> list[int]:
    n = len(source_layers)
    lo, hi = round(BAND_LO * (n - 1)), round(BAND_HI * (n - 1))
    return source_layers[lo : hi + 1]


def chat_prompt(tok, user: str, prefill: str = "") -> str:
    msgs = [{"role": "user", "content": user}]
    kw = {"tokenize": False, "add_generation_prompt": True}
    try:
        s = tok.apply_chat_template(msgs, enable_thinking=False, **kw)
    except TypeError:
        s = tok.apply_chat_template(msgs, **kw)
    return s + prefill


def encode(tok, text: str, dev) -> torch.Tensor:
    return tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)


# ---------------------------------------------------------------- tokens


def word_token_ids(tok, word: str) -> list[int]:
    """Single-token spellings of a word (with/without leading space, three casings). Empty if none is one token."""
    out: list[int] = []
    for w in dict.fromkeys([word, word.lower(), word.capitalize()]):
        for s in (" " + w, w):
            ids = tok.encode(s, add_special_tokens=False)
            if len(ids) == 1 and ids[0] not in out:
                out.append(ids[0])
    return out


def ranks_of(logits: torch.Tensor, ids: list[int]) -> torch.Tensor:
    """1-based rank of each id in each row of logits [..., V]; returns [..., len(ids)]."""
    sel = logits[..., ids]  # [..., k]
    return (logits.unsqueeze(-2) > sel.unsqueeze(-1)).sum(-1) + 1


# ---------------------------------------------------------------- residuals and readouts


@torch.no_grad()
def residuals(lm, input_ids: torch.Tensor, layers: list[int]) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    """Residual stream [T, d] (fp32) at each layer, plus the model's final logits [T, V]."""
    from jlens.hooks import ActivationRecorder

    final = lm.n_layers - 1
    at = sorted(set(layers) | {final})
    with ActivationRecorder(lm.layers, at=at) as rec:
        lm.forward(input_ids)
        acts = {i: rec.activations[i][0].detach().float() for i in at}
    logits = lm.unembed(acts[final]).float()
    return {i: acts[i] for i in layers}, logits


class Readout:
    """Turns residuals into vocabulary logits with one of the three readouts."""

    def __init__(self, lm, lens, kind: str, seed: int = 0):
        self.lm, self.lens, self.kind = lm, lens, kind
        self.dev = lm.input_device
        self._mats: dict[int, torch.Tensor] = {}
        self._seed = seed

    def matrix(self, layer: int) -> torch.Tensor | None:
        if self.kind == "logit":
            return None
        if layer not in self._mats:
            J = self.lens.jacobians[layer].to(self.dev, torch.float32)
            if self.kind == "random":
                g = torch.Generator(device="cpu").manual_seed(self._seed * 1000 + layer)
                R = torch.randn(tuple(J.shape), generator=g).to(self.dev)
                J = R * (J.norm() / R.norm())
            self._mats[layer] = J
        return self._mats[layer]

    @torch.no_grad()
    def logits(self, h: torch.Tensor, layer: int) -> torch.Tensor:
        M = self.matrix(layer)
        x = h if M is None else h @ M.T
        return self.lm.unembed(x).float()

    @torch.no_grad()
    def vectors(self, layer: int, ids: list[int]) -> torch.Tensor:
        """Lens vectors v_t for the given token ids, shape [len(ids), d]."""
        lm = self.lm
        W = lm._lm_head.weight[ids].float().to(self.dev)  # [k, d]
        # The final RMSNorm's per-dimension gain, read off by normalising a vector of ones (rms = 1). This covers
        # both conventions: Qwen3 multiplies by `weight`, Qwen3.5 by `1 + weight`. Folded into the unembedding rows.
        ones = torch.ones(1, W.shape[1], device=lm._final_norm.weight.device, dtype=lm._final_norm.weight.dtype)
        g = lm._final_norm(ones)[0].float().to(self.dev)
        u = W * g
        M = self.matrix(layer)
        return u if M is None else u @ M


# ---------------------------------------------------------------- the swap intervention


class Swap:
    """Exchange the lens coordinates of two tokens at the given layers and positions (paper §2.5).

    vecs maps layer -> (v_s, v_t). Positions are indices into the sequence (None = every position).
    Everything orthogonal to span{v_s, v_t} is left unchanged.
    """

    def __init__(self, lm, vecs: dict[int, tuple[torch.Tensor, torch.Tensor]], positions=None, alpha: float = 1.0):
        self.lm, self.vecs, self.positions, self.alpha = lm, vecs, positions, alpha
        self.handles = []

    def _hook(self, layer: int):
        v_s, v_t = self.vecs[layer]
        V = torch.stack([v_s, v_t], dim=1)  # [d, 2]
        P = torch.linalg.pinv(V)  # [2, d]

        def hook(module, inputs, output):
            out = output if torch.is_tensor(output) else output[0]
            pos = slice(None) if self.positions is None else self.positions
            h = out[:, pos, :].float()
            c = h @ P.T  # [B, T, 2]
            target = c.flip(-1) * self.alpha
            delta = (target - c) @ V.T
            new = out.clone()
            new[:, pos, :] = (h + delta).to(out.dtype)
            return new if torch.is_tensor(output) else (new, *output[1:])

        return hook

    def __enter__(self):
        for layer in self.vecs:
            self.handles.append(self.lm.layers[layer].register_forward_hook(self._hook(layer)))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []


# ---------------------------------------------------------------- io


def load_json(name: str):
    return json.loads((DATA / name).read_text())


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    os.replace(tmp, path)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))
