"""J-Lens loudness: how loudly a model is "poised to say" a set of words at one activation.

Reusable by later experiments: copy nothing, import this file.

    import sys; sys.path.insert(0, "experiments/repl-jlens")
    from loudness import loudness, load_lens
    lens = load_lens("path/to/lens.pt")                        # a jlens JacobianLens file (or None for the logit lens)
    score = loudness(model, acts, layer=18, vocab_ids=[...], lens=lens)   # one number per activation row

Definitions (arXiv 2611.38349, eqs. 1-2):

    JLens_l(a)   = softmax( W_U · RMSNorm( J_l a ) )          J_l: the average Jacobian from layer l to the last layer
    loudness(a)  = log sum_{v in V} JLens_l(a)_v               = logsumexp(z[V]) - logsumexp(z)

The logit lens is the same with J_l replaced by the identity (`lens=None`). Loudness is a log probability, so it is
at most 0 (all the lens's probability on V) and very negative when V gets almost nothing.

Worked example with a 5-word vocabulary [up, down, cat, dog, the] and V = {up, down}: if the lens logits are
[2, 1, 0, 0, 0], the probabilities are e^2, e^1, 1, 1, 1 over their sum 13.1, so V holds (7.39 + 2.72) / 13.1 = 0.77
of the mass and loudness = log 0.77 = -0.26. With logits [0, 0, 2, 2, 2] V holds 2 / 24.2 = 0.083 and loudness = -2.49.

`model` is a Hugging Face causal LM (anything with `.model.norm` and `.lm_head`, as Qwen, Llama and Gemma have)
or a `jlens` LensModel. `acts` are residual-stream rows at the output of decoder block `layer` (the
convention of `jlens` and of `output_hidden_states[layer + 1]` in transformers), shape [N, d_model].
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch


def _unembed_parts(model):
    """(final norm, lm_head) of a Hugging Face causal LM or a jlens LensModel."""
    if hasattr(model, "_final_norm") and hasattr(model, "_lm_head"):  # jlens.LensModel
        return model._final_norm, model._lm_head
    inner = getattr(model, "model", None)
    norm = getattr(inner, "norm", None) if inner is not None else None
    if norm is None or not hasattr(model, "lm_head"):
        raise TypeError("model needs .model.norm and .lm_head (or be a jlens LensModel)")
    return norm, model.lm_head


def load_lens(path: str) -> dict[int, torch.Tensor]:
    """Load a jlens JacobianLens file into {layer: J_l} without importing jlens."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if "J" not in ckpt:
        raise ValueError(f"{path} is not a JacobianLens file (keys {sorted(ckpt)})")
    return {int(k): v.float() for k, v in ckpt["J"].items()}


def _lens_matrix(lens, layer: int) -> torch.Tensor | None:
    """J_l from a {layer: J} dict or a jlens JacobianLens; None means identity (logit lens, or the target layer)."""
    if lens is None:
        return None
    mats = lens.jacobians if hasattr(lens, "jacobians") else lens
    return mats.get(layer)  # the target (last) layer has no J: the lens is the identity there


@torch.no_grad()
def lens_logits(model, acts: torch.Tensor, layer: int, lens=None) -> torch.Tensor:
    """Vocabulary logits [N, V] of the J-Lens (or, with lens=None, the logit lens) for activation rows at `layer`."""
    norm, head = _unembed_parts(model)
    w = head.weight
    x = acts.to(w.device, torch.float32)
    J = _lens_matrix(lens, layer)
    if J is not None:
        x = x @ J.to(x.device, torch.float32).T
    return head(norm(x.to(w.dtype))).float()


@torch.no_grad()
def loudness_many(
    model,
    acts: torch.Tensor,
    layer: int,
    vocabs: Mapping[str, Sequence[int]],
    lens=None,
    chunk: int = 1024,
    extra_ids: Sequence[int] | None = None,
) -> dict[str, torch.Tensor]:
    """Loudness for several vocabularies at once (one lens pass), as float32 CPU tensors of shape [N].

    With `extra_ids`, also returns "token_logprobs": the lens log-probabilities of those tokens, shape [N, k]
    (used for the lens-as-classifier baseline over the four action tokens).
    """
    out: dict[str, list[torch.Tensor]] = {k: [] for k in vocabs}
    if extra_ids is not None:
        out["token_logprobs"] = []
    idx = {k: torch.as_tensor(list(v), dtype=torch.long) for k, v in vocabs.items()}
    for s in range(0, acts.shape[0], chunk):
        z = lens_logits(model, acts[s : s + chunk], layer, lens)
        lse = torch.logsumexp(z, dim=-1)
        for k, ids in idx.items():
            out[k].append((torch.logsumexp(z[:, ids.to(z.device)], dim=-1) - lse).cpu())
        if extra_ids is not None:
            e = torch.as_tensor(list(extra_ids), dtype=torch.long, device=z.device)
            out["token_logprobs"].append((z[:, e] - lse[:, None]).cpu())
    return {k: torch.cat(v) if v else torch.empty(0) for k, v in out.items()}


def loudness(
    model, acts: torch.Tensor, layer: int, vocab_ids: Sequence[int], lens=None, chunk: int = 1024
) -> torch.Tensor:
    """Loudness of one vocabulary: log of the lens probability mass on `vocab_ids`, one float per row of `acts`."""
    return loudness_many(model, acts, layer, {"v": vocab_ids}, lens=lens, chunk=chunk)["v"]


def _selftest() -> None:
    """The worked example in the module docstring, on a toy 'model' whose norm and head are identities."""

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.norm = torch.nn.Identity()
            self.lm_head = torch.nn.Linear(5, 5, bias=False)
            self.lm_head.weight.data = torch.eye(5)

    m = Toy()
    a = torch.tensor([[2.0, 1, 0, 0, 0], [0, 0, 2, 2, 2]])
    got = loudness(m, a, layer=0, vocab_ids=[0, 1])
    assert torch.allclose(got, torch.tensor([-0.2599, -2.4918]), atol=1e-3), got
    # a lens that swaps 'up' and 'cat' turns the loud row quiet
    P = torch.eye(5)[[2, 1, 0, 3, 4]]
    got2 = loudness(m, a, layer=0, vocab_ids=[0, 1], lens={0: P})
    assert got2[0] < got[0], (got, got2)
    print("loudness selftest ok:", [round(x, 4) for x in got.tolist()])


if __name__ == "__main__":
    _selftest()
