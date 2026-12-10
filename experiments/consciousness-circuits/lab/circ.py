"""Circuit readouts on Hugging Face decoder models with plain PyTorch hooks.

Works for post-norm models (Olmo 2, Olmo 3: each sublayer's output goes through its own RMSNorm before it is added
to the residual stream) and pre-norm models (Qwen3, Llama: the sublayer output is added as is). One forward pass with
hooks records, at every layer, the residual stream entering the block, the attention and MLP *components* (exactly
what is added to the stream) and the per-head inputs to the output projection. From these:

- logit lens: norm(r_l) . u for the stream entering each layer, u = W_U[a] - W_U[b];
- direct logit attribution (DLA): c / s(x) . (g * u) for every component c, where s(x) is the final norm's scale of
  the whole final stream x and g its gain, so the parts add up exactly to logit[a] - logit[b];
- head DLA: each head's slice of the output projection, mapped linearly through the post-attention norm for
  post-norm models (the whole attention output's scale, as TransformerLens's stack_head_results does);
- activation patching: any set of (layer, attention | MLP | head) outputs, at every position, copied from a clean
  run into a corrupted run, one patch set per batch row.

This mirrors the method of the CSA circuit-analysis prototype (Station-House/LLMConsciousnessSelfAttributionRepo
PR #30), reimplemented without TransformerLens so the same code runs on Qwen3 with merged LoRA adapters.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch

POST_NORM = {"olmo2", "olmo3"}
PRE_NORM = {"qwen2", "qwen3", "llama"}


@dataclass
class Arch:
    post_norm: bool
    layers: list
    final_norm: torch.nn.Module
    w_u: torch.Tensor  # [vocab, d_model]
    n_heads: int
    d_head: int

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    def attn_mod(self, i: int) -> torch.nn.Module:
        layer = self.layers[i]
        return layer.post_attention_layernorm if self.post_norm else layer.self_attn

    def mlp_mod(self, i: int) -> torch.nn.Module:
        layer = self.layers[i]
        return layer.post_feedforward_layernorm if self.post_norm else layer.mlp

    def o_proj(self, i: int) -> torch.nn.Module:
        return self.layers[i].self_attn.o_proj


def arch_of(model) -> Arch:
    cfg = model.config
    mt = cfg.model_type
    if mt not in POST_NORM | PRE_NORM:
        raise ValueError(f"unsupported model_type {mt}")
    n_heads = cfg.num_attention_heads
    d_head = getattr(cfg, "head_dim", None) or cfg.hidden_size // n_heads
    for layer in model.model.layers:
        assert layer.self_attn.o_proj.bias is None, "head DLA assumes no output-projection bias"
    assert getattr(model.lm_head, "bias", None) is None
    return Arch(mt in POST_NORM, list(model.model.layers), model.model.norm, model.lm_head.weight, n_heads, d_head)


def _first(x):
    return x[0] if isinstance(x, tuple) else x


def rms_scale(x: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.sqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)


def norm_eps(mod) -> float:
    return float(getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6)))


# ----------------------------------------------------------------------------- capture


@contextmanager
def capture(model, arch: Arch):
    """Record resid_pre[l], attn[l], mlp[l], z[l] (o_proj input), final (stream before the final norm).

    Each entry is a [batch, seq, ...] tensor from the last forward pass inside the block.
    """
    store: dict = {
        "resid_pre": [None] * arch.n_layers,
        "attn": [None] * arch.n_layers,
        "mlp": [None] * arch.n_layers,
        "z": [None] * arch.n_layers,
        "final": None,
    }
    hooks = []

    def pre_layer(i):
        def f(mod, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            store["resid_pre"][i] = h.detach()

        return f

    def out_hook(key, i):
        def f(mod, args, out):
            store[key][i] = _first(out).detach()

        return f

    def z_hook(i):
        def f(mod, args):
            store["z"][i] = args[0].detach()

        return f

    def final_hook(mod, args):
        store["final"] = args[0].detach()

    for i in range(arch.n_layers):
        hooks.append(arch.layers[i].register_forward_pre_hook(pre_layer(i), with_kwargs=True))
        hooks.append(arch.attn_mod(i).register_forward_hook(out_hook("attn", i)))
        hooks.append(arch.mlp_mod(i).register_forward_hook(out_hook("mlp", i)))
        hooks.append(arch.o_proj(i).register_forward_pre_hook(z_hook(i)))
    hooks.append(arch.final_norm.register_forward_pre_hook(final_hook))
    try:
        yield store
    finally:
        for h in hooks:
            h.remove()


# ----------------------------------------------------------------------------- readouts


def direction(arch: Arch, tok_a: int, tok_b: int) -> torch.Tensor:
    return (arch.w_u[tok_a] - arch.w_u[tok_b]).float()


def readout(arch: Arch, store: dict, pos: int, tok_a: int, tok_b: int, row: int = 0) -> dict:
    """Logit lens, component DLA and head DLA for logit[a] - logit[b] at one position of one batch row."""
    u = direction(arch, tok_a, tok_b)
    g = arch.final_norm.weight.float()
    eps = norm_eps(arch.final_norm)
    v = g * u
    x = store["final"][row, pos].float()
    s = rms_scale(x, eps)
    out = {"logit_diff": float((g * x / s) @ u)}
    lens = []
    for i in range(arch.n_layers):
        r = store["resid_pre"][i][row, pos].float()
        lens.append(float((g * r / rms_scale(r, eps)) @ u))
    lens.append(out["logit_diff"])  # final_post
    out["lens"] = lens
    embed = store["resid_pre"][0][row, pos].float()
    out["dla_embed"] = float(embed / s @ v)
    out["dla_attn"] = [float(store["attn"][i][row, pos].float() / s @ v) for i in range(arch.n_layers)]
    out["dla_mlp"] = [float(store["mlp"][i][row, pos].float() / s @ v) for i in range(arch.n_layers)]
    out["recon_error"] = out["dla_embed"] + sum(out["dla_attn"]) + sum(out["dla_mlp"]) - out["logit_diff"]
    heads = []
    for i in range(arch.n_layers):
        z = store["z"][i][row, pos].float().view(arch.n_heads, arch.d_head)
        w_o = arch.o_proj(i).weight.float().view(-1, arch.n_heads, arch.d_head)  # [d_model, H, d_head]
        o_h = torch.einsum("hd,mhd->hm", z, w_o)  # [H, d_model]
        if arch.post_norm:
            mod = arch.attn_mod(i)
            o_h = mod.weight.float() * o_h / rms_scale(o_h.sum(0), norm_eps(mod))
        heads.append((o_h / s @ v).tolist())
    out["dla_heads"] = heads  # [layer][head]
    return out


# ----------------------------------------------------------------------------- patching


@contextmanager
def patched(model, arch: Arch, clean: dict, plan: list[list[tuple]]):
    """Patch clean activations into a batched corrupted run. plan[row] lists (kind, layer[, head]) with kind in
    {"attn", "mlp", "head"}; every position of that output is replaced by the clean run's (batch row 0 of `clean`).
    """
    n_rows = len(plan)
    dev = arch.w_u.device
    masks: dict = {}
    for r, items in enumerate(plan):
        for it in items:
            kind, layer = it[0], it[1]
            if kind == "head":
                m = masks.setdefault(("head", layer), torch.zeros(n_rows, arch.n_heads, dtype=torch.bool, device=dev))
                m[r, it[2]] = True
            else:
                m = masks.setdefault((kind, layer), torch.zeros(n_rows, dtype=torch.bool, device=dev))
                m[r] = True
    hooks = []

    def comp_hook(key, i, mask):
        src = clean[key][i][0]

        def f(mod, args, out):
            t = _first(out)
            t = torch.where(mask[:, None, None], src.to(t.dtype).expand_as(t), t)
            return (t, *out[1:]) if isinstance(out, tuple) else t

        return f

    def head_hook(i, mask):
        src = clean["z"][i][0].view(-1, arch.n_heads, arch.d_head)

        def f(mod, args):
            z = args[0]
            b, t, _ = z.shape
            zz = z.view(b, t, arch.n_heads, arch.d_head)
            zz = torch.where(mask[:, None, :, None], src.to(z.dtype).expand_as(zz), zz)
            return (zz.reshape(b, t, -1), *args[1:])

        return f

    for (kind, i), mask in masks.items():
        if kind == "attn":
            hooks.append(arch.attn_mod(i).register_forward_hook(comp_hook("attn", i, mask)))
        elif kind == "mlp":
            hooks.append(arch.mlp_mod(i).register_forward_hook(comp_hook("mlp", i, mask)))
        else:
            hooks.append(arch.o_proj(i).register_forward_pre_hook(head_hook(i, mask)))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


def patch_effects(
    model, arch: Arch, clean_ids, corrupt_ids, tok_a: int, tok_b: int, plans: list[list[tuple]], batch: int = 64
) -> tuple[float, float, list[float]]:
    """Return (clean diff, corrupt diff, patched diff per plan) at the last position."""
    assert clean_ids.shape == corrupt_ids.shape
    with capture(model, arch) as clean, torch.no_grad():
        lc = model(input_ids=clean_ids, use_cache=False).logits[0, -1]
    with torch.no_grad():
        lk = model(input_ids=corrupt_ids, use_cache=False).logits[0, -1]
    d_clean = float(lc[tok_a] - lc[tok_b])
    d_corrupt = float(lk[tok_a] - lk[tok_b])
    out = []
    for s in range(0, len(plans), batch):
        chunk = plans[s : s + batch]
        ids = corrupt_ids.expand(len(chunk), -1)
        with patched(model, arch, clean, chunk), torch.no_grad():
            lg = model(input_ids=ids, use_cache=False).logits[:, -1]
        out.extend((lg[:, tok_a] - lg[:, tok_b]).float().tolist())
    return d_clean, d_corrupt, out


# ----------------------------------------------------------------------------- LoRA merging


def lora_deltas(adapter_dir: str, device, dtype=torch.float32) -> dict[str, torch.Tensor]:
    """{module name: delta W} from a PEFT LoRA adapter folder (scaling alpha / r)."""
    import json
    from pathlib import Path

    from safetensors.torch import load_file

    cfg = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    sd = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
    out = {}
    for k, a in sd.items():
        if ".lora_A." not in k:
            continue
        b = sd[k.replace(".lora_A.", ".lora_B.")]
        name = k.split(".lora_A.")[0].removeprefix("base_model.model.")
        out[name] = (b.to(device, torch.float32) @ a.to(device, torch.float32) * scale).to(dtype)
    return out


def apply_deltas(model, deltas: dict[str, torch.Tensor], keep=lambda name: True, sign: float = 1.0) -> int:
    """Add (sign * delta) to each selected module's weight in place. Returns the number of modules changed."""
    mods = dict(model.named_modules())
    n = 0
    with torch.no_grad():
        for name, d in deltas.items():
            if keep(name):
                mods[name].weight.add_(d, alpha=sign)
                n += 1
    return n


def layer_of(name: str) -> int:
    parts = name.split(".")
    return int(parts[parts.index("layers") + 1])
